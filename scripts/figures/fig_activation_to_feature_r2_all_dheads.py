"""Appendix grid: all-walk feature/activation R2 across widths.

For each main-text walker selection at d_head in {32, 64, 128}, this
script fits in-sample affine probes in both directions between hook activations
and either the 3D geometric feature vector [x/t, y/t, log t] or the 3-component
effective field q_t = (q_u, q_v, q_uv). Decode rows use raw per-position
activations. Encode rows match the RNN capacity figure convention: state-mean
features predict state-mean activations.

Predictive target (CSV metric "q_effective")
--------------------------------------------
The predictive target is the effective field q_t = (q_u, q_v, q_uv):

  - Walker L (V1): q_uv = 0 identically; regularized_q yields the correct
    3-component vector with the third entry zero from the ground-truth log-probs
    (no blocked channels, medians parameter is ignored).
  - Walker D (V2): standard q_t from ground-truth log-probs (no blocked channels).
  - Walker O (V3-1L, V3-2L): regularized q using per-direction median centered
    logits from the trained network for blocked channels, read from
    results/walker_o_forbidden_logits/walker_o_forbidden_logits_summary.csv.

CSV metric column values
------------------------
  "q_effective" — decode q_t from activations.
  "geometric"   — decode [x/t, y/t, log t] from activations.

Sister agent (plot_r2_universality_combined.py) should filter by
    metric == "q_effective"
to consume the predictive-target rows.

Hook x-axis (6 positions, via HOOK_NAMES_ALL from lattice_walk_repro.analysis.r2)
-----------------------------------------------------------------------
  0  blocks.0.hook_resid_pre    resid pre
  1  blocks.0.hook_resid_mid    post attn (L1)
  2  blocks.0.hook_resid_post   post MLP (L1)
  3  blocks.1.hook_resid_mid    post attn (L2)  <- NaN for 1-layer runs
  4  blocks.1.hook_resid_post   post MLP (L2)   <- NaN for 1-layer runs
  5  ln_final.hook_normalized   LN final
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lattice_walk_repro.analysis.ground_truth import compute_ground_truth  # noqa: E402
from lattice_walk_repro.analysis.model_loading import find_final_checkpoint, load_model  # noqa: E402
from lattice_walk_repro.analysis.r2 import HOOK_NAMES_ALL  # noqa: E402
from lattice_walk_repro.analysis.style import MARKERS  # noqa: E402
from scripts.figures.fig_r2_universality_combined import R2_DISPLAY, _main_text_r2_specs  # noqa: E402
from scripts.figures.fig_universality import GROUP_COLORS  # noqa: E402
from scripts._shared.run_selections import resolve_run_dir  # noqa: E402
from lattice_walk_repro.analysis.features import build_features, build_state_ids  # noqa: E402
from lattice_walk_repro.analysis.effective_field import (  # noqa: E402
    load_median_table,
    medians_vec,
    regularized_q,
)


D_HEADS = (32, 64, 128)
DEFAULT_OUT = ROOT / "outputs/figs/fig_activation_to_feature_r2_all_dheads.pdf"
DEFAULT_MEDIANS_CSV = ROOT / "results/walker_o_forbidden_logits/walker_o_forbidden_logits_summary.csv"


def joint_ols_r2(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Fit Y ~= X B + b and return joint in-sample R2."""
    X = X.double()
    Y = Y.double()
    ones = torch.ones(X.shape[0], 1, dtype=X.dtype, device=X.device)
    Xaug = torch.cat([X, ones], dim=1)
    beta = torch.linalg.pinv(Xaug) @ Y
    pred = Xaug @ beta
    Y_mean = Y.mean(dim=0, keepdim=True)
    ss_tot = ((Y - Y_mean) ** 2).sum().item()
    ss_res = ((Y - pred) ** 2).sum().item()
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def state_mean_rows(A: torch.Tensor, state_ids: torch.Tensor) -> torch.Tensor:
    """Average rows of A by state id, preserving torch device."""
    A = A.double()
    unique_ids, inv = torch.unique(state_ids, return_inverse=True)
    out = torch.zeros(unique_ids.shape[0], A.shape[1], dtype=A.dtype, device=A.device)
    counts = torch.zeros(unique_ids.shape[0], 1, dtype=A.dtype, device=A.device)
    out.index_add_(0, inv, A)
    counts.index_add_(0, inv, torch.ones(A.shape[0], 1, dtype=A.dtype, device=A.device))
    return out / counts.clamp_min(1.0)


@torch.no_grad()
def compute_activation_to_feature_profile(
    run_dir: Path,
    device: str,
    gt_cache: dict,
    medians_for_run: dict[str, float] | None = None,
) -> dict[str, list[float]]:
    """Compute decode and encode R² at every hook in HOOK_NAMES_ALL.

    Parameters
    ----------
    medians_for_run : optional dict mapping direction -> median centered logit.
        Required for Walker O runs (holes != []); ignored for Walker L/D.
        If None and the run has holes, the 'q_effective' metric falls back to
        NaN values at every hook.

    Returns
    -------
    dict with decode keys "geometric" and "q_effective" plus encode keys
    "encode_geometric" and "encode_q_effective". Each value is a list of
    len(HOOK_NAMES_ALL) floats (NaN for L2 hooks on 1-layer networks or when
    q_effective cannot be computed).
    """
    cfg = yaml.safe_load(open(run_dir / "run_config.yaml"))
    mc = cfg["model_config"]
    pcfg = cfg["process_config"]
    n_ctx = mc["n_ctx"]
    n_layers = int(mc["n_layers"])
    top = pcfg["top"]
    holes = pcfg.get("holes", []) or []
    intentions = pcfg.get("intentions", None)

    key = (
        int(top),
        tuple(tuple(h) for h in holes),
        tuple(tuple(i) for i in (intentions or [(0, 0)])),
        int(n_ctx),
    )
    if key not in gt_cache:
        gt_cache[key] = compute_ground_truth(top, holes, intentions, n_ctx, device)
    nn_inputs, gt_proj, valid_mask, disp, _n = gt_cache[key]

    ckpt = find_final_checkpoint(run_dir)
    model = load_model(cfg, ckpt, device)

    # Only request L2 hooks if this is a 2-layer network.
    L2_HOOKS = {"blocks.1.hook_resid_mid", "blocks.1.hook_resid_post"}
    hook_tl_names = {
        tl for tl, _ in HOOK_NAMES_ALL
        if tl not in L2_HOOKS or n_layers >= 2
    }
    _, cache = model.run_with_cache(
        nn_inputs.int(),
        names_filter=lambda x: x in hook_tl_names,
    )
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    ctx_len = n_ctx - 1
    feats_dict = build_features(disp, ctx_len)
    F3 = torch.stack([feats_dict["x/t"], feats_dict["y/t"], feats_dict["log(t)"]], dim=1)
    state_ids_full = build_state_ids(disp.detach().cpu(), ctx_len).to(valid_mask.device)

    log_probs_full = gt_proj.reshape(-1, 4)
    finite_mask_full = log_probs_full.isfinite().all(dim=-1) & valid_mask
    log_probs_finite = log_probs_full[finite_mask_full]

    # Compute q_effective target = (q_u, q_v, q_uv), the 3-component effective field.
    # For Walker L/D (no holes): q is computed from the regular (finite) log-probs.
    # For Walker O (has holes): use regularized_q with per-direction medians.
    has_holes = len(holes) > 0
    if not has_holes:
        # All channels finite; q from raw log-probs (no -inf)
        q_mask = finite_mask_full
        q_target = regularized_q(
            log_probs_finite,
            torch.zeros(4, dtype=torch.float64),  # medians=0 → standard mean-centering
        )
    elif medians_for_run is not None:
        # Walker O: need to handle blocked channels
        n_blocked = (~log_probs_full.isfinite()).sum(dim=-1)
        q_mask = valid_mask & (n_blocked < 4)
        medians = medians_vec(medians_for_run).to(torch.float64)
        q_target = regularized_q(log_probs_full[q_mask], medians)
    else:
        q_mask = None
        q_target = None

    out: dict[str, list[float]] = {
        "geometric": [],
        "encode_geometric": [],
        "q_effective": [],
        "encode_q_effective": [],
    }
    for tl_name, _ in HOOK_NAMES_ALL:
        if tl_name not in cache:
            # L2 hook absent for 1-layer network
            for key_out in out:
                out[key_out].append(float("nan"))
            continue

        A_full = cache[tl_name].reshape(-1, cache[tl_name].shape[-1])
        A3 = A_full[valid_mask]
        F3v = F3[valid_mask]
        sids3 = state_ids_full[valid_mask]
        out["geometric"].append(joint_ols_r2(A3, F3v))
        out["encode_geometric"].append(
            joint_ols_r2(state_mean_rows(F3v, sids3), state_mean_rows(A3, sids3))
        )

        if q_mask is not None and q_target is not None:
            Aq = A_full[q_mask]
            sidsq = state_ids_full[q_mask]
            out["q_effective"].append(joint_ols_r2(Aq, q_target))
            out["encode_q_effective"].append(
                joint_ols_r2(state_mean_rows(q_target, sidsq), state_mean_rows(Aq, sidsq))
            )
        else:
            out["q_effective"].append(float("nan"))
            out["encode_q_effective"].append(float("nan"))

    del cache
    return out


def collect_profiles(
    d_heads: tuple[int, ...],
    run_preset: str,
    selected_runs_root: str,
    device: str,
    medians_table: dict | None = None,
) -> tuple[dict[int, dict[str, dict[str, list[float]]]], dict[int, list[tuple[str, str]]]]:
    gt_cache: dict = {}
    profiles: dict[int, dict[str, dict[str, list[float]]]] = {}
    orders: dict[int, list[tuple[str, str]]] = {}
    for d_head in d_heads:
        profiles[d_head] = {}
        orders[d_head] = []
        specs = _main_text_r2_specs(run_preset, d_head)
        for sweep, run_name, group, _label in specs:
            run_dir = resolve_run_dir(ROOT, selected_runs_root, sweep, run_name)
            display = R2_DISPLAY[group]
            print(f"[d_head={d_head:>3} | {display}] activation -> feature R2: {run_name}", flush=True)
            # Resolve the sweep name as used in the medians table (strip leading path prefix)
            sweep_key = Path(sweep).name if "/" in sweep else sweep
            medians_for_run = None
            if medians_table is not None:
                medians_for_run = medians_table.get((sweep_key, run_name))
                if medians_for_run is None:
                    # Try with the full sweep string
                    medians_for_run = medians_table.get((sweep, run_name))
            profiles[d_head][group] = compute_activation_to_feature_profile(
                run_dir, device, gt_cache, medians_for_run=medians_for_run
            )
            orders[d_head].append((group, display))
    return profiles, orders


def write_csv(
    csv_path: Path,
    profiles: dict[int, dict[str, dict[str, list[float]]]],
    orders: dict[int, list[tuple[str, str]]],
) -> None:
    rows = []
    for d_head in profiles:
        for group, label in orders[d_head]:
            # Decode metric names are preserved for downstream consumers.
            # metric "q_effective" = decode q_t from activations.
            # metric "geometric"   = decode [x/t, y/t, log t].
            # Sister agent (plot_r2_universality_combined.py) should filter by
            # metric == "q_effective" to consume the predictive-target decode rows.
            for metric in ("geometric", "q_effective"):
                if metric not in profiles[d_head][group]:
                    continue
                for (hook, hook_label), value in zip(HOOK_NAMES_ALL, profiles[d_head][group][metric]):
                    rows.append({
                        "d_head": d_head,
                        "group": group,
                        "label": label,
                        "metric": metric,
                        "hook": hook,
                        "hook_label": hook_label.replace("\n", " "),
                        "value": float(value),
                    })
    pd.DataFrame(rows).to_csv(csv_path, index=False)


def plot_grid(
    out_path: Path,
    profiles: dict[int, dict[str, dict[str, list[float]]]],
    orders: dict[int, list[tuple[str, str]]],
) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 7.3,
        "axes.titlesize": 7.8,
        "axes.labelsize": 7.4,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    d_heads = tuple(profiles)
    x = np.arange(len(HOOK_NAMES_ALL))
    tick_labels = [tick.replace("\n", " ") for _, tick in HOOK_NAMES_ALL]
    row_specs = [
        ("geometric", r"decode $[x_t/t,\,y_t/t,\,\log t]$"),
        ("q_effective", r"decode $\mathbf{q}_t$"),
    ]

    n_rows = len(row_specs)
    fig, axes = plt.subplots(
        n_rows,
        len(d_heads),
        figsize=(7.45, 3.39),
        sharex=True,
        sharey="row",
        constrained_layout=False,
    )
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    for col, d_head in enumerate(d_heads):
        for row, (metric, row_title) in enumerate(row_specs):
            ax = axes[row, col]
            for group, label in orders[d_head]:
                vals = profiles[d_head][group].get(metric, [float("nan")] * len(HOOK_NAMES_ALL))
                ax.plot(
                    x,
                    vals,
                    color=GROUP_COLORS[group],
                    marker=MARKERS[group],
                    markersize=3.4,
                    linewidth=1.15,
                    label=label,
                )
            if row == 0:
                ax.set_title(rf"$d_{{\rm head}}={d_head}$", pad=3.0)
            if col == 0:
                ax.set_ylabel(row_title + "\n" + r"$R^2$")
            ax.set_ylim(0, 1.04)
            ax.set_yticks([0.0, 0.5, 1.0])
            ax.set_xticks(x)
            if row == n_rows - 1:
                ax.set_xticklabels(tick_labels, rotation=35, ha="right")
            else:
                ax.tick_params(labelbottom=False)
            ax.yaxis.grid(True, color="#e7e7e7", linewidth=0.55)
            ax.set_axisbelow(True)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.54, 1.02),
        columnspacing=1.2,
        handlelength=1.45,
    )
    fig.text(0.53, 0.025, "residual-stream hook", ha="center", va="center", fontsize=7.4)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.18, top=0.84, wspace=0.20, hspace=0.40)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), dpi=320, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    d_heads = tuple(D_HEADS)
    out_path = args.out if args.out.is_absolute() else ROOT / args.out
    medians_csv = DEFAULT_MEDIANS_CSV if DEFAULT_MEDIANS_CSV.is_absolute() else ROOT / DEFAULT_MEDIANS_CSV
    medians_table = None
    if medians_csv.exists():
        print(f"[activation_to_feature] loading medians from {medians_csv}", flush=True)
        medians_table = load_median_table(medians_csv)
        print(f"[activation_to_feature] {len(medians_table)} runs with per-direction medians", flush=True)
    else:
        print(f"[activation_to_feature] medians CSV not found at {medians_csv}; q_effective will be NaN for Walker O", flush=True)
    profiles, orders = collect_profiles(d_heads, "adamw-nowd", "data/selected_runs", args.device, medians_table=medians_table)
    plot_grid(out_path, profiles, orders)
    write_csv(out_path.with_suffix(".csv"), profiles, orders)
    print(f"Saved {out_path}", flush=True)
    print(f"Saved {out_path.with_suffix('.png')}", flush=True)
    print(f"Saved {out_path.with_suffix('.csv')}", flush=True)


if __name__ == "__main__":
    main()
