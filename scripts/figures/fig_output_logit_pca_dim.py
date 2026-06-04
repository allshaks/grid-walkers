"""PCA dimension summary for transformer and RNN lattice-walk sweeps.

For each selected transformer run in
``data/selected_runs/adamw_nowd_dh{32,64,128}``, and each GRU/LSTM run listed
in ``results/rnn_universality/run_inventory.csv``, this script loads the final
checkpoint, evaluates the model on all valid walk prefixes, and computes PCA
explained variance for two representations:

  1. The top representation: transformer final LayerNorm activations, or the
     top recurrent hidden state for RNNs.
  2. The output logits.

The main figure is a compact two-panel strip plot of the variance not
explained by the first two PCs.

Usage:
    uv run python scripts/figures/fig_output_logit_pca_dim.py --device cpu
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lattice_walk_repro.analysis.lattice_metrics import equiv_weights_disp_len  # noqa: E402
from lattice_walk_repro.analysis.features import centered_logits  # noqa: E402
from scripts._shared.run_selections import run_number  # noqa: E402
from lattice_walk_repro.rnn_models import build_recurrent_model  # noqa: E402
from lattice_walk_repro.analysis.ground_truth import compute_ground_truth, gt_cache_key  # noqa: E402
from lattice_walk_repro.analysis.model_loading import (  # noqa: E402
    find_final_checkpoint,
    load_model,
    variant_label,
)


D_HEADS_DEFAULT = (32, 64, 128)
MILESTONE_DEFAULT = 0.95
RUNS_ROOT_DEFAULT = ROOT / "data/selected_runs"
RNN_INVENTORY_DEFAULT = ROOT / "results/rnn_universality/run_inventory.csv"
OUT_DEFAULT = ROOT / "outputs/figs/fig_output_logit_pca_dim.pdf"

WALKER_LABEL = {
    "V1": "Walker L",
    "V2": "Walker D",
    "V3": "Walker O",
}
WALKER_ORDER = ["V1", "V2", "V3"]
ARCH_ORDER = [(1, 1), (1, 2), (2, 1), (2, 2)]
ARCH_LABEL = {
    (1, 1): "$L=1, H=1$",
    (1, 2): "$L=1, H=2$",
    (2, 1): "$L=2, H=1$",
    (2, 2): "$L=2, H=2$",
}
FAMILY_ORDER = ["Transformer", "GRU", "LSTM"]
FAMILY_COLOR = {
    "Transformer": "#4E79A7",
    "GRU": "#F28E2B",
    "LSTM": "#59A14F",
}
FAMILY_MARKER = {
    "Transformer": "o",
    "GRU": "^",
    "LSTM": "s",
}
REPRESENTATION_ORDER = ["top", "output_logits"]
REPRESENTATION_LABEL = {
    "top": "Top representation",
    "output_logits": "Output logits",
}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7,
    "axes.titlesize": 8,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
})


def pca_explained_variance(
    points: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> np.ndarray:
    """Return PCA variance ratios for rows of ``points``.

    If ``weights`` is provided, it is normalized to sum to one and PCA is
    computed from the corresponding weighted covariance via row scaling.
    """
    X = points.detach().float()
    finite = torch.isfinite(X).all(dim=1)
    X = X[finite]
    if weights is not None:
        w = weights.detach().float().to(X.device)[finite]
        w = torch.clamp(w, min=0)
        if float(w.sum().item()) <= 0:
            raise ValueError("weights sum to zero after filtering")
        w = w / w.sum()
        X = X - (w[:, None] * X).sum(dim=0, keepdim=True)
        X = X * torch.sqrt(w[:, None])
    else:
        X = X - X.mean(dim=0, keepdim=True)

    cov = X.T @ X
    var = torch.flip(torch.linalg.eigvalsh(cov).clamp_min(0), dims=[0])
    total = var.sum()
    if float(total.item()) <= 0:
        return np.zeros(int(points.shape[-1]), dtype=np.float64)
    ratios = (var / total).cpu().numpy()
    if len(ratios) < points.shape[-1]:
        ratios = np.pad(ratios, (0, int(points.shape[-1]) - len(ratios)))
    return ratios.astype(np.float64)


def k_for_milestone(ratios: np.ndarray, milestone: float) -> int:
    cum = np.cumsum(ratios)
    return int(np.searchsorted(cum, milestone, side="left")) + 1


def iter_table_runs(runs_root: Path, d_heads: list[int]) -> list[Path]:
    runs: list[Path] = []
    for d_head in d_heads:
        parent = runs_root / f"adamw_nowd_dh{d_head}"
        if not parent.exists():
            print(f"[warn] missing {parent}", flush=True)
            continue
        runs.extend(sorted(parent.glob("run_*_lattice_walk"), key=run_number))
    return runs


def iter_rnn_runs(inventory_path: Path, rnn_types: set[str]) -> list[Path]:
    if not inventory_path.exists():
        print(f"[warn] missing {inventory_path}; skipping RNN runs", flush=True)
        return []

    inv = pd.read_csv(inventory_path)
    inv["rnn_type"] = inv["rnn_type"].astype(str).str.upper()
    inv = inv[inv["rnn_type"].isin(rnn_types)].copy()
    inv = inv.sort_values(["walker", "rnn_type", "num_layers", "hidden_size", "run_name"])

    runs: list[Path] = []
    for _, row in inv.iterrows():
        run_path = Path(str(row["run_path"]))
        if not run_path.is_absolute():
            run_path = ROOT / run_path
        if not (run_path / "run_config.yaml").exists():
            print(f"[warn] missing run_config.yaml under {run_path}", flush=True)
            continue
        runs.append(run_path)
    return runs


def pca_row_summary(
    values: torch.Tensor,
    valid_mask: torch.Tensor,
    weights: torch.Tensor | None,
    milestone: float,
) -> dict[str, object]:
    valid = valid_mask.to(torch.bool)
    flat = values.reshape(-1, values.shape[-1])[valid]
    ratios = pca_explained_variance(flat, weights=weights)
    cum = np.cumsum(ratios)
    k95 = k_for_milestone(ratios, milestone)
    return {
        "n_points": int(flat.shape[0]),
        "n_dimensions": int(flat.shape[1]),
        "pc1_ev": float(ratios[0]) if len(ratios) > 0 else 0.0,
        "pc2_ev": float(ratios[1]) if len(ratios) > 1 else 0.0,
        "pc3_ev": float(ratios[2]) if len(ratios) > 2 else 0.0,
        "pc4_ev": float(ratios[3]) if len(ratios) > 3 else 0.0,
        "cum1_ev": float(cum[0]) if len(cum) > 0 else 0.0,
        "cum2_ev": float(cum[1]) if len(cum) > 1 else float(cum[-1]),
        "cum3_ev": float(cum[2]) if len(cum) > 2 else float(cum[-1]),
        "cum4_ev": float(cum[3]) if len(cum) > 3 else float(cum[-1]),
        "k95": int(k95),
    }


def pca_weight_vector(
    weighting: str,
    disp: torch.Tensor,
    valid_mask: torch.Tensor,
    device: str | torch.device,
) -> torch.Tensor | None:
    valid = valid_mask.to(torch.bool)
    if weighting == "equiv":
        return equiv_weights_disp_len(disp)[0].reshape(-1)[valid].to(device)
    if weighting == "none":
        return None
    raise ValueError(f"unknown weighting: {weighting}")


@torch.no_grad()
def analyze_run(
    run_dir: Path,
    device: str,
    milestone: float,
    center_output_logits: bool,
    weighting: str,
    gt_cache: dict,
) -> list[dict[str, object]]:
    with (run_dir / "run_config.yaml").open() as f:
        cfg = yaml.safe_load(f)
    mc = cfg["model_config"]
    pcfg = cfg.get("process_config", {})

    n_ctx = int(mc["n_ctx"])
    top = int(pcfg["top"])
    holes = pcfg.get("holes", []) or []
    intentions = pcfg.get("intentions", None)
    variant = variant_label(holes, intentions)

    key = gt_cache_key(top, holes, intentions, n_ctx)
    if key not in gt_cache:
        print(f"  [gt] {key}", flush=True)
        gt_cache[key] = compute_ground_truth(top, holes, intentions, n_ctx, device)
    nn_inputs, _gt_proj, valid_mask, disp, _n_support = gt_cache[key]

    ckpt = find_final_checkpoint(run_dir)
    if ckpt is None:
        raise FileNotFoundError(f"No numeric checkpoint in {run_dir}")

    model = load_model(cfg, ckpt, device)
    logits, cache = model.run_with_cache(
        nn_inputs.int(),
        names_filter=lambda name: name == "ln_final.hook_normalized",
    )
    weights = pca_weight_vector(weighting, disp, valid_mask, logits.device)

    base = {
        "run_dir": str(run_dir),
        "checkpoint": str(ckpt),
        "run_number": run_number(run_dir),
        "architecture_family": "Transformer",
        "model_type": "Transformer",
        "variant": variant,
        "walker": WALKER_LABEL[variant],
        "n_layers": int(mc["n_layers"]),
        "n_heads": int(mc["n_heads"]),
        "d_head": int(mc["d_head"]),
        "d_model": int(mc["d_model"]),
        "hidden_size": np.nan,
        "rnn_type": "",
        "center_output_logits": bool(center_output_logits),
        "weighting": weighting,
        "milestone": float(milestone),
    }
    rows = []
    reps = {
        "top": cache["ln_final.hook_normalized"],
        "output_logits": centered_logits(logits) if center_output_logits else logits,
    }
    for representation, values in reps.items():
        row = {
            **base,
            "representation": representation,
            "representation_label": REPRESENTATION_LABEL[representation],
        }
        row.update(pca_row_summary(values, valid_mask, weights, milestone))
        rows.append(row)

    del model, logits, cache, reps
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return rows


def load_rnn_model(cfg: dict, ckpt_path: Path, device: str):
    model = build_recurrent_model(cfg, vocab_size=4, device=device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def analyze_rnn_run(
    run_dir: Path,
    device: str,
    milestone: float,
    center_output_logits: bool,
    weighting: str,
    gt_cache: dict,
) -> list[dict[str, object]]:
    with (run_dir / "run_config.yaml").open() as f:
        cfg = yaml.safe_load(f)
    mc = cfg["model_config"]
    pcfg = cfg.get("process_config", {})

    n_ctx = int(mc["n_ctx"])
    top = int(pcfg["top"])
    holes = pcfg.get("holes", []) or []
    intentions = pcfg.get("intentions", None)
    variant = variant_label(holes, intentions)
    rnn_type = str(mc.get("rnn_type", "RNN")).upper()
    if rnn_type not in {"GRU", "LSTM"}:
        raise ValueError(f"unsupported RNN type for plotting: {rnn_type}")

    key = gt_cache_key(top, holes, intentions, n_ctx)
    if key not in gt_cache:
        print(f"  [gt] {key}", flush=True)
        gt_cache[key] = compute_ground_truth(top, holes, intentions, n_ctx, device)
    nn_inputs, _gt_proj, valid_mask, disp, _n_support = gt_cache[key]

    ckpt = find_final_checkpoint(run_dir)
    if ckpt is None:
        raise FileNotFoundError(f"No numeric checkpoint in {run_dir}")

    model = load_rnn_model(cfg, ckpt, device)
    logits, states = model.forward_with_layer_states(nn_inputs.int())
    layer_states = states["layer_states"]
    top_hidden = layer_states[int(mc["num_layers"]) - 1]
    weights = pca_weight_vector(weighting, disp, valid_mask, logits.device)

    base = {
        "run_dir": str(run_dir),
        "checkpoint": str(ckpt),
        "run_number": run_number(run_dir),
        "architecture_family": rnn_type,
        "model_type": rnn_type,
        "variant": variant,
        "walker": WALKER_LABEL[variant],
        "n_layers": int(mc["num_layers"]),
        "n_heads": np.nan,
        "d_head": np.nan,
        "d_model": np.nan,
        "hidden_size": int(mc["hidden_size"]),
        "rnn_type": rnn_type,
        "center_output_logits": bool(center_output_logits),
        "weighting": weighting,
        "milestone": float(milestone),
    }
    rows = []
    reps = {
        "top": top_hidden,
        "output_logits": centered_logits(logits) if center_output_logits else logits,
    }
    for representation, values in reps.items():
        row = {
            **base,
            "representation": representation,
            "representation_label": REPRESENTATION_LABEL[representation],
        }
        row.update(pca_row_summary(values, valid_mask, weights, milestone))
        rows.append(row)

    del model, logits, states, layer_states, top_hidden, reps
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return rows


def _plot_summary_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    representation: str,
    y_floor: float,
) -> float:
    rng = np.random.default_rng(100 + REPRESENTATION_ORDER.index(representation))
    x_pos = {variant: i for i, variant in enumerate(WALKER_ORDER)}
    family_offset = {"Transformer": -0.24, "GRU": 0.0, "LSTM": 0.24}
    max_out_of_plane = 0.0

    for variant in WALKER_ORDER:
        for family in FAMILY_ORDER:
            sub = df[(df["variant"] == variant) & (df["architecture_family"] == family)].copy()
            if sub.empty:
                continue
            y = 100.0 * np.maximum(0.0, 1.0 - sub["cum2_ev"].to_numpy(dtype=float))
            max_out_of_plane = max(max_out_of_plane, float(np.max(y)))
            y_plot = np.maximum(y, y_floor)
            x0 = x_pos[variant] + family_offset[family]

            # Deterministic jitter keeps all architectures visible within each
            # family while preserving the distribution-summary role.
            jitter = np.linspace(-0.055, 0.055, len(sub))
            jitter += rng.normal(0.0, 0.004, len(sub))
            color = FAMILY_COLOR[family]
            ax.scatter(
                x0 + jitter,
                y_plot,
                s=17,
                marker=FAMILY_MARKER[family],
                color=color,
                edgecolor="white",
                linewidth=0.35,
                alpha=0.9,
                zorder=3,
            )
            q_min, q_med, q_max = np.min(y_plot), np.median(y_plot), np.max(y_plot)
            ax.vlines(x0, q_min, q_max, color=color, linewidth=0.95, alpha=0.9, zorder=2)
            ax.hlines(q_med, x0 - 0.08, x0 + 0.08, color=color, linewidth=1.55, zorder=4)

    ax.set_yscale("log")
    ax.set_xticks([x_pos[v] for v in WALKER_ORDER])
    ax.set_xticklabels([WALKER_LABEL[v] for v in WALKER_ORDER])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _pos: f"{y:g}"))
    ax.grid(axis="y", which="major", color="0.88", linewidth=0.6)
    ax.grid(axis="y", which="minor", color="0.93", linewidth=0.35)
    ax.tick_params(axis="x", length=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(-0.58, len(WALKER_ORDER) - 0.42)
    ax.set_title(REPRESENTATION_LABEL[representation])
    return max_out_of_plane if np.isfinite(max_out_of_plane) else 0.0


def plot_summary(df: pd.DataFrame, out_path: Path) -> None:
    """Compact two-panel plot for all transformer/RNN runs."""
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.45), sharey=True)
    all_out_of_plane = 100.0 * np.maximum(0.0, 1.0 - df["cum2_ev"].to_numpy(dtype=float))
    positive = all_out_of_plane[all_out_of_plane > 0]
    y_floor = max(1e-5, 0.5 * float(positive.min())) if positive.size else 1e-5
    max_values = []
    for ax, representation in zip(axes, REPRESENTATION_ORDER):
        sub = df[df["representation"] == representation]
        max_values.append(_plot_summary_panel(ax, sub, representation, y_floor))

    y_max = max([2.5, *[1.25 * val for val in max_values]])
    for ax in axes:
        ax.set_ylim(y_floor, y_max)
    axes[0].set_ylabel("Variance outside first 2 PCs (%)")

    handles = [
        Line2D(
            [0],
            [0],
            marker=FAMILY_MARKER[family],
            linestyle="-",
            color=FAMILY_COLOR[family],
            markerfacecolor=FAMILY_COLOR[family],
            markeredgecolor="white",
            markeredgewidth=0.4,
            linewidth=1.3,
            label=family,
        )
        for family in FAMILY_ORDER
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        frameon=False,
        bbox_to_anchor=(0.53, 1.03),
        columnspacing=1.5,
        handlelength=1.6,
    )

    fig.tight_layout(pad=0.35, rect=(0.0, 0.0, 1.0, 0.92))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=360, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), dpi=360, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--raw-logits", action="store_false", dest="center_output_logits",
                   help="Use raw logits instead of subtracting each vector's mean.")
    p.add_argument("--out", type=Path, default=OUT_DEFAULT)
    p.set_defaults(center_output_logits=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    runs_root = Path(RUNS_ROOT_DEFAULT)
    runs_root = runs_root if runs_root.is_absolute() else ROOT / runs_root
    out_path = args.out if args.out.is_absolute() else ROOT / args.out
    csv_path = out_path.with_suffix(".csv")

    rnn_inventory = Path(RNN_INVENTORY_DEFAULT)
    rnn_inventory = rnn_inventory if rnn_inventory.is_absolute() else ROOT / rnn_inventory

    rows: list[dict[str, object]] = []
    gt_cache: dict = {}
    run_dirs = iter_table_runs(runs_root, list(D_HEADS_DEFAULT))
    if not run_dirs:
        raise SystemExit(f"No runs found under {runs_root}")

    for i, run_dir in enumerate(run_dirs, start=1):
        print(f"[T {i:02d}/{len(run_dirs):02d}] {run_dir}", flush=True)
        rows.extend(
            analyze_run(
                run_dir,
                device=args.device,
                milestone=MILESTONE_DEFAULT,
                center_output_logits=args.center_output_logits,
                weighting="none",
                gt_cache=gt_cache,
            )
        )

    rnn_dirs = iter_rnn_runs(rnn_inventory, {"GRU", "LSTM"})
    for i, run_dir in enumerate(rnn_dirs, start=1):
        print(f"[R {i:02d}/{len(rnn_dirs):02d}] {run_dir}", flush=True)
        rows.extend(
            analyze_rnn_run(
                run_dir,
                device=args.device,
                milestone=MILESTONE_DEFAULT,
                center_output_logits=args.center_output_logits,
                weighting="none",
                gt_cache=gt_cache,
            )
        )

    df = pd.DataFrame(rows).sort_values(
        ["representation", "variant", "architecture_family", "d_head", "hidden_size", "n_layers", "n_heads", "run_number"]
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    plot_summary(df, out_path)
    print(f"[done] wrote {csv_path}", flush=True)
    print(f"[done] wrote {out_path}", flush=True)
    print(f"[done] wrote {out_path.with_suffix('.png')}", flush=True)


if __name__ == "__main__":
    main()
