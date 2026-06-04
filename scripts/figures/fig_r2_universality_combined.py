"""Combined real-datapoint R2 and universality diagnostics.

This figure joins the hook-wise subspace R2 profiles from fig_r2_combined with
the post-attention/post-MLP universality diagnostics from fig_universality_main.
All panels are computed from real datapoints rather than synthetic feature
grids.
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lattice_walk_repro.analysis.r2 import HOOK_NAMES_ALL, compute_r2_profile_extended  # noqa: E402
from lattice_walk_repro.analysis.style import MARKERS as R2_MARKERS  # noqa: E402
from scripts.figures.fig_universality import (  # noqa: E402
    GROUP_COLORS,
    GROUP_ORDER,
    _feature_bar_data,
    _group_cka_from_state_matrix,
    _ordered_summary,
    _plot_feature_bars,
    _plot_group_cka_pair,
)
from scripts._shared.run_selections import (  # noqa: E402
    PAPER_UNIVERSALITY_RUN_TABLE,
    adamw_nowd_universality_run_table,
    resolve_run_dir,
)

DEFAULT_OUT = ROOT / "outputs/figs/fig_r2_universality_combined.pdf"

R2_DISPLAY = {
    "V1": "Walker L",
    "V2": "Walker D",
    "V3-1L": "Walker O-1L",
    "V3-2L": "Walker O-2L",
}


mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.titlesize": 8.2,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 7.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
})


def _main_text_r2_specs(preset: str, d_head: int) -> list[tuple[str, str, str, str]]:
    if preset == "paper":
        specs = [
            spec for spec in PAPER_UNIVERSALITY_RUN_TABLE
            if f"DH {d_head}" in spec[3]
        ]
    elif preset == "adamw-nowd":
        specs = adamw_nowd_universality_run_table([d_head])
    else:
        raise ValueError(f"unknown run preset: {preset}")

    # The hook-wise profile is meant to match the main text walker selections:
    # Walker L/D, Walker O with one layer and two heads, and Walker O with two
    # layers and two heads. The universality bar panel separately includes the
    # O-1L/H1 architecture.
    wanted = {
        "V1": lambda label: True,
        "V2": lambda label: True,
        "V3-1L": lambda label: "H 2" in label or "H2" in label,
        "V3-2L": lambda label: True,
    }
    out = []
    seen = set()
    for spec in specs:
        group = spec[2]
        if group in wanted and wanted[group](spec[3]) and group not in seen:
            out.append(spec)
            seen.add(group)
    missing = set(R2_DISPLAY) - seen
    if missing:
        raise ValueError(f"missing R2 profile run(s) for groups: {sorted(missing)}")
    return out


def _compute_r2_profiles(
    specs: list[tuple[str, str, str, str]],
    device: str,
    preset: str,
    selected_runs_root: str,
) -> tuple[dict[str, dict[str, list[float]]], list[tuple[str, str]]]:
    gt_cache: dict = {}
    profiles: dict[str, dict[str, list[float]]] = {}
    order: list[tuple[str, str]] = []
    for sweep, run_name, group, _label in specs:
        run_dir = resolve_run_dir(ROOT, selected_runs_root, sweep, run_name)
        display = R2_DISPLAY[group]
        print(f"[{display}] hook-wise R2 profile from {preset}: {run_name}", flush=True)
        profiles[group] = compute_r2_profile_extended(run_dir, device, gt_cache)
        order.append((group, display))
    return profiles, order


def _load_q_effective_forward_r2(
    csv_path: Path,
    d_head: int,
    order: list[tuple[str, str]],
) -> dict[str, list[float]]:
    """Load forward-direction (activations -> q_effective) R² values for the
    requested d_head from the CSV emitted by
    plot_activation_to_feature_r2_all_dheads.py.

    Returns a dict {group: list[float|nan]} aligned to HOOK_NAMES_ALL (6 hooks).
    L2 positions will be NaN for 1-layer networks.
    """
    df = pd.read_csv(csv_path)
    # Prefer 'q_effective' metric; fall back to 'logprob' if the CSV predates
    # the q_effective change (e.g. the sister agent hasn't run yet).
    metric_col = "q_effective"
    sub = df[(df["d_head"] == d_head) & (df["metric"] == metric_col)]
    if sub.empty:
        print(
            f"[r2_universality_combined] WARNING: metric='{metric_col}' not found in {csv_path}; "
            "falling back to 'logprob'.",
            flush=True,
        )
        metric_col = "logprob"
        sub = df[(df["d_head"] == d_head) & (df["metric"] == metric_col)]

    hook_order = [tl for tl, _ in HOOK_NAMES_ALL]
    out: dict[str, list[float]] = {}
    for group, _label in order:
        gdf = sub[sub["group"] == group]
        if gdf.empty:
            raise ValueError(
                f"no forward-direction {metric_col} R² rows for group {group} at "
                f"d_head={d_head} in {csv_path}"
            )
        gdf = gdf.set_index("hook")
        vals = []
        for h in hook_order:
            if h in gdf.index:
                vals.append(float(gdf.loc[h, "value"]))
            else:
                vals.append(float("nan"))
        out[group] = vals
    return out


def _plot_r2_profiles(
    axes,
    profiles: dict[str, dict[str, list[float]]],
    q_forward: dict[str, list[float]],
    order: list[tuple[str, str]],
) -> list[object]:
    """Top axis (A): activations -> q_effective (forward direction).
    Bottom axis (B): geometric features -> activations (reverse direction).
    Both axes use 6 hooks (HOOK_NAMES_ALL); L2 positions are NaN for 1-layer nets.
    """
    x_hook = np.arange(len(HOOK_NAMES_ALL))
    tick_labels = [tick for _, tick in HOOK_NAMES_ALL]
    panels = [
        (
            axes[0],
            r"activations $\;\to\;\mathbf{q}_t$",
            q_forward,
        ),
        (
            axes[1],
            r"$[x_t/t,\, y_t/t,\, \log t]\;\to\;$activations",
            {g: profiles[g]["r2_3d"] for g in profiles},
        ),
    ]
    handles = []
    for ax, title, data in panels:
        for group, label in order:
            vals = data[group]
            line, = ax.plot(
                x_hook,
                vals,
                color=GROUP_COLORS[group],
                marker=R2_MARKERS[group],
                markersize=4.1,
                linewidth=1.25,
                label=label,
            )
            if ax is axes[0]:
                handles.append(line)
        ax.set_xticks(x_hook)
        ax.set_xticklabels(tick_labels)
        ax.set_ylim(0, 1.05)
        ax.yaxis.grid(True, color="#e8e8e8", linewidth=0.65)
        ax.set_axisbelow(True)
        ax.set_title(title, pad=3.5, loc="left")
        ax.set_ylabel(r"$R^2$")
    return handles


def _add_panel_label(ax, label: str, x: float = -0.12, y: float = 1.07) -> None:
    ax.text(
        x,
        y,
        f"({label})",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.3,
        fontweight="bold",
    )


def _write_r2_csv(
    csv_path: Path,
    profiles: dict[str, dict[str, list[float]]],
    q_forward: dict[str, list[float]],
    order: list[tuple[str, str]],
) -> None:
    rows = []
    for group, label in order:
        for metric, values in [
            ("geometric_subspace_r2_reverse", profiles[group]["r2_3d"]),
            ("q_effective_decode_r2_forward", q_forward[group]),
        ]:
            for (hook, hook_label), value in zip(HOOK_NAMES_ALL, values):
                rows.append({
                    "group": group,
                    "label": label,
                    "metric": metric,
                    "hook": hook,
                    "hook_label": hook_label.replace("\n", " "),
                    "value": float(value),
                })
    pd.DataFrame(rows).to_csv(csv_path, index=False)


def plot_combined(
    universality_in: Path,
    out_path: Path,
    summary: pd.DataFrame,
    profiles: dict[str, dict[str, list[float]]],
    q_forward: dict[str, list[float]],
    r2_order: list[tuple[str, str]],
    d_head: int,
    exclude_d_heads: set[int],
) -> None:
    K_state_pre = pd.read_csv(universality_in / "cka_state_pre_mlp.csv", index_col=0)
    K_state_post = pd.read_csv(universality_in / "cka_state_post_mlp.csv", index_col=0)
    common_labels = K_state_pre.index.intersection(K_state_post.index)
    cka_summary = _ordered_summary(summary, labels_available=common_labels, exclude_d_heads=exclude_d_heads)
    K_pre = _group_cka_from_state_matrix(K_state_pre, cka_summary).loc[GROUP_ORDER, GROUP_ORDER]
    K_post = _group_cka_from_state_matrix(K_state_post, cka_summary).loc[GROUP_ORDER, GROUP_ORDER]
    bar_df = _feature_bar_data(universality_in, d_head=d_head, exclude_d_heads=exclude_d_heads)

    fig = plt.figure(figsize=(7.35, 4.55), constrained_layout=False)
    gs = fig.add_gridspec(
        2,
        2,
        left=0.075,
        right=0.975,
        bottom=0.095,
        top=0.820,
        height_ratios=[0.92, 1.08],
        width_ratios=[1.0, 1.55],
        hspace=0.58,
        wspace=0.32,
    )

    r2_gs = gs[:, 0].subgridspec(2, 1, hspace=0.48)
    ax_r2_logprob = fig.add_subplot(r2_gs[0, 0])
    ax_r2_geom = fig.add_subplot(r2_gs[1, 0], sharey=ax_r2_logprob)
    r2_handles = _plot_r2_profiles(
        [ax_r2_logprob, ax_r2_geom], profiles, q_forward, r2_order
    )
    fig.legend(
        r2_handles,
        [label for _group, label in r2_order],
        loc="upper left",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.075, 0.985),
        handlelength=1.45,
        columnspacing=0.95,
    )

    ax_bar = fig.add_subplot(gs[0, 1])
    _plot_feature_bars(
        ax_bar,
        bar_df,
        "",
    )
    ax_bar.set_xlabel("")
    ax_bar.text(
        0.0,
        1.18,
        r"geometric feature subspace: $[x_t/t,\,y_t/t,\,\log t]\to$ activations",
        transform=ax_bar.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.7,
    )
    ax_bar.legend(
        frameon=False,
        ncol=3,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        borderaxespad=0.0,
        handlelength=1.55,
        columnspacing=1.05,
    )

    cka_gs = gs[1, 1].subgridspec(
        1,
        3,
        width_ratios=[1.0, 1.0, 0.075],
        wspace=0.48,
    )
    ax_pre = fig.add_subplot(cka_gs[0, 0])
    ax_post = fig.add_subplot(cka_gs[0, 1])
    cax = fig.add_subplot(cka_gs[0, 2])
    im = _plot_group_cka_pair([ax_pre, ax_post], K_pre, K_post, annot_fontsize=6)
    ax_post.tick_params(labelleft=False)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("mean linear CKA", rotation=270, labelpad=9)
    cb.outline.set_visible(False)
    cax.tick_params(labelsize=6.4)

    _add_panel_label(ax_r2_logprob, "A", x=-0.18, y=1.18)
    _add_panel_label(ax_r2_geom, "B", x=-0.18, y=1.05)
    _add_panel_label(ax_bar, "C", x=-0.070, y=1.18)
    _add_panel_label(ax_pre, "D", x=-0.22, y=1.08)
    _add_panel_label(ax_post, "E", x=-0.22, y=1.08)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    png_path = out_path.with_suffix(".png")
    fig.savefig(png_path, dpi=320)
    plt.close(fig)


DEFAULT_FORWARD_Q_CSV = ROOT / "outputs/figs/fig_activation_to_feature_r2_all_dheads.csv"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--universality-in", type=Path, default=ROOT / "results/universality_adamw_nowd")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument(
        "--forward-q-csv",
        type=Path,
        default=DEFAULT_FORWARD_Q_CSV,
        help="CSV produced by plot_activation_to_feature_r2_all_dheads.py; "
             "must contain metric='q_effective' rows (or 'logprob' as fallback). "
             "Used to populate panel A (activations -> q_effective).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    universality_in = args.universality_in
    if not universality_in.is_absolute():
        universality_in = ROOT / universality_in
    out_path = args.out
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    exclude_d_heads = {8}

    r2_specs = _main_text_r2_specs("adamw-nowd", 64)
    profiles, r2_order = _compute_r2_profiles(
        r2_specs,
        args.device,
        "adamw-nowd",
        "data/selected_runs",
    )
    forward_q_csv = args.forward_q_csv
    if not forward_q_csv.is_absolute():
        forward_q_csv = ROOT / forward_q_csv
    q_forward = _load_q_effective_forward_r2(forward_q_csv, 64, r2_order)
    summary = pd.read_csv(universality_in / "summary.csv")
    plot_combined(
        universality_in,
        out_path,
        summary,
        profiles,
        q_forward,
        r2_order,
        64,
        exclude_d_heads,
    )
    _write_r2_csv(out_path.with_suffix(".csv"), profiles, q_forward, r2_order)
    print(f"Saved {out_path}", flush=True)
    print(f"Saved {out_path.with_suffix('.png')}", flush=True)
    print(f"Saved {out_path.with_suffix('.csv')}", flush=True)


if __name__ == "__main__":
    main()
