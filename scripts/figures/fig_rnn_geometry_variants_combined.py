"""Camera-ready combined figure: LSTM (panel A) and GRU (panel B) hidden-state
geometry at H=128, across depths and walkers.

Layout: two 3x3 sub-grids placed side-by-side horizontally. Within each
sub-grid, columns are Walker L / D / O and rows are (L=1 top hidden),
(L=2 layer_0), (L=2 layer_1, top hidden). Row labels appear once on the
left edge of the LSTM panel, since both panels share the same row
structure. Per-cell title is suppressed; the explained variance is
annotated as a small label inside each cell. Colorbar is discrete since
the colouring variable (context position t) is an integer 1..7.

Outputs:
  results/rnn_universality/fig_rnn_geometry_variants_combined.{pdf,png}
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lattice_walk_repro.analysis.rnn import collect_run as collect_rnn_run
from lattice_walk_repro.analysis.geometry import (
    align_pca_signs_to_reference,
    collect_state_means,
)


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.0,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


WALKER_COL_LABEL = {
    "L": "Walker L (single endpoint)",
    "D": "Walker D (multi-endpoint)",
    "O": "Walker O (obstacle)",
}

ROW_SPECS: list[tuple[int, int, str]] = [
    (1, 0, r"$L{=}1$, layer 0" + "\n(top)"),
    (2, 0, r"$L{=}2$, layer 0"),
    (2, 1, r"$L{=}2$, layer 1" + "\n(top)"),
]

WALKER_COLS = ["L", "D", "O"]
ARCH_LABELS = [("A", "LSTM"), ("B", "GRU")]

# Context position t is an integer in 1..7, so the colour scale is
# inherently discrete. Building a 7-band ListedColormap from viridis and
# pairing it with a BoundaryNorm gives clean stepped colours both in the
# scatter and on the colorbar.
T_VALUES = np.arange(1, 8)
T_CMAP = mcolors.ListedColormap(plt.get_cmap("viridis")(np.linspace(0.05, 0.95, len(T_VALUES))))
T_NORM = mcolors.BoundaryNorm(np.arange(0.5, len(T_VALUES) + 1.5), T_CMAP.N)


def plot_cell(ax, panel: dict, *, elev: float = 22, azim: float = -58):
    coords = panel["coords"]
    sc = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        coords[:, 2],
        c=panel["color"],
        cmap=T_CMAP,
        norm=T_NORM,
        s=7,
        alpha=0.92,
        linewidths=0.0,
        depthshade=False,
    )
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_zlabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])

    # Equal aspect per axis in data units.
    eps = 1e-9
    ranges = [
        max(float(coords[:, i].max() - coords[:, i].min()), eps) for i in range(3)
    ]
    ax.set_box_aspect(ranges)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        axis.pane.set_edgecolor((0.86, 0.86, 0.86, 1.0))
        axis._axinfo["grid"]["color"] = (0.92, 0.92, 0.92, 1.0)
        axis._axinfo["grid"]["linewidth"] = 0.4

    ex = panel["explained"]
    ax.text2D(
        0.02,
        0.02,
        f"PC1 {ex[0] * 100:.0f}% · PC2 {ex[1] * 100:.0f}% · PC3 {ex[2] * 100:.0f}%",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=5.8,
        color="0.25",
    )
    return sc


def load_panels(
    inventory: pd.DataFrame, rnn_type: str, hidden_size: int, device: str, gt_cache: dict
) -> dict[tuple[int, int, str], dict]:
    inv = inventory[
        (inventory["hidden_size"] == hidden_size) & (inventory["rnn_type"] == rnn_type)
    ]
    loaded_runs: dict[tuple[int, str], dict] = {}
    for L, _, _ in ROW_SPECS:
        for walker in WALKER_COLS:
            if (L, walker) in loaded_runs:
                continue
            sub = inv[(inv["num_layers"] == L) & (inv["walker_code"] == walker)]
            if sub.empty:
                print(f"[warn] no {rnn_type} run for L={L} walker={walker}")
                continue
            run_dir = ROOT / sub.iloc[0]["run_path"]
            if not run_dir.exists():
                run_dir = Path(sub.iloc[0]["run_path"])
            print(f"[load {rnn_type}] L={L} walker={walker} :: {run_dir.name}")
            loaded_runs[(L, walker)] = collect_rnn_run(run_dir, device, gt_cache)

    panels: dict[tuple[int, int, str], dict] = {}
    for L, layer_idx, _ in ROW_SPECS:
        for walker in WALKER_COLS:
            run = loaded_runs.get((L, walker))
            if run is None:
                continue
            hook_name = f"rnn.layer_{layer_idx}.hook_hidden"
            hook_short = f"layer_{layer_idx}"
            ms = collect_state_means(run, [(hook_name, hook_short)])
            if ms:
                panels[(L, layer_idx, walker)] = ms[0]
    return panels


def align_panel_signs_by_walker(
    panels_by_arch: dict[str, dict[tuple[int, int, str], dict]]
) -> None:
    """Use one display orientation per walker across architecture/depth cells."""
    for walker in WALKER_COLS:
        reference = panels_by_arch.get("LSTM", {}).get((1, 0, walker))
        if reference is None:
            for _, rnn_type in ARCH_LABELS:
                panels = panels_by_arch.get(rnn_type, {})
                for L, layer_idx, _ in ROW_SPECS:
                    reference = panels.get((L, layer_idx, walker))
                    if reference is not None:
                        break
                if reference is not None:
                    break
        if reference is None:
            continue

        for _, rnn_type in ARCH_LABELS:
            panels = panels_by_arch.get(rnn_type, {})
            for L, layer_idx, _ in ROW_SPECS:
                panel = panels.get((L, layer_idx, walker))
                if panel is None or panel is reference:
                    continue
                signs = align_pca_signs_to_reference(panel, reference)
                if signs is not None and np.any(signs < 0):
                    sign_label = ", ".join(f"PC{i + 1}={signs[i]:+.0f}" for i in range(3))
                    print(
                        f"[align] {rnn_type} L={L} layer={layer_idx} walker={walker}: "
                        f"{sign_label}"
                    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inventory",
        type=Path,
        default=ROOT / "results/rnn_universality/run_inventory.csv",
    )
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results/rnn_universality/fig_rnn_geometry_variants_combined",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    inv = pd.read_csv(args.inventory)
    gt_cache: dict = {}
    panels_by_arch: dict[str, dict[tuple[int, int, str], dict]] = {
        rnn_type: load_panels(inv, rnn_type, args.hidden_size, args.device, gt_cache)
        for _, rnn_type in ARCH_LABELS
    }
    align_panel_signs_by_walker(panels_by_arch)

    n_rows_per_panel = len(ROW_SPECS)
    n_cols = len(WALKER_COLS)

    # Horizontal layout: LSTM on the left, GRU on the right. The two panels
    # share the same row structure (L=1 top, L=2 layer_0, L=2 layer_1), so
    # row labels are written once on the left edge of the LSTM panel only.
    # A wide outer gap visually separates the two architectures.
    fig = plt.figure(figsize=(13.2, 4.6))
    outer = gridspec.GridSpec(
        nrows=1,
        ncols=2,
        figure=fig,
        wspace=0.12,
        width_ratios=[1, 1],
        top=0.86,
        bottom=0.04,
        left=0.06,
        right=0.94,
    )

    panel_tops: list[float] = []
    panel_lefts: list[float] = []
    sc_handle = None
    for outer_idx, (letter, rnn_type) in enumerate(ARCH_LABELS):
        panels = panels_by_arch[rnn_type]
        is_first = outer_idx == 0
        n_label_cols = 1 if is_first else 0
        inner = gridspec.GridSpecFromSubplotSpec(
            nrows=n_rows_per_panel + 1,
            ncols=n_cols + n_label_cols,
            subplot_spec=outer[outer_idx],
            wspace=0.05,
            hspace=0.08,
            height_ratios=[0.16] + [1.0] * n_rows_per_panel,
            width_ratios=([0.18] if is_first else []) + [1.0] * n_cols,
        )

        # Column headers (Walker L / D / O)
        for c, walker in enumerate(WALKER_COLS):
            ax_header = fig.add_subplot(inner[0, c + n_label_cols])
            ax_header.axis("off")
            ax_header.text(
                0.5,
                0.30,
                WALKER_COL_LABEL[walker],
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="semibold",
            )

        if is_first:
            # Blank corner cell so the corner stays empty (the section title
            # goes above the whole subgrid via fig.text below).
            ax_corner = fig.add_subplot(inner[0, 0])
            ax_corner.axis("off")

        # Capture this subgrid's top y-coordinate and left x-coordinate for
        # later section-title placement.
        first_cell_bbox = inner[0, n_label_cols].get_position(fig)
        panel_tops.append(first_cell_bbox.y1)
        if is_first:
            panel_lefts.append(inner[0, 0].get_position(fig).x0)
        else:
            panel_lefts.append(first_cell_bbox.x0)

        # Row labels (LSTM panel only) + scatter cells
        for r, (L, layer_idx, row_label) in enumerate(ROW_SPECS):
            if is_first:
                ax_rowlabel = fig.add_subplot(inner[r + 1, 0])
                ax_rowlabel.axis("off")
                ax_rowlabel.text(
                    0.92,
                    0.5,
                    row_label,
                    ha="right",
                    va="center",
                    fontsize=8.0,
                    fontweight="medium",
                    rotation=0,
                )

            for c, walker in enumerate(WALKER_COLS):
                ax = fig.add_subplot(inner[r + 1, c + n_label_cols], projection="3d")
                panel = panels.get((L, layer_idx, walker))
                if panel is None:
                    ax.axis("off")
                    continue
                sc_handle = plot_cell(ax, panel)

    # Section titles above each subgrid, in figure coordinates.
    for outer_idx, (letter, rnn_type) in enumerate(ARCH_LABELS):
        y = panel_tops[outer_idx] + 0.025
        x = panel_lefts[outer_idx]
        fig.text(
            x,
            y,
            letter,
            ha="left",
            va="bottom",
            fontsize=14.5,
            fontweight="bold",
        )
        fig.text(
            x + 0.025,
            y + 0.003,
            f"{rnn_type} (hidden size $H={args.hidden_size}$)",
            ha="left",
            va="bottom",
            fontsize=10.0,
            fontweight="semibold",
        )

    # Discrete colorbar at the right side.
    cbar_ax = fig.add_axes([0.955, 0.10, 0.011, 0.66])
    if sc_handle is not None:
        cbar = fig.colorbar(sc_handle, cax=cbar_ax, ticks=T_VALUES, boundaries=np.arange(0.5, len(T_VALUES) + 1.5))
        cbar.set_label("context position $t$", fontsize=7.5)
        cbar.outline.set_linewidth(0.5)
        cbar.ax.tick_params(labelsize=6.5, length=2.0, width=0.5)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        p = args.out.with_suffix(f".{suffix}")
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print(f"Wrote {p}")
    plt.close(fig)



if __name__ == "__main__":
    main()
