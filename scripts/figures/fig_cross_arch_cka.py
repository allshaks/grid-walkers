"""Combined cross-architecture residual/hidden-state lCKA matrices.

Reads the per-walker matrices produced by ``scripts/caches/rnn_transformer_cka.py``
and renders one camera-ready side-by-side figure. The row/column order is
chosen for interpretability rather than inherited from the CSV:

  1. Transformer residual-stream stages in computational order.
  2. LSTM hidden states grouped as L1 h0, L2 h0, L2 h1.
  3. GRU hidden states grouped as L1 h0, L2 h0, L2 h1.

Within each RNN block, hidden sizes increase as 16, 32, 64, 128, 256.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lattice_walk_repro.plot_utils import save_all  # noqa: E402


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 7.2,
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "legend.fontsize": 7.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


WALKERS = ["L", "D", "O"]
WALKER_TITLES = {"L": "Walker L", "D": "Walker D", "O": "Walker O"}
WIDTH_ORDER = {16: 0, 32: 1, 64: 2, 128: 3, 256: 4}
CELL_ORDER = {"LSTM": 0, "GRU": 1}
BLOCK_ORDER = {
    ("LSTM", 1, 0): 1,
    ("LSTM", 2, 0): 2,
    ("LSTM", 2, 1): 3,
    ("GRU", 1, 0): 4,
    ("GRU", 2, 0): 5,
    ("GRU", 2, 1): 6,
}
BLOCK_LABELS = {
    "T": "T\nresid",
    ("LSTM", 1, 0): "LSTM\nL1 h0",
    ("LSTM", 2, 0): "LSTM\nL2 h0",
    ("LSTM", 2, 1): "LSTM\nL2 h1",
    ("GRU", 1, 0): "GRU\nL1 h0",
    ("GRU", 2, 0): "GRU\nL2 h0",
    ("GRU", 2, 1): "GRU\nL2 h1",
}
X_BLOCK_LABELS = {
    "T\nresid": "T",
    "LSTM\nL1 h0": "LSTM L1 h0",
    "LSTM\nL2 h0": "LSTM L2 h0",
    "LSTM\nL2 h1": "LSTM L2 h1",
    "GRU\nL1 h0": "GRU L1 h0",
    "GRU\nL2 h0": "GRU L2 h0",
    "GRU\nL2 h1": "GRU L2 h1",
}

RNN_RE = re.compile(r"^R-(?P<cell>GRU|LSTM)-L(?P<depth>[12])-H(?P<width>\d+)\.layer_(?P<layer>[01])$")

def transformer_key(label: str) -> tuple:
    if label == "T.pre":
        return (0, -1, 0)
    match = re.match(r"^T\.L(?P<layer>\d+)\.(?P<stage>post_attn|post_mlp)$", label)
    if not match:
        raise ValueError(f"unrecognized transformer label: {label}")
    layer = int(match.group("layer"))
    stage_order = {"post_attn": 1, "post_mlp": 2}[match.group("stage")]
    return (0, layer, stage_order)


def label_key(label: str) -> tuple:
    if label.startswith("T."):
        return (0, *transformer_key(label), label)
    match = RNN_RE.match(label)
    if not match:
        raise ValueError(f"unrecognized CKA label: {label}")
    cell = match.group("cell")
    depth = int(match.group("depth"))
    width = int(match.group("width"))
    layer = int(match.group("layer"))
    block = BLOCK_ORDER[(cell, depth, layer)]
    return (
        block,
        CELL_ORDER[cell],
        depth,
        layer,
        WIDTH_ORDER.get(width, width),
        label,
    )


def block_id(label: str):
    if label.startswith("T."):
        return "T"
    match = RNN_RE.match(label)
    if not match:
        raise ValueError(f"unrecognized CKA label: {label}")
    return (match.group("cell"), int(match.group("depth")), int(match.group("layer")))


def reorder_matrix(matrix: pd.DataFrame) -> pd.DataFrame:
    labels = sorted(matrix.index.tolist(), key=label_key)
    return matrix.loc[labels, labels]


def block_centers_and_bounds(labels: list[str]) -> tuple[list[float], list[str], list[int]]:
    centers = []
    tick_labels = []
    bounds = []
    start = 0
    prev = block_id(labels[0])
    for i, label in enumerate(labels + [None]):
        current = None if label is None else block_id(label)
        if current != prev:
            end = i
            centers.append((start + end - 1) / 2)
            tick_labels.append(BLOCK_LABELS[prev])
            bounds.append(end)
            start = i
            prev = current
    return centers, tick_labels, bounds[:-1]


def summary_values(summary: pd.DataFrame, walker: str) -> dict[str, float]:
    sub = summary[summary["walker_code"] == walker]
    vals = {}
    for _, row in sub.iterrows():
        vals[str(row["block"])] = float(row["mean"])
    return {
        "T-T": vals["within_Transformer_resid"],
        "R-R": vals["within_RNN_layers"],
        "R-T": vals["RNN_layers_vs_Transformer_resid"],
    }


def plot_combined(input_dir: Path, out_stem: Path):
    summary = pd.read_csv(input_dir / "cka_residual_block_summary.csv")
    matrices = {
        walker: reorder_matrix(
            pd.read_csv(input_dir / f"cka_residual_matrix_walker_{walker}.csv", index_col=0)
        )
        for walker in WALKERS
    }

    fig = plt.figure(figsize=(7.55, 2.9), constrained_layout=True)
    grid = fig.add_gridspec(1, len(WALKERS) + 1, width_ratios=[1, 1, 1, 0.045])
    axes = [fig.add_subplot(grid[0, i]) for i in range(len(WALKERS))]
    cax = fig.add_subplot(grid[0, -1])
    im = None
    for ax, walker in zip(axes, WALKERS):
        matrix = matrices[walker]
        labels = matrix.index.tolist()
        centers, tick_labels, bounds = block_centers_and_bounds(labels)
        im = ax.imshow(matrix.values, vmin=0.0, vmax=1.0, cmap="viridis", interpolation="nearest")

        for bound in bounds:
            lw = 1.25 if bound == bounds[0] else 0.75
            ax.axhline(bound - 0.5, color="white", lw=lw)
            ax.axvline(bound - 0.5, color="white", lw=lw)

        ax.set_xticks(centers)
        ax.set_xticklabels(
            [X_BLOCK_LABELS[label] for label in tick_labels],
            rotation=45,
            ha="right",
            rotation_mode="anchor",
        )
        ax.set_yticks(centers)
        if ax is axes[0]:
            ax.set_yticklabels(tick_labels)
        else:
            ax.set_yticklabels([])
        ax.tick_params(length=0)

        vals = summary_values(summary, walker)
        ax.set_title(
            f"{WALKER_TITLES[walker]}\n"
            f"T-T {vals['T-T']:.2f} | R-R {vals['R-R']:.2f} | R-T {vals['R-T']:.2f}"
        )

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("linear CKA")

    save_all(fig, out_stem, dpi=270)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT / "results/rnn_universality/cross_arch_cka",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results/rnn_universality/cross_arch_cka/fig_cka_residual_all_walkers",
    )
    parser.add_argument(
        "--paper-fig-dir",
        type=Path,
        default=None,
        help="Optional manuscript figure directory; writes a paper copy there.",
    )
    args = parser.parse_args()

    plot_combined(args.input_dir, args.out)
    if args.paper_fig_dir is not None:
        plot_combined(args.input_dir, args.paper_fig_dir / "fig_cka_residual_all_walkers")


if __name__ == "__main__":
    main()
