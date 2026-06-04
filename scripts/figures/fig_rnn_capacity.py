"""Camera-ready capacity-scan plots for the RNN zoo.

The script writes two figures:
  - predictive loss vs hidden size;
  - held-out OLS-CV R² for encode/decode directions and both targets.

Inputs are produced by ``scripts/caches/analyze_rnn_zoo.py``:
  - ``rnn_zoo_representation.csv`` (one row per hook)
  - ``rnn_zoo_losses.csv`` (one row per run)

Usage:
    uv run python scripts/figures/fig_rnn_capacity.py \\
        --representation results/rnn_universality/rnn_zoo_representation.csv \\
        --losses results/rnn_universality/rnn_zoo_losses.csv \\
        --paper-fig-dir "outputs/figs"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lattice_walk_repro.plot_utils import save_all  # noqa: E402


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 7.5,
        "axes.titlesize": 8.4,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


WALKER_ORDER = ["L", "D", "O"]
WALKER_TITLES = {
    "L": "Walker L",
    "D": "Walker D",
    "O": "Walker O",
}

R2_SERIES_STYLES = {
    ("LSTM", 1, 0): {"color": "#2c7f73", "marker": "o", "ls": "-", "label": "LSTM L1 h0"},
    ("LSTM", 2, 0): {"color": "#64aaa1", "marker": "^", "ls": ":", "label": "LSTM L2 h0"},
    ("LSTM", 2, 1): {"color": "#155a52", "marker": "s", "ls": "-", "label": "LSTM L2 h1"},
    ("LSTM", 1, "logits"): {"color": "#2c7f73", "marker": "*", "ls": "-.", "label": "LSTM L1 logits"},
    ("LSTM", 2, "logits"): {"color": "#155a52", "marker": "*", "ls": "-.", "label": "LSTM L2 logits"},
    ("GRU", 1, 0): {"color": "#b66b33", "marker": "o", "ls": "--", "label": "GRU L1 h0"},
    ("GRU", 2, 0): {"color": "#d79558", "marker": "^", "ls": ":", "label": "GRU L2 h0"},
    ("GRU", 2, 1): {"color": "#7b4420", "marker": "s", "ls": "--", "label": "GRU L2 h1"},
    ("GRU", 1, "logits"): {"color": "#b66b33", "marker": "*", "ls": "-.", "label": "GRU L1 logits"},
    ("GRU", 2, "logits"): {"color": "#7b4420", "marker": "*", "ls": "-.", "label": "GRU L2 logits"},
}
R2_SERIES_ORDER = list(R2_SERIES_STYLES)

LOSS_SERIES_STYLES = {
    ("LSTM", 1): {"color": "#2c7f73", "marker": "o", "ls": "-", "label": "LSTM L1"},
    ("LSTM", 2): {"color": "#155a52", "marker": "s", "ls": "-", "label": "LSTM L2"},
    ("GRU", 1): {"color": "#b66b33", "marker": "o", "ls": "--", "label": "GRU L1"},
    ("GRU", 2): {"color": "#7b4420", "marker": "s", "ls": "--", "label": "GRU L2"},
}
LOSS_SERIES_ORDER = list(LOSS_SERIES_STYLES)


def load_layer_data(representation_csv: Path, losses_csv: Path) -> pd.DataFrame:
    rep = pd.read_csv(representation_csv)
    losses = pd.read_csv(losses_csv)

    layer_hooks = {
        "rnn.layer_0.hook_hidden": 0,
        "rnn.layer_1.hook_hidden": 1,
        "output_layer.hook_logits": "logits",
    }
    df = rep[rep["hook"].isin(layer_hooks)].copy()
    df["hidden_layer"] = df["hook"].map(layer_hooks)
    df = df[
        ((df["num_layers"] == 1) & (df["hidden_layer"].isin([0, "logits"])))
        | ((df["num_layers"] == 2) & (df["hidden_layer"].isin([0, 1, "logits"])))
    ].copy()

    loss_cols = ["sweep_dir", "run_name", "excess_val_loss", "excess_test_loss"]
    return df.merge(losses[loss_cols], on=["sweep_dir", "run_name"], how="left")


def load_loss_data(losses_csv: Path) -> pd.DataFrame:
    return pd.read_csv(losses_csv).copy()


def walkers_present(df: pd.DataFrame) -> list[str]:
    present = set(df["walker_code"].unique())
    return [w for w in WALKER_ORDER if w in present]


def style_axis(ax, *, show_xlabel: bool, ylabel: str | None = None):
    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 32, 64, 128, 256])
    ax.set_xticklabels(["16", "32", "64", "128", "256"])
    ax.grid(True, ls=":", lw=0.55, color="0.83")
    if show_xlabel:
        ax.set_xlabel("hidden size H")
    else:
        ax.tick_params(labelbottom=False)
    if ylabel:
        ax.set_ylabel(ylabel)


def plot_loss_panel(ax, walker_df: pd.DataFrame):
    for rnn_type, num_layers in LOSS_SERIES_ORDER:
        sub = walker_df[
            (walker_df["rnn_type"] == rnn_type)
            & (walker_df["num_layers"] == num_layers)
        ].sort_values("hidden_size")
        if sub.empty:
            continue
        style = LOSS_SERIES_STYLES[(rnn_type, num_layers)]
        ax.plot(
            sub["hidden_size"].astype(float),
            sub["excess_val_loss"].astype(float),
            color=style["color"],
            marker=style["marker"],
            ls=style["ls"],
            lw=1.45,
            ms=4.0,
            label=style["label"],
        )


def plot_r2_panel(ax, walker_df: pd.DataFrame, y_col: str):
    for rnn_type, num_layers, hidden_layer in R2_SERIES_ORDER:
        sub = walker_df[
            (walker_df["rnn_type"] == rnn_type)
            & (walker_df["num_layers"] == num_layers)
            & (walker_df["hidden_layer"] == hidden_layer)
        ].sort_values("hidden_size")
        if sub.empty:
            continue
        style = R2_SERIES_STYLES[(rnn_type, num_layers, hidden_layer)]
        ax.plot(
            sub["hidden_size"].astype(float),
            sub[y_col].astype(float),
            color=style["color"],
            marker=style["marker"],
            ls=style["ls"],
            lw=1.35,
            ms=3.8,
            label=style["label"],
        )


def plot_loss_figure(loss_df: pd.DataFrame, out_stem: Path):
    walkers = walkers_present(loss_df)
    fig, axes = plt.subplots(1, len(walkers), figsize=(7.15, 1.95), sharey=True)
    if len(walkers) == 1:
        axes = np.array([axes])

    positive = loss_df["excess_val_loss"][loss_df["excess_val_loss"] > 0]
    ymin = max(float(positive.min()) * 0.65, 1e-7)
    ymax = float(positive.max()) * 1.45

    for j, walker in enumerate(walkers):
        ax = axes[j]
        sub = loss_df[loss_df["walker_code"] == walker]
        plot_loss_panel(ax, sub)
        ax.set_title(WALKER_TITLES.get(walker, walker))
        ax.set_yscale("log")
        ax.set_ylim(ymin, ymax)
        style_axis(ax, show_xlabel=True, ylabel="excess validation loss" if j == 0 else None)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.12),
        handlelength=2.4,
        columnspacing=1.2,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96], w_pad=1.0)
    save_all(fig, out_stem, dpi=260)
    plt.close(fig)


def plot_r2_figure(layer_df: pd.DataFrame, out_stem: Path):
    walkers = walkers_present(layer_df)
    rows = [
        ("decode_r2_3d_activation_to_feature_cv", r"decode $R^2$: $A\to z_t$"),
        ("encode_r2_3d_feature_to_activation_cv", r"encode $R^2$: $z_t\to A$"),
        ("decode_r2_3d_activation_to_q_cv", r"decode $R^2$: $A\to \mathbf{q}_t$"),
        ("encode_r2_3d_q_to_activation_cv", r"encode $R^2$: $\mathbf{q}_t\to A$"),
    ]
    missing = [col for col, _ in rows if col not in layer_df.columns]
    if missing:
        raise ValueError(
            "representation CSV is missing encode/decode columns; rerun "
            f"scripts/caches/analyze_rnn_zoo.py first. Missing: {missing}"
        )

    fig, axes = plt.subplots(
        len(rows),
        len(walkers),
        figsize=(7.15, 6.55),
        sharex=True,
        sharey=True,
    )
    if len(walkers) == 1:
        axes = axes.reshape(len(rows), 1)

    for i, (metric, ylabel) in enumerate(rows):
        for j, walker in enumerate(walkers):
            ax = axes[i, j]
            sub = layer_df[layer_df["walker_code"] == walker]
            plot_r2_panel(ax, sub, metric)
            ax.set_ylim(-0.04, 1.04)
            ax.set_yticks([0.0, 0.5, 1.0])
            ax.axhline(1.0, color="0.35", ls="--", lw=0.65, zorder=0)
            ax.axhline(0.0, color="0.45", ls=":", lw=0.65, zorder=0)
            if i == 0:
                ax.set_title(WALKER_TITLES.get(walker, walker))
            style_axis(
                ax,
                show_xlabel=i == len(rows) - 1,
                ylabel=ylabel if j == 0 else None,
            )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 1.03),
        handlelength=2.2,
        columnspacing=0.9,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95], h_pad=0.7, w_pad=0.9)
    save_all(fig, out_stem, dpi=260)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--representation",
        type=Path,
        default=ROOT / "results/rnn_universality/rnn_zoo_representation.csv",
        help="Hook-level representation CSV from analyze_rnn_zoo.py.",
    )
    parser.add_argument(
        "--losses",
        type=Path,
        default=ROOT / "results/rnn_universality/rnn_zoo_losses.csv",
        help="Run-level loss CSV from analyze_rnn_zoo.py.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results/rnn_universality",
        help="Directory for analysis copies of the figures.",
    )
    parser.add_argument(
        "--paper-fig-dir",
        type=Path,
        default=None,
        help="Optional manuscript figure directory; writes the same figures there.",
    )
    args = parser.parse_args()

    layer_df = load_layer_data(args.representation, args.losses)
    loss_df = load_loss_data(args.losses)

    output_dirs = [args.out_dir]
    if args.paper_fig_dir is not None:
        output_dirs.append(args.paper_fig_dir)

    for out_dir in output_dirs:
        plot_loss_figure(loss_df, out_dir / "fig_rnn_capacity_loss")
        plot_r2_figure(layer_df, out_dir / "fig_rnn_capacity_r2")


if __name__ == "__main__":
    main()
