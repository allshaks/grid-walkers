"""Schematic figure of the three walker variants and the prediction task.

3 rows (walker L / D / O), each row reads left-to-right:
  lattice with a length-7 path  ->  token strip (the 7 emitted moves)
  ->  sequence-model schematic  ->  predicted next-step distribution.

Each row corresponds to one independently trained network.

Usage:
    python scripts/figures/fig_walker_schematics.py \\
        --out "outputs/figs/walker_schematics.pdf"
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


# Token vocabulary: L, R, D, U  -> displacements
TOKEN_DISP = {
    "L": (-1, 0),
    "R": (1, 0),
    "D": (0, -1),
    "U": (0, 1),
}
TOKEN_COLORS = {
    "L": "#4a8fbd",
    "R": "#d97a4a",
    "D": "#7a9d6d",
    "U": "#a36fb1",
}

ARROW_COLOR = "#555555"
BLOCK_FACE = "#fbfcfe"
BLOCK_EDGE = "#52677e"
MODEL_BLOCK_X0 = 0.035
MODEL_BLOCK_W = 0.290
MODEL_BLOCK_GAP = 0.035
MODEL_BLOCK_H = 0.58
MODEL_BLOCK_X1 = MODEL_BLOCK_X0 + 3 * MODEL_BLOCK_W + 2 * MODEL_BLOCK_GAP


def path_from_tokens(start, tokens):
    pts = [tuple(start)]
    cur = np.array(start)
    for tk in tokens:
        cur = cur + np.array(TOKEN_DISP[tk])
        pts.append(tuple(cur))
    return np.array(pts)


# Hand-picked length-7 paths (visually clean).
WALKER_L_TOKENS = list("RURULUL")  # ends at (0,3), needs to return to (0,0) in 13 more steps
WALKER_D_TOKENS = list("URRUURR")  # ends at (4,3), strongly committed to (4,0)
WALKER_O_TOKENS = list("URRURDL")  # ends at (2,1), endpoint (0,0)

# Exact Pr(c_8 | s_{1:7}) under the same length-20 Green's-function process
# used for training. These were computed once for the fixed prefixes above and
# pasted here so the plotting script stays deterministic and lightweight.
WALKER_L_PROBS = {"L": 0.23668639, "R": 0.23668639, "D": 0.37869822, "U": 0.14792899}
WALKER_D_PROBS = {"L": 0.23893174, "R": 0.23549768, "D": 0.37816991, "U": 0.14740068}
WALKER_O_PROBS = {"L": 0.32261348, "R": 0.16657648, "D": 0.15943205, "U": 0.35137799}


def draw_lattice_panel(ax, tokens, endpoints, obstacles, lim=5):
    ax.set_aspect("equal")
    ax.set_xlim(-lim - 0.5, lim + 0.5)
    ax.set_ylim(-lim - 0.5, lim + 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Lattice grid lines
    for x in range(-lim, lim + 1):
        ax.axvline(x, color="0.92", lw=0.6, zorder=0)
    for y in range(-lim, lim + 1):
        ax.axhline(y, color="0.92", lw=0.6, zorder=0)

    # Lattice vertices (subtle dots)
    xs, ys = np.meshgrid(np.arange(-lim, lim + 1), np.arange(-lim, lim + 1))
    ax.scatter(xs, ys, s=4, color="0.82", zorder=1)

    # Path
    pts = path_from_tokens((0, 0), tokens)
    for i, tk in enumerate(tokens):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        ax.plot(
            [x0, x1],
            [y0, y1],
            color=TOKEN_COLORS[tk],
            lw=2.4,
            solid_capstyle="round",
            zorder=4,
        )

    # Final position dot
    fx, fy = pts[-1]
    ax.plot(
        fx,
        fy,
        marker="o",
        markersize=5,
        color="0.2",
        zorder=5,
    )

    # Obstacles
    for ox, oy in obstacles:
        ax.add_patch(
            Rectangle(
                (ox - 0.42, oy - 0.42),
                0.84,
                0.84,
                facecolor="0.3",
                edgecolor="none",
                zorder=3,
            )
        )

    # Start marker: draw it even when it coincides with an endpoint, so a
    # smaller endpoint star sits inside a larger open origin circle.
    ax.plot(
        0,
        0,
        marker="o",
        markersize=9.5,
        markerfacecolor="white",
        markeredgecolor="black",
        markeredgewidth=1.0,
        zorder=8,
    )

    # Endpoints (red star) — drawn on top of everything
    for ex, ey in endpoints:
        ax.plot(
            ex,
            ey,
            marker="*",
            markersize=8.8,
            color="#c0272d",
            markeredgecolor="black",
            markeredgewidth=0.35,
            zorder=10,
        )


def draw_token_strip(ax, tokens):
    """Vertical strip of token boxes, top is first token, bottom is last."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    n = len(tokens)
    box_h = 0.10
    gap = 0.012
    total = n * box_h + (n - 1) * gap
    y_top = 0.5 + total / 2

    for i, tk in enumerate(tokens):
        y = y_top - i * (box_h + gap) - box_h
        rect = FancyBboxPatch(
            (0.30, y),
            0.40,
            box_h,
            boxstyle="round,pad=0.005,rounding_size=0.02",
            facecolor=TOKEN_COLORS[tk],
            edgecolor="black",
            linewidth=0.6,
            alpha=0.85,
        )
        ax.add_patch(rect)
        ax.text(
            0.50,
            y + box_h / 2,
            tk,
            ha="center",
            va="center",
            fontsize=10,
            color="white",
            fontweight="bold",
        )


def draw_seqmodel(ax):
    """Draw a single abstract sequence-model block."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    block_x = 0.18
    block_y = 0.20
    block_w = 0.64
    block_h = 0.60

    ax.add_patch(
        FancyBboxPatch(
            (block_x + 0.010, block_y - 0.012),
            block_w,
            block_h,
            boxstyle="round,pad=0.010,rounding_size=0.028",
            facecolor="#dbe4ee",
            edgecolor="none",
            alpha=0.60,
            zorder=1,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (block_x, block_y),
            block_w,
            block_h,
            boxstyle="round,pad=0.010,rounding_size=0.028",
            facecolor=BLOCK_FACE,
            edgecolor=BLOCK_EDGE,
            linewidth=1.15,
            zorder=2,
        )
    )

    # Faint residual/sequence rail through the abstract network block.
    ax.plot(
        [block_x + 0.045, block_x + block_w - 0.045],
        [0.5, 0.5],
        color="#9aa6b6",
        lw=0.75,
        linestyle=(0, (1, 2)),
        zorder=3,
    )

    layer_xs = block_x + block_w * np.array([0.18, 0.40, 0.62, 0.82])
    layer_ys = [
        np.array([0.33, 0.43, 0.54, 0.65]),
        np.array([0.29, 0.40, 0.50, 0.60, 0.71]),
        np.array([0.34, 0.45, 0.56, 0.67]),
        np.array([0.40, 0.50, 0.60]),
    ]

    for src_x, dst_x, src_ys, dst_ys in zip(layer_xs[:-1], layer_xs[1:], layer_ys[:-1], layer_ys[1:]):
        for sy in src_ys:
            for dy in dst_ys:
                alpha = 0.20 + 0.18 * np.exp(-abs(sy - dy) / 0.12)
                ax.plot([src_x, dst_x], [sy, dy], color="#8fa0b3", lw=0.45, alpha=alpha, zorder=4)

    node_colors = ["#4a8fbd", "#6b87a1", "#7a9d6d", "#b46f5b"]
    for x, ys, color in zip(layer_xs, layer_ys, node_colors):
        ax.scatter(
            [x] * len(ys),
            ys,
            s=18,
            facecolor=color,
            edgecolor="white",
            linewidth=0.55,
            zorder=5,
        )

    # A few light skip arcs keep the block from looking like a plain MLP while
    # staying abstract enough for a schematic.
    for y, rad in [(0.37, -0.20), (0.63, 0.20)]:
        ax.add_patch(
            FancyArrowPatch(
                (layer_xs[0], y),
                (layer_xs[-1], y),
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-",
                linewidth=0.55,
                color="#9aa6b6",
                alpha=0.75,
                zorder=3,
            )
        )


def draw_arrow_panel(ax):
    """Draw one fixed-length connector arrow."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    arrow = FancyArrowPatch(
        (0.13, 0.50),
        (0.87, 0.50),
        transform=ax.transAxes,
        arrowstyle="-|>",
        mutation_scale=10,
        linewidth=1.1,
        color=ARROW_COLOR,
        shrinkA=0,
        shrinkB=0,
        clip_on=False,
        zorder=5,
    )
    ax.add_patch(arrow)


def draw_probability_bars(ax, probs):
    """Draw next-step probability bars in a dedicated panel."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Output bars: one per token, height = probability
    bar_labels = ["L", "R", "D", "U"]
    bar_w = 0.13
    bar_gap = 0.055
    n_bars = len(bar_labels)
    bars_total_w = n_bars * bar_w + (n_bars - 1) * bar_gap
    bars_x0 = 0.5 - bars_total_w / 2
    base_y = 0.23
    max_h = 0.36

    ax.plot(
        [bars_x0 - 0.035, bars_x0 + bars_total_w + 0.035],
        [base_y, base_y],
        color="0.35",
        lw=0.5,
        zorder=1,
    )

    for i, lab in enumerate(bar_labels):
        x = bars_x0 + i * (bar_w + bar_gap)
        h = probs[lab] * max_h / max(probs.values())
        ax.add_patch(
            Rectangle(
                (x, base_y),
                bar_w,
                h,
                facecolor=TOKEN_COLORS[lab],
                edgecolor="black",
                linewidth=0.5,
                alpha=0.9,
                zorder=2,
            )
        )
        ax.text(
            x + bar_w / 2,
            base_y - 0.02,
            lab,
            ha="center",
            va="top",
            fontsize=8,
            color="0.25",
        )
        ax.text(
            x + bar_w / 2,
            base_y + h + 0.020,
            f"{100 * probs[lab]:.0f}%",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color="0.25",
        )

    # Pr(c_8 | s_{1:7}) label above bars
    ax.text(
        bars_x0 + bars_total_w / 2,
        0.82,
        r"$\Pr(c_8 \mid s_{1:7})$",
        ha="center",
        va="bottom",
        fontsize=9,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/figs/walker_schematics.pdf"),
    )
    args = parser.parse_args()

    walkers = [
        {
            "tokens": WALKER_L_TOKENS,
            "endpoints": [(0, 0)],
            "obstacles": [],
            "probs": WALKER_L_PROBS,
        },
        {
            "tokens": WALKER_D_TOKENS,
            "endpoints": [(-4, 0), (4, 0)],
            "obstacles": [],
            "probs": WALKER_D_PROBS,
        },
        {
            "tokens": WALKER_O_TOKENS,
            "endpoints": [(0, 0)],
            "obstacles": [(-3, 0), (-1, 0), (1, 0), (3, 0)],
            "probs": WALKER_O_PROBS,
        },
    ]

    plt.rcParams["font.family"] = "serif"

    fig, axes = plt.subplots(
        3,
        7,
        figsize=(8.9, 7.2),
        gridspec_kw={
            "width_ratios": [3.0, 0.42, 0.70, 0.42, 2.70, 0.42, 1.75],
            "wspace": 0.06,
            "hspace": 0.22,
        },
    )

    for row, w in enumerate(walkers):
        draw_lattice_panel(
            axes[row, 0],
            tokens=w["tokens"],
            endpoints=w["endpoints"],
            obstacles=w["obstacles"],
            lim=5,
        )
        draw_arrow_panel(axes[row, 1])
        draw_token_strip(axes[row, 2], tokens=w["tokens"])
        draw_arrow_panel(axes[row, 3])
        draw_seqmodel(axes[row, 4])
        draw_arrow_panel(axes[row, 5])
        draw_probability_bars(axes[row, 6], probs=w["probs"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
