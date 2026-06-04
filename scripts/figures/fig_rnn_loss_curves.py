"""Plot validation-loss training curves for the RNN sweep.

The figure complements ``scripts/figures/fig_rnn_capacity.py``: capacity_scan
summarizes the final losses, while this script shows the full validation
trajectories from each RNN run's ``loss.csv``.

Usage:
    uv run python scripts/figures/fig_rnn_loss_curves.py \
        --out "outputs/figs/rnn_loss_curves_grid" \
        --table-out "outputs/tab_rnn_losses.tex"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[2]

RUNS_ROOT_DEFAULTS = [
    ROOT / "data/selected_runs/rnn_runs_16_32",
    ROOT / "data/selected_runs/rnn_runs_64",
    ROOT / "data/selected_runs/rnn_runs_128_256",
]
OUT_DEFAULT = ROOT / "outputs/figs/rnn_loss_curves_grid"
TABLE_OUT_DEFAULT = ROOT / "outputs/tab_rnn_losses.tex"

WALKER_ORDER = ["L", "D", "O"]
WALKER_TITLE = {"L": "Walker L", "D": "Walker D", "O": "Walker O"}
ARCH_ORDER = [("LSTM", 1), ("LSTM", 2), ("GRU", 1), ("GRU", 2)]
ARCH_TITLE = {
    ("LSTM", 1): "LSTM, 1 layer",
    ("LSTM", 2): "LSTM, 2 layers",
    ("GRU", 1): "GRU, 1 layer",
    ("GRU", 2): "GRU, 2 layers",
}
HIDDEN_ORDER = [16, 32, 64, 128, 256]
HIDDEN_COLOR = {
    16: "#0072B2",
    32: "#009E73",
    64: "#CC79A7",
    128: "#E69F00",
    256: "#D55E00",
}


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def walker_code_from_config(cfg: dict) -> str:
    process_cfg = cfg.get("process_config", {})
    holes = process_cfg.get("holes", []) or []
    intentions = process_cfg.get("intentions") or [(0, 0)]
    if holes:
        return "O"
    if len(intentions) > 1 or any(tuple(intent) != (0, 0) for intent in intentions):
        return "D"
    return "L"


def collect_runs(runs_roots: list[Path]) -> pd.DataFrame:
    rows = []
    for runs_root in runs_roots:
        if not runs_root.exists():
            print(f"[warn] missing {runs_root}")
            continue
        for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
            cfg_path = run_dir / "run_config.yaml"
            loss_path = run_dir / "loss.csv"
            if not cfg_path.exists() or not loss_path.exists():
                continue
            cfg = yaml.safe_load(cfg_path.read_text())
            model_cfg = cfg["model_config"]
            loss_df = pd.read_csv(loss_path)
            valid = loss_df.dropna(subset=["val_loss_mean"])
            if valid.empty:
                continue
            rows.append(
                {
                    "run_dir": str(run_dir.relative_to(ROOT)),
                    "run_name": run_dir.name,
                    "walker_code": walker_code_from_config(cfg),
                    "rnn_type": str(model_cfg["rnn_type"]).upper(),
                    "num_layers": int(model_cfg["num_layers"]),
                    "hidden_size": int(model_cfg["hidden_size"]),
                    "n_val_points": int(len(valid)),
                    "initial_val_loss": float(valid["val_loss_mean"].iloc[0]),
                    "final_val_loss": float(valid["val_loss_mean"].iloc[-1]),
                    "min_val_loss": float(valid["val_loss_mean"].min()),
                    "max_val_loss": float(valid["val_loss_mean"].max()),
                    "final_tokens_seen": int(valid["num_tokens_seen"].iloc[-1]),
                }
            )
    if not rows:
        raise SystemExit("No RNN runs found")
    return (
        pd.DataFrame(rows)
        .sort_values(["walker_code", "rnn_type", "num_layers", "hidden_size"])
        .reset_index(drop=True)
    )


def normalize_out_stem(path: Path) -> Path:
    if path.suffix.lower() in {".pdf", ".png", ".csv"}:
        return path.with_suffix("")
    return path


def emit_latex_table(summary: pd.DataFrame, out_path: Path):
    pivot = (
        summary.pivot_table(
            index=["rnn_type", "num_layers", "hidden_size"],
            columns="walker_code",
            values="final_val_loss",
            aggfunc="first",
        )
        .reindex(columns=WALKER_ORDER)
    )

    lines = []
    lines.append(r"  \begin{tabular}{lcc|ccc}")
    lines.append(r"    \toprule")
    lines.append(
        r"    cell & $L_{\rm rnn}$ & $H_{\rm hid}$ & "
        r"walker L & walker D & walker O \\"
    )
    lines.append(r"    \midrule")
    for rnn_type, num_layers in ARCH_ORDER:
        for hidden_size in HIDDEN_ORDER:
            try:
                row = pivot.loc[(rnn_type, num_layers, hidden_size)]
            except KeyError:
                continue
            cells = []
            for walker in WALKER_ORDER:
                val = row.get(walker)
                cells.append("---" if pd.isna(val) else f"{val:.6f}")
            lines.append(
                f"    {rnn_type} & {num_layers} & {hidden_size} & "
                + " & ".join(cells)
                + r" \\"
            )
    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_path}")


def plot_curves(summary: pd.DataFrame, out_stem: Path):
    n_rows = len(WALKER_ORDER)
    n_cols = len(ARCH_ORDER)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(2.45 * n_cols + 0.6, 1.65 * n_rows + 0.95),
        sharex=True,
        sharey=True,
    )
    if n_rows == 1:
        axes = np.array([axes])
    if n_cols == 1:
        axes = axes.reshape(-1, 1)

    y_max = max(1.02, float(summary["max_val_loss"].max()) + 0.008)
    y_min = min(0.998, float(summary["min_val_loss"].min()) - 0.002)

    for row_idx, walker in enumerate(WALKER_ORDER):
        for col_idx, arch in enumerate(ARCH_ORDER):
            ax = axes[row_idx, col_idx]
            rnn_type, num_layers = arch
            sub = summary[
                (summary["walker_code"] == walker)
                & (summary["rnn_type"] == rnn_type)
                & (summary["num_layers"] == num_layers)
            ]

            for hidden_size in HIDDEN_ORDER:
                matches = sub[sub["hidden_size"] == hidden_size]
                if matches.empty:
                    continue
                run_dir = ROOT / matches["run_dir"].iloc[0]
                loss_df = pd.read_csv(run_dir / "loss.csv")
                valid = loss_df.dropna(subset=["val_loss_mean"])
                xs = valid["num_tokens_seen"].clip(lower=1)
                ys = valid["val_loss_mean"]
                ax.plot(
                    xs,
                    ys,
                    "-",
                    color=HIDDEN_COLOR[hidden_size],
                    linewidth=1.45,
                    alpha=0.92,
                )

            ax.axhline(1.0, ls="--", lw=0.7, color="0.45", alpha=0.75)
            ax.set_xscale("log")
            ax.set_ylim(y_min, y_max)
            ax.tick_params(direction="out", length=3, width=0.7)
            if row_idx == 0:
                ax.set_title(ARCH_TITLE[arch], pad=4)
            if row_idx == n_rows - 1:
                ax.set_xlabel("Tokens seen")
            if col_idx == 0:
                ax.set_ylabel("Val loss / $H(s_t \\mid s_{<t})$")
                ax.annotate(
                    WALKER_TITLE[walker],
                    xy=(0, 0.5),
                    xycoords="axes fraction",
                    xytext=(-52, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    rotation=90,
                )

    handles = [
        Line2D([0], [0], color=HIDDEN_COLOR[h], lw=1.9, label=f"$H={h}$")
        for h in HIDDEN_ORDER
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
        handlelength=2.4,
        columnspacing=1.4,
    )
    fig.tight_layout(rect=(0.065, 0.07, 1.0, 1.0), w_pad=1.0, h_pad=1.0)

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    pdf = out_stem.with_suffix(".pdf")
    png = out_stem.with_suffix(".png")
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {pdf}")
    print(f"Wrote {png}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--table-out", type=Path, default=TABLE_OUT_DEFAULT)
    args = parser.parse_args()

    runs_roots = RUNS_ROOT_DEFAULTS
    out_stem = normalize_out_stem(args.out)
    summary_csv = out_stem.with_suffix(".csv")

    summary = collect_runs(runs_roots)
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_csv, index=False)
    print(f"Wrote {summary_csv}")
    emit_latex_table(summary, args.table_out)
    plot_curves(summary, out_stem)


if __name__ == "__main__":
    main()
