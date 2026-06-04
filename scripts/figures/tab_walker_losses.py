"""Extract final val losses for the runs in ``data/selected_runs/adamw_nowd_dh{32,64,128}``,
emit a LaTeX table and a loss-curve grid for the manuscript appendix.

The val loss saved in ``loss.csv`` (column ``val_loss_mean``) is already
normalized by the per-position myopic conditional entropy (see
``scripts/train.py``: ``val_loss_per_ctx_pos / loss_lower_bound``), so the
reported values are dimensionless ratios where 1.000 = matches the optimal
predictor exactly.

Usage:
    .venv/bin/python scripts/figures/tab_walker_losses.py
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


D_HEADS = [32, 64, 128]
RUNS_ROOT_DEFAULT = Path("data/selected_runs")
OUT_DIR_DEFAULT = Path("outputs")
TABLE_NAME = "tab_walker_losses.tex"
FIG_NAME = "loss_curves_grid"


WALKER_LABEL = {
    "V1": "L",   # walker L
    "V2": "D",   # walker D (two intentions)
    "V3": "O",   # walker O (with holes)
}
WALKER_ORDER = ["V1", "V2", "V3"]
WALKER_COLOR = {"V1": "#1f77b4", "V2": "#d62728", "V3": "#2ca02c"}


def variant_of(cfg: dict) -> str:
    pcfg = cfg.get("process_config", {})
    holes = pcfg.get("holes", []) or []
    intentions = pcfg.get("intentions") or [(0, 0)]
    if holes:
        return "V3"
    if len(intentions) > 1 or any(tuple(i) != (0, 0) for i in intentions):
        return "V2"
    return "V1"


def collect_runs(runs_root: Path) -> pd.DataFrame:
    rows = []
    for dh in D_HEADS:
        parent = runs_root / f"adamw_nowd_dh{dh}"
        if not parent.exists():
            print(f"[warn] missing {parent}")
            continue
        for run in sorted(parent.iterdir()):
            cfg_path = run / "run_config.yaml"
            loss_path = run / "loss.csv"
            if not cfg_path.exists() or not loss_path.exists():
                continue
            with cfg_path.open() as f:
                cfg = yaml.safe_load(f)
            mc = cfg["model_config"]
            variant = variant_of(cfg)
            df = pd.read_csv(loss_path)
            valid = df.dropna(subset=["val_loss_mean"])
            if valid.empty:
                continue
            final_val = float(valid["val_loss_mean"].iloc[-1])
            min_val = float(valid["val_loss_mean"].min())
            rows.append({
                "run_dir": str(run),
                "variant": variant,
                "walker": WALKER_LABEL[variant],
                "n_layers": int(mc["n_layers"]),
                "n_heads": int(mc["n_heads"]),
                "d_head": int(mc["d_head"]),
                "d_model": int(mc["d_model"]),
                "final_val_loss": final_val,
                "min_val_loss": min_val,
            })
    return pd.DataFrame(rows)


def emit_latex_table(df: pd.DataFrame, out_path: Path):
    """One row per (L, H, d_head) architecture; columns = walkers L, D, O.

    Cells are the final val_loss_mean ratio (1.000 = optimal).
    """
    arch_cols = ["n_layers", "n_heads", "d_head"]
    archs = (
        df[arch_cols]
        .drop_duplicates()
        .sort_values(arch_cols)
        .reset_index(drop=True)
    )

    pivot = (
        df.pivot_table(
            index=arch_cols,
            columns="walker",
            values="final_val_loss",
            aggfunc="first",
        )
        .reindex(columns=[WALKER_LABEL[v] for v in WALKER_ORDER])
    )

    lines = []
    lines.append(r"  \begin{tabular}{ccc|ccc}")
    lines.append(r"    \toprule")
    lines.append(
        r"    $L$ & $H$ & $d_{\rm head}$ & "
        r"walker L & walker D & walker O \\"
    )
    lines.append(r"    \midrule")
    for (L, H, dh) in archs.itertuples(index=False):
        try:
            row = pivot.loc[(L, H, dh)]
        except KeyError:
            continue
        cells = []
        for v in WALKER_ORDER:
            val = row.get(WALKER_LABEL[v])
            cells.append("---" if pd.isna(val) else f"{val:.6f}")
        lines.append(
            f"    {L} & {H} & {dh} & " + " & ".join(cells) + r" \\"
        )
    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    print(f"  wrote {out_path}")


def plot_loss_curves(df_runs: pd.DataFrame, out_dir: Path, fig_name: str):
    """Grid: rows = d_head, cols = (L, H). Three walker curves per axes.

    val_loss_mean vs num_tokens_seen (log-x), per epoch.
    """
    arch_cols = [(L, H) for L in (1, 2) for H in (1, 2)]
    arch_titles = [f"$L={L},\\,H={H}$" for (L, H) in arch_cols]

    n_rows = len(D_HEADS)
    n_cols = len(arch_cols)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(2.6 * n_cols + 0.6, 1.8 * n_rows + 0.8),
        sharex=True, sharey=True,
    )
    if n_rows == 1:
        axes = np.array([axes])
    if n_cols == 1:
        axes = axes.reshape(-1, 1)

    legend_handles = {}

    for r, dh in enumerate(D_HEADS):
        for c, (L, H) in enumerate(arch_cols):
            ax = axes[r, c]
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(direction="out", length=3, width=0.7, labelsize=7)

            sub_runs = df_runs[
                (df_runs["d_head"] == dh)
                & (df_runs["n_layers"] == L)
                & (df_runs["n_heads"] == H)
            ]

            for variant in WALKER_ORDER:
                run_row = sub_runs[sub_runs["variant"] == variant]
                if run_row.empty:
                    continue
                run_dir = Path(run_row["run_dir"].iloc[0])
                loss_df = pd.read_csv(run_dir / "loss.csv")
                v = loss_df.dropna(subset=["val_loss_mean"])
                if v.empty:
                    continue
                xs = v["num_tokens_seen"].clip(lower=1)
                ys = v["val_loss_mean"]
                line, = ax.plot(
                    xs, ys, "-",
                    color=WALKER_COLOR[variant],
                    linewidth=3, alpha=0.9,
                    label=f"walker {WALKER_LABEL[variant]}",
                )
                if variant not in legend_handles:
                    legend_handles[variant] = line

            ax.axhline(1.0, ls="--", lw=0.6, color="0.4", alpha=0.7)
            ax.set_xscale("log")
            if r == 0:
                ax.set_title(arch_titles[c], fontsize=9, pad=4)
            if r == n_rows - 1:
                ax.set_xlabel("Tokens seen", fontsize=8)
            if c == 0:
                ax.set_ylabel("Val loss / $H(s_t \\mid s_{<t})$", fontsize=8)

    # Row labels (d_head)
    for r, dh in enumerate(D_HEADS):
        axes[r, 0].annotate(
            f"$d_{{\\rm head}}={dh}$",
            xy=(0, 0.5), xycoords="axes fraction",
            xytext=(-44, 0), textcoords="offset points",
            ha="right", va="center", fontsize=9, fontweight="bold",
            rotation=90,
        )

    handles = [legend_handles[v] for v in WALKER_ORDER if v in legend_handles]
    labels = [f"walker {WALKER_LABEL[v]}" for v in WALKER_ORDER if v in legend_handles]
    fig.legend(
        handles, labels,
        loc="lower center", ncol=len(labels),
        bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=9,
    )
    fig.tight_layout(rect=(0.05, 0.04, 1.0, 1.0))

    pdf = out_dir / "figs" / f"{fig_name}.pdf"
    png = out_dir / "figs" / f"{fig_name}.png"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {pdf}")
    print(f"  wrote {png}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs_root", default=str(RUNS_ROOT_DEFAULT))
    p.add_argument("--out_dir", default=str(OUT_DIR_DEFAULT))
    args = p.parse_args()

    runs_root = Path(args.runs_root)
    out_dir = Path(args.out_dir)

    df = collect_runs(runs_root)
    if df.empty:
        raise SystemExit("No runs found")

    df = df.sort_values(["d_head", "n_layers", "n_heads", "variant"]).reset_index(drop=True)

    csv_out = out_dir / "figs" / "run_summary.csv"
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_out, index=False)
    print(f"  wrote {csv_out}")

    emit_latex_table(df, out_dir / TABLE_NAME)
    plot_loss_curves(df, out_dir, FIG_NAME)


if __name__ == "__main__":
    main()
