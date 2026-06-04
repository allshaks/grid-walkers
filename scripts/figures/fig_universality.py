"""Paper-ready figures for the Walker L/D/O universality analysis.

Reads CSVs produced by scripts/caches/universality_cka.py and renders three figures:

  fig_cka_full.pdf      State-mean linear CKA matrices, post-attention and
                        post-MLP side-by-side, with variant-block separators.
                        Appendix figure.

  fig_cka_groups.pdf    4×4 group-averaged state-mean CKA matrices, post-attention
                        and post-MLP side-by-side.

  fig_universality_main.pdf
                        Main-text composite: d_head=64 feature-subspace R²
                        bars plus group CKA matrices.

  fig_features.pdf      State-class held-out subspace R² dot-table by walker
                        variant and d_head, for both hooks.

Usage:
    python scripts/figures/fig_universality.py --in results/universality \\
        --out results/universality
"""

import argparse
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap


# Group color palette (color-blind-friendly, prints OK in grayscale)
GROUP_COLORS = {
    "V1":    "#1f9e9e",  # teal
    "V2":    "#e0a039",  # warm gold
    "V3-1L": "#d05a4a",  # soft red
    "V3-2L": "#6c3a8e",  # deep purple
}
GROUP_ORDER = ["V1", "V2", "V3-1L", "V3-2L"]
GROUP_DISPLAY = {
    "V1": "Walker L",
    "V2": "Walker D",
    "V3-1L": "Walker O-1L",
    "V3-2L": "Walker O-2L",
}
WALKER_BASE = {
    "V1": "Walker L",
    "V2": "Walker D",
    "V3-1L": "Walker O",
    "V3-2L": "Walker O",
}
HOOK_PRETTY = {"pre_mlp": "post-attention", "post_mlp": "post-MLP"}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
})


def _extract_d_head(label: str) -> int:
    m = re.search(r"DH\s*([0-9]+)", str(label))
    return int(m.group(1)) if m else -1


def _parse_int_set(text: str | None) -> set[int]:
    if not text:
        return set()
    return {int(part.strip()) for part in text.split(",") if part.strip()}


def _with_plot_metadata(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "d_head" not in out.columns:
        out["d_head"] = out["label"].map(_extract_d_head)
    if "n_heads" not in out.columns:
        out["n_heads"] = 1
    if "n_layers" not in out.columns:
        out["n_layers"] = out["group"].map(lambda g: 2 if g == "V3-2L" else 1)
    out["group_rank"] = out["group"].map({g: i for i, g in enumerate(GROUP_ORDER)})
    return out


def _ordered_summary(
    summary: pd.DataFrame,
    labels_available=None,
    exclude_d_heads: set[int] | None = None,
) -> pd.DataFrame:
    summary = _with_plot_metadata(summary)
    if exclude_d_heads:
        summary = summary[~summary["d_head"].isin(exclude_d_heads)]
    if labels_available is not None:
        summary = summary[summary["label"].isin(labels_available)]
    summary = summary.sort_values(["group_rank", "d_head", "n_layers", "n_heads", "label"])
    if summary.empty:
        raise ValueError("No runs left to plot after filtering")
    return summary.reset_index(drop=True)


def display_group(group: str) -> str:
    return GROUP_DISPLAY.get(group, group)


def display_run_label(row: pd.Series) -> str:
    base = WALKER_BASE.get(row["group"], row["group"])
    d_head = int(row["d_head"]) if pd.notna(row["d_head"]) else _extract_d_head(row["label"])
    if row["group"] in {"V3-1L", "V3-2L"}:
        return f"{base} {int(row['n_layers'])}L H{int(row['n_heads'])} DH{d_head}"
    return f"{base} DH{d_head}"


def cka_cmap():
    """Sequential cmap from light grey to deep blue, designed so that the
    [0.7, 1.0] range we care about is visually distinguishable."""
    return LinearSegmentedColormap.from_list(
        "cka", ["#f6f6f6", "#cfd8e2", "#7fa3c8", "#1f4f8b", "#0a1f3a"], N=256)


def group_block_boundaries(groups):
    """Indices where the group label changes — used to draw separator lines."""
    return [i for i in range(1, len(groups)) if groups[i] != groups[i - 1]]


def plot_cka_matrix(ax, K, labels, groups=None, vmin=0.0, vmax=1.0,
                    annot=True, fontsize=6, cmap=None, title=None):
    if cmap is None:
        cmap = cka_cmap()
    n = len(labels)
    im = ax.imshow(K, vmin=vmin, vmax=vmax, cmap=cmap, aspect="equal")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    if annot:
        for i in range(n):
            for j in range(n):
                v = K[i, j]
                color = "white" if v > (vmin + 0.55 * (vmax - vmin)) else "#222222"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=fontsize, color=color)

    if groups is not None:
        for b in group_block_boundaries(groups):
            ax.axhline(b - 0.5, color="white", linewidth=1.2)
            ax.axvline(b - 0.5, color="white", linewidth=1.2)

    ax.tick_params(top=False, right=False, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    if title:
        ax.set_title(title, pad=6)
    return im


def plot_full_cka(
    in_dir: Path,
    out_path: Path,
    summary: pd.DataFrame,
    exclude_d_heads: set[int] | None = None,
):
    K_pre = pd.read_csv(in_dir / "cka_state_pre_mlp.csv", index_col=0)
    K_post = pd.read_csv(in_dir / "cka_state_post_mlp.csv", index_col=0)
    summary = _ordered_summary(summary, labels_available=K_pre.index, exclude_d_heads=exclude_d_heads)
    labels = list(summary["label"])
    summary = summary.set_index("label").loc[labels].reset_index()
    K_pre = K_pre.loc[labels, labels]
    K_post = K_post.loc[labels, labels]
    groups = list(summary["group"])
    display_labels = [display_run_label(row) for _, row in summary.iterrows()]

    n = len(labels)
    panel_size = max(6.6, 0.42 * n + 1.2)
    annot = n <= 16
    fig, axes = plt.subplots(1, 2, figsize=(2.05 * panel_size, panel_size),
                             gridspec_kw={"wspace": 0.35})
    im = plot_cka_matrix(axes[0], K_pre.values, display_labels, groups,
                         annot=annot,
                         title="post-attention residual stream  (blocks.0.hook_resid_mid)")
    plot_cka_matrix(axes[1], K_post.values, display_labels, groups,
                    annot=annot,
                    title="post-MLP residual stream  (blocks.0.hook_resid_post)")

    cb = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.025)
    cb.set_label("state-mean linear CKA", rotation=270, labelpad=14)
    cb.outline.set_visible(False)

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _group_cka_from_state_matrix(K: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    groups = list(summary["group"])
    labels = list(summary["label"])
    G = np.zeros((len(GROUP_ORDER), len(GROUP_ORDER)))
    for i, gi in enumerate(GROUP_ORDER):
        rows_i = [k for k, g in enumerate(groups) if g == gi]
        for j, gj in enumerate(GROUP_ORDER):
            cols_j = [k for k, g in enumerate(groups) if g == gj]
            vals = []
            for ri in rows_i:
                for cj in cols_j:
                    if ri == cj and gi == gj:
                        continue
                    vals.append(float(K.loc[labels[ri], labels[cj]]))
            G[i, j] = float(np.mean(vals)) if vals else float("nan")
    return pd.DataFrame(G, index=GROUP_ORDER, columns=GROUP_ORDER)


def _plot_group_cka_pair(
    axes,
    K_pre: pd.DataFrame,
    K_post: pd.DataFrame,
    title_prefix: str = "",
    annot_fontsize: int = 10,
):
    titles = [f"{title_prefix}post-attention".strip(), f"{title_prefix}post-MLP".strip()]
    mats = [K_pre, K_post]
    images = []
    for ax, K, title in zip(axes, mats, titles):
        im = plot_cka_matrix(
            ax,
            K.values,
            [display_group(g) for g in GROUP_ORDER],
            annot=True,
            fontsize=annot_fontsize,
            title=title,
        )
        images.append(im)
    return images[0]


def plot_group_cka(
    in_dir: Path,
    out_path: Path,
    summary: pd.DataFrame,
    exclude_d_heads: set[int] | None = None,
):
    """Group-averaged CKA matrices for post-attention and post-MLP state means."""
    K_state_pre = pd.read_csv(in_dir / "cka_state_pre_mlp.csv", index_col=0)
    K_state_post = pd.read_csv(in_dir / "cka_state_post_mlp.csv", index_col=0)
    common_labels = K_state_pre.index.intersection(K_state_post.index)
    summary = _ordered_summary(summary, labels_available=common_labels, exclude_d_heads=exclude_d_heads)
    K_pre = _group_cka_from_state_matrix(K_state_pre, summary).loc[GROUP_ORDER, GROUP_ORDER]
    K_post = _group_cka_from_state_matrix(K_state_post, summary).loc[GROUP_ORDER, GROUP_ORDER]

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.9), gridspec_kw={"wspace": 0.28})
    im = _plot_group_cka_pair(axes, K_pre, K_post, annot_fontsize=11)
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.035, pad=0.035)
    cb.set_label("mean linear CKA", rotation=270, labelpad=14)
    cb.outline.set_visible(False)

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


FEATURES = ["x", "y", "logt"]
FEATURE_PRETTY = {"x": r"$x/t$", "y": r"$y/t$", "logt": r"$\log t$"}


def _metric_column(df: pd.DataFrame, base: str) -> str:
    cv_cols = [c for c in df.columns if c.startswith(f"{base}_state_cv")]
    if cv_cols:
        return sorted(cv_cols)[-1]
    return base


def _leakage_column(df: pd.DataFrame, fi: str, aj: str) -> str:
    base = f"leak_{fi}_to_{aj}"
    cv_cols = [c for c in df.columns if c.startswith(f"{base}_state_cv")]
    if cv_cols:
        return sorted(cv_cols)[-1]
    return base


def _prepare_feature_df(df: pd.DataFrame, exclude_d_heads: set[int] | None = None) -> pd.DataFrame:
    df = _with_plot_metadata(df)
    if exclude_d_heads:
        df = df[~df["d_head"].isin(exclude_d_heads)]
    return df.sort_values(["group_rank", "d_head", "n_layers", "n_heads", "label"]).reset_index(drop=True)


def _feature_row_key(row: pd.Series) -> tuple[int, str]:
    group = row["group"]
    if group == "V1":
        return (0, "Walker L")
    if group == "V2":
        return (1, "Walker D")
    if group == "V3-1L":
        return (2 + int(row["n_heads"]) - 1, f"Walker O 1L H{int(row['n_heads'])}")
    if group == "V3-2L":
        return (4, f"Walker O 2L H{int(row['n_heads'])}")
    return (99, str(group))


def _feature_matrix(df: pd.DataFrame, metric_col: str) -> tuple[pd.DataFrame, dict[str, str]]:
    work = df.copy()
    keys = work.apply(_feature_row_key, axis=1)
    work["row_rank"] = [k[0] for k in keys]
    work["row_label"] = [k[1] for k in keys]
    matrix = work.pivot_table(
        index=["row_rank", "row_label"],
        columns="d_head",
        values=metric_col,
        aggfunc="mean",
    ).sort_index()
    matrix.index = [label for _rank, label in matrix.index]
    row_groups = {
        row["row_label"]: row["group"]
        for _, row in work.sort_values(["row_rank", "row_label"]).drop_duplicates("row_label").iterrows()
    }
    return matrix, row_groups


def _text_color_for_value(v: float, cmap, norm) -> str:
    r, g, b, _a = cmap(norm(v))
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#111111" if luminance > 0.58 else "white"


def _draw_r2_dot_table(ax, matrix: pd.DataFrame, row_groups: dict[str, str], title: str):
    values = matrix.to_numpy(dtype=float)
    cmap = plt.get_cmap("viridis")
    norm = mpl.colors.Normalize(vmin=0.0, vmax=1.0)
    n_rows, n_cols = values.shape

    for i in range(n_rows):
        for j in range(n_cols):
            ax.add_patch(plt.Rectangle(
                (j - 0.5, i - 0.5),
                1.0,
                1.0,
                facecolor="#fbfbfb",
                edgecolor="#dddddd",
                linewidth=0.7,
                zorder=0,
            ))

    for i in range(n_rows):
        for j in range(n_cols):
            v = values[i, j]
            if not np.isfinite(v):
                ax.text(j, i, "—", ha="center", va="center", fontsize=8, color="#666666")
                continue
            size = 190 + 560 * max(v, 0.0) ** 1.35
            ax.scatter(
                [j],
                [i],
                c=[v],
                s=size,
                cmap=cmap,
                norm=norm,
                edgecolors="#202020",
                linewidths=0.35,
                zorder=2,
            )
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=7.0,
                color=_text_color_for_value(v, cmap, norm),
                zorder=3,
            )

    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels([str(int(c)) for c in matrix.columns])
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(matrix.index)
    ax.set_xlabel(r"$d_{\mathrm{head}}$")
    ax.set_title(title, pad=6)
    ax.tick_params(top=False, right=False, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for tick in ax.get_yticklabels():
        group = row_groups.get(tick.get_text())
        if group in GROUP_COLORS:
            tick.set_color(GROUP_COLORS[group])
            tick.set_fontweight("bold")

    return mpl.cm.ScalarMappable(norm=norm, cmap=cmap)


def plot_per_run_features(
    in_dir: Path,
    out_path: Path,
    leakage_d_head: int = 128,
    exclude_d_heads: set[int] | None = None,
):
    """Appendix figure: held-out state-class feature-subspace R²."""
    _ = leakage_d_head  # Deprecated compatibility argument; leakage panels are intentionally omitted.
    df_pre = _prepare_feature_df(pd.read_csv(in_dir / "per_run_pre_mlp.csv"), exclude_d_heads=exclude_d_heads)
    df_post = _prepare_feature_df(pd.read_csv(in_dir / "per_run_post_mlp.csv"), exclude_d_heads=exclude_d_heads)
    if df_pre.empty or df_post.empty:
        raise ValueError("No feature rows left to plot after filtering")
    r2_pre_col = _metric_column(df_pre, "r2_subspace")
    r2_post_col = _metric_column(df_post, "r2_subspace")
    pre_matrix, pre_row_groups = _feature_matrix(df_pre, r2_pre_col)
    post_matrix, post_row_groups = _feature_matrix(df_post, r2_post_col)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.35), gridspec_kw={"wspace": 0.34})
    sm = _draw_r2_dot_table(axes[0], pre_matrix, pre_row_groups, "post-attention")
    _draw_r2_dot_table(axes[1], post_matrix, post_row_groups, "post-MLP")
    axes[0].set_ylabel("walker variant")

    cb = fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=0.035, pad=0.035)
    cb.set_label(r"held-out state-class $R^2$", rotation=270, labelpad=14)
    cb.outline.set_visible(False)

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _feature_bar_data(in_dir: Path, d_head: int, exclude_d_heads: set[int] | None = None):
    df_pre = _prepare_feature_df(pd.read_csv(in_dir / "per_run_pre_mlp.csv"), exclude_d_heads=exclude_d_heads)
    df_post = _prepare_feature_df(pd.read_csv(in_dir / "per_run_post_mlp.csv"), exclude_d_heads=exclude_d_heads)
    r2_pre_col = _metric_column(df_pre, "r2_subspace")
    r2_post_col = _metric_column(df_post, "r2_subspace")
    pre = df_pre[df_pre["d_head"] == d_head].copy()
    post = df_post[df_post["d_head"] == d_head].copy()
    if pre.empty or post.empty:
        raise ValueError(f"No feature rows found for d_head={d_head}")

    rows = []
    for df, hook, col in [(pre, "post-attention", r2_pre_col), (post, "post-MLP", r2_post_col)]:
        for _, row in df.iterrows():
            rank, label = _feature_row_key(row)
            leak_cols = [
                _leakage_column(df, fi, aj)
                for fi in FEATURES
                for aj in FEATURES
                if fi != aj
            ]
            rows.append({
                "row_rank": rank,
                "label": label,
                "group": row["group"],
                "hook": hook,
                "r2": float(row[col]),
                "leak_max": float(np.nanmax([row[c] for c in leak_cols])),
            })
    return pd.DataFrame(rows).sort_values(["row_rank", "hook"]).reset_index(drop=True)


def _plot_feature_bars(ax, bar_df: pd.DataFrame, title: str):
    labels = list(bar_df.sort_values("row_rank")["label"].drop_duplicates())
    x = np.arange(len(labels))
    width = 0.34
    offsets = {"post-attention": -width / 2, "post-MLP": width / 2}
    hook_styles = {
        "post-attention": {"facecolor": "#ffffff", "hatch": "////", "label": "post-attention"},
        "post-MLP": {"facecolor": "#6b7280", "hatch": None, "label": "post-MLP"},
    }
    leakage_x = []
    leakage_y = []
    for hook, style in hook_styles.items():
        vals = []
        colors = []
        leak_vals = []
        for label in labels:
            sub = bar_df[(bar_df["label"] == label) & (bar_df["hook"] == hook)]
            vals.append(float(sub["r2"].iloc[0]) if not sub.empty else np.nan)
            leak_vals.append(float(sub["leak_max"].iloc[0]) if not sub.empty else np.nan)
            group = sub["group"].iloc[0] if not sub.empty else None
            colors.append(GROUP_COLORS.get(group, "#777777"))
        xpos = x + offsets[hook]
        bars = ax.bar(
            xpos,
            vals,
            width,
            color=style["facecolor"],
            edgecolor=colors,
            linewidth=1.4,
            hatch=style["hatch"],
            label=style["label"],
            zorder=3,
        )
        if hook == "post-MLP":
            for bar, color in zip(bars, colors):
                bar.set_facecolor(color)
                bar.set_alpha(0.78)
        leakage_x.extend(list(xpos))
        leakage_y.extend(leak_vals)

    ax.scatter(
        leakage_x,
        leakage_y,
        marker="D",
        s=22,
        facecolors="#111111",
        edgecolors="white",
        linewidths=0.45,
        zorder=5,
        label="max off-axis leakage",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    for tick in ax.get_xticklabels():
        label = tick.get_text()
        sub = bar_df[bar_df["label"] == label]
        if not sub.empty:
            tick.set_color(GROUP_COLORS.get(sub["group"].iloc[0], "#222222"))
            tick.set_fontweight("bold")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(r"held-out state-class $R^2$")
    ax.set_title(title, pad=6)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=1, loc="lower left", bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0)


def plot_universality_main(
    in_dir: Path,
    out_path: Path,
    summary: pd.DataFrame,
    d_head: int = 64,
    exclude_d_heads: set[int] | None = None,
):
    """Main-text composite: d_head-specific feature bars plus group CKA matrices."""
    K_state_pre = pd.read_csv(in_dir / "cka_state_pre_mlp.csv", index_col=0)
    K_state_post = pd.read_csv(in_dir / "cka_state_post_mlp.csv", index_col=0)
    common_labels = K_state_pre.index.intersection(K_state_post.index)
    cka_summary = _ordered_summary(summary, labels_available=common_labels, exclude_d_heads=exclude_d_heads)
    K_pre = _group_cka_from_state_matrix(K_state_pre, cka_summary).loc[GROUP_ORDER, GROUP_ORDER]
    K_post = _group_cka_from_state_matrix(K_state_post, cka_summary).loc[GROUP_ORDER, GROUP_ORDER]
    bar_df = _feature_bar_data(in_dir, d_head=d_head, exclude_d_heads=exclude_d_heads)

    fig = plt.figure(figsize=(8.8, 6.6), constrained_layout=False)
    gs = fig.add_gridspec(
        2,
        3,
        left=0.095,
        right=0.965,
        bottom=0.10,
        top=0.93,
        height_ratios=[0.72, 1.0],
        width_ratios=[1.0, 1.0, 0.055],
        hspace=0.55,
        wspace=0.34,
    )
    ax_bar = fig.add_subplot(gs[0, :])
    ax_pre = fig.add_subplot(gs[1, 0])
    ax_post = fig.add_subplot(gs[1, 1])
    cax = fig.add_subplot(gs[1, 2])

    _plot_feature_bars(
        ax_bar,
        bar_df,
        rf"feature subspace, $d_{{\mathrm{{head}}}}={d_head}$",
    )
    im = _plot_group_cka_pair([ax_pre, ax_post], K_pre, K_post, annot_fontsize=10)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("mean linear CKA", rotation=270, labelpad=14)
    cb.outline.set_visible(False)

    # Square heatmap panels leave horizontal padding inside their GridSpec cells.
    # Align the top bar panel to the actual bottom visual block: left heatmap
    # edge through colorbar right edge.
    bar_pos = ax_bar.get_position()
    left = ax_pre.get_position().x0
    right = cax.get_position().x1
    ax_bar.set_position([left, bar_pos.y0, right - left, bar_pos.height])

    for label, ax in zip(["A", "B", "C"], [ax_bar, ax_pre, ax_post]):
        ax.text(
            -0.12,
            1.06,
            f"({label})",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_dir", default="results/universality")
    p.add_argument("--out", dest="out_dir", default="results/universality")
    p.add_argument("--exclude-d-heads", default="",
                   help="Comma-separated d_head values to omit from all rendered figures, e.g. 8.")
    p.add_argument("--feature-exclude-d-heads", default="",
                   help="Additional comma-separated d_head values to omit only from fig_features.pdf.")
    p.add_argument("--main-d-head", type=int, default=64,
                   help="d_head value for the main-text feature bar plot.")
    args = p.parse_args()
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exclude_d_heads = _parse_int_set(args.exclude_d_heads)
    feature_exclude_d_heads = exclude_d_heads | _parse_int_set(args.feature_exclude_d_heads)

    summary = pd.read_csv(in_dir / "summary.csv")

    plot_full_cka(in_dir, out_dir / "fig_cka_full.pdf", summary, exclude_d_heads=exclude_d_heads)
    plot_group_cka(in_dir, out_dir / "fig_cka_groups.pdf", summary, exclude_d_heads=exclude_d_heads)
    plot_universality_main(
        in_dir,
        out_dir / "fig_universality_main.pdf",
        summary,
        d_head=args.main_d_head,
        exclude_d_heads=exclude_d_heads,
    )
    plot_per_run_features(
        in_dir,
        out_dir / "fig_features.pdf",
        leakage_d_head=128,
        exclude_d_heads=feature_exclude_d_heads,
    )
    print(f"[done] figures in {out_dir}")


if __name__ == "__main__":
    main()
