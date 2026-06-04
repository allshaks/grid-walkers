"""Generate the architecture-resolved feature R2 table."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


D_HEADS = [32, 64, 128]
GROUP_ORDER = [("V1", "L"), ("V2", "D"), ("V3-1L", "O"), ("V3-2L", "O")]


def _value(df: pd.DataFrame, group: str, n_layers: int, n_heads: int, d_head: int) -> float:
    row = df[
        (df["group"] == group)
        & (df["n_layers"] == n_layers)
        & (df["n_heads"] == n_heads)
        & (df["d_head"] == d_head)
    ]
    if len(row) != 1:
        raise ValueError(
            f"Expected one row for group={group}, L={n_layers}, H={n_heads}, d_head={d_head}; got {len(row)}"
        )
    return float(row.iloc[0]["r2_subspace_state_cv10"])


def build_table(pre: pd.DataFrame, post: pd.DataFrame) -> str:
    lines = [
        r"  \begin{tabular}{lcc|cc|cc|cc}",
        r"    \toprule",
        r"    & & & \multicolumn{2}{c|}{$d_{\rm head}=32$} & \multicolumn{2}{c|}{$d_{\rm head}=64$} & \multicolumn{2}{c}{$d_{\rm head}=128$} \\",
        r"    walker & $L$ & $H$ & attn & MLP & attn & MLP & attn & MLP \\",
        r"    \midrule",
    ]
    for group, walker in GROUP_ORDER:
        pairs = sorted(
            {
                (int(row.n_layers), int(row.n_heads))
                for row in pre.loc[pre["group"] == group].itertuples(index=False)
            }
        )
        for n_layers, n_heads in pairs:
            cells = []
            for d_head in D_HEADS:
                cells.append(f"{_value(pre, group, n_layers, n_heads, d_head):.3f}")
                cells.append(f"{_value(post, group, n_layers, n_heads, d_head):.3f}")
            lines.append(
                f"    {walker} & {n_layers} & {n_heads} & "
                + " & ".join(cells)
                + r" \\"
            )
    lines.extend(
        [
            r"    \bottomrule",
            r"  \end{tabular}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/tab_feature_r2_arch.tex"))
    args = parser.parse_args()

    pre = pd.read_csv(Path("results/universality_full_arch/per_run_pre_mlp.csv"))
    post = pd.read_csv(Path("results/universality_full_arch/per_run_post_mlp.csv"))
    text = build_table(pre, post)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
