"""Build an index of all RNN runs across the new sweep directories.

Walks every `run_config.yaml` under the configured `--runs-root` directories
and writes a single CSV (one row per run) with the columns downstream
analyses key off: ``sweep_dir, run_name, num_layers, hidden_size, rnn_type,
walker, walker_code, n_ctx, final_ckpt_tokens, final_val_loss,
final_test_loss``.

The walker columns use ``variant_label`` from
``lattice_walk_repro.analysis.model_loading``:
``V1`` (single-endpoint Walker L), ``V2`` (multi-endpoint Walker D), ``V3``
(holes Walker O). A friendlier ``walker_code`` (``L``/``D``/``O``) is also
written for readability.

Usage:
    uv run python scripts/caches/inventory_rnn_runs.py \\
        --runs-root data/selected_runs/rnn_runs_16_32 \\
        --runs-root data/selected_runs/rnn_runs_64 \\
        --runs-root data/selected_runs/rnn_runs_128_256 \\
        --out results/rnn_universality/run_inventory.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lattice_walk_repro.analysis.model_loading import find_final_checkpoint, variant_label


VARIANT_TO_WALKER = {"V1": "L", "V2": "D", "V3": "O"}


def loss_row_from_csv(loss_csv: Path) -> dict:
    if not loss_csv.exists():
        return {"final_val_loss": float("nan"), "final_test_loss": float("nan")}
    df = pd.read_csv(loss_csv)
    val_series = df["val_loss_mean"].dropna() if "val_loss_mean" in df.columns else pd.Series(dtype=float)
    test_series = df["test_loss_mean"].dropna() if "test_loss_mean" in df.columns else pd.Series(dtype=float)
    return {
        "final_val_loss": float(val_series.iloc[-1]) if len(val_series) else float("nan"),
        "final_test_loss": float(test_series.iloc[-1]) if len(test_series) else float("nan"),
    }


def inventory_run(run_dir: Path) -> dict:
    run_dir = run_dir.resolve()
    cfg = yaml.safe_load((run_dir / "run_config.yaml").read_text())
    mc = cfg["model_config"]
    pcfg = cfg["process_config"]
    holes = pcfg.get("holes", []) or []
    intentions = pcfg.get("intentions", None)
    variant = variant_label(holes, intentions)
    ckpt = find_final_checkpoint(run_dir)
    try:
        run_path = str(run_dir.relative_to(ROOT))
    except ValueError:
        run_path = str(run_dir)
    row = {
        "sweep_dir": run_dir.parent.name,
        "run_name": run_dir.name,
        "run_path": run_path,
        "num_layers": int(mc["num_layers"]),
        "hidden_size": int(mc["hidden_size"]),
        "rnn_type": str(mc["rnn_type"]),
        "walker": variant,
        "walker_code": VARIANT_TO_WALKER.get(variant, variant),
        "n_ctx": int(mc["n_ctx"]),
        "final_ckpt_tokens": int(ckpt.stem) if ckpt is not None else -1,
    }
    row.update(loss_row_from_csv(run_dir / "loss.csv"))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runs-root",
        type=Path,
        action="append",
        required=True,
        help="Directory containing RNN run subdirectories. Repeatable.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results/rnn_universality/run_inventory.csv",
    )
    args = parser.parse_args()

    rows = []
    for root in args.runs_root:
        run_dirs = sorted(p for p in root.iterdir() if (p / "run_config.yaml").exists())
        if not run_dirs:
            print(f"[warn] no runs found under {root}")
            continue
        for run_dir in run_dirs:
            rows.append(inventory_run(run_dir))

    if not rows:
        raise SystemExit("no runs inventoried")

    df = pd.DataFrame(rows).sort_values(
        ["sweep_dir", "num_layers", "hidden_size", "rnn_type", "walker_code", "run_name"]
    ).reset_index(drop=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    cell_counts = (
        df.groupby(["sweep_dir", "num_layers", "hidden_size", "rnn_type", "walker_code"])
        .size()
        .reset_index(name="n_runs")
    )
    print(f"Wrote {args.out} ({len(df)} runs total)")
    print()
    print(cell_counts.to_string(index=False))


if __name__ == "__main__":
    main()
