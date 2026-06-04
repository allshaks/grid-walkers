"""Run all public reproduction targets into an output directory."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(args: list[str], *, env: dict[str, str]) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, cwd=ROOT, env=env, check=True)


def sanitize_text_outputs(out: Path) -> None:
    root_prefix = str(ROOT.resolve()) + "/"
    for path in (ROOT / out).rglob("*"):
        if path.suffix.lower() not in {".csv", ".tex", ".txt"}:
            continue
        text = path.read_text()
        cleaned = text.replace(root_prefix, "")
        if cleaned != text:
            path.write_text(cleaned)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    out = args.output_dir
    figs = out / "figs"
    metrics = out / "metrics"
    analysis = out / "analysis"
    for path in (figs, metrics, analysis):
        (ROOT / path).mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    py = sys.executable

    run([py, "scripts/figures/tab_feature_r2_arch.py", "--out", str(out / "tab_feature_r2_arch.tex")], env=env)
    run([py, "scripts/figures/fig_walker_schematics.py", "--out", str(figs / "walker_schematics.pdf")], env=env)
    run(
        [
            py,
            "scripts/figures/fig_activation_to_feature_r2_all_dheads.py",
            "--device",
            args.device,
            "--out",
            str(figs / "fig_activation_to_feature_r2_all_dheads.pdf"),
        ],
        env=env,
    )
    run(
        [
            py,
            "scripts/figures/fig_activation_geometry_combined.py",
            "--device",
            args.device,
            "--out",
            str(figs / "fig_activation_geometry_combined.pdf"),
        ],
        env=env,
    )
    run(
        [
            py,
            "scripts/figures/fig_r2_universality_combined.py",
            "--device",
            args.device,
            "--universality-in",
            "results/universality_adamw_nowd",
            "--forward-q-csv",
            str(figs / "fig_activation_to_feature_r2_all_dheads.csv"),
            "--out",
            str(figs / "fig_r2_universality_combined.pdf"),
        ],
        env=env,
    )
    run(
        [
            py,
            "scripts/figures/fig_first_layer_encoding.py",
            "--device",
            args.device,
            "--out-prefix",
            str(figs / "fig_first_layer_encoding"),
            "--metrics-out",
            str(metrics / "first_layer_encoding_metrics.csv"),
        ],
        env=env,
    )
    run(
        [
            py,
            "scripts/figures/fig_feature_pipeline.py",
            "--run-preset",
            "adamw-nowd",
            "--camera-ready-ld",
            "--skip-individual",
            "--raw-logits",
            "--camera-ready-name",
            "fig_pipeline_angled_raw_logits",
            "--out",
            str(figs),
        ],
        env=env,
    )
    run(
        [
            py,
            "scripts/figures/fig_universality.py",
            "--in",
            "results/universality_adamw_nowd",
            "--out",
            str(figs),
            "--exclude-d-heads",
            "8,16",
            "--feature-exclude-d-heads",
            "16",
            "--main-d-head",
            "64",
        ],
        env=env,
    )
    run(
        [
            py,
            "scripts/figures/fig_output_logit_pca_dim.py",
            "--device",
            args.device,
            "--raw-logits",
            "--out",
            str(figs / "fig_output_logit_pca_dim_raw_logits.pdf"),
        ],
        env=env,
    )
    run(
        [
            py,
            "scripts/figures/fig_rnn_capacity.py",
            "--representation",
            "results/rnn_universality/rnn_zoo_representation.csv",
            "--losses",
            "results/rnn_universality/rnn_zoo_losses.csv",
            "--out-dir",
            str(analysis / "rnn_capacity"),
            "--paper-fig-dir",
            str(figs),
        ],
        env=env,
    )
    run(
        [
            py,
            "scripts/figures/fig_rnn_geometry_variants_combined.py",
            "--inventory",
            "results/rnn_universality/run_inventory.csv",
            "--hidden-size",
            "128",
            "--device",
            args.device,
            "--out",
            str(figs / "fig_rnn_geometry_variants_combined"),
        ],
        env=env,
    )
    run(
        [
            py,
            "scripts/figures/fig_cross_arch_cka.py",
            "--input-dir",
            "results/rnn_universality/cross_arch_cka",
            "--out",
            str(analysis / "cross_arch_cka" / "fig_cka_residual_all_walkers"),
            "--paper-fig-dir",
            str(figs),
        ],
        env=env,
    )
    run([py, "scripts/figures/tab_walker_losses.py", "--runs_root", "data/selected_runs", "--out_dir", str(out)], env=env)
    run(
        [
            py,
            "scripts/figures/fig_rnn_loss_curves.py",
            "--out",
            str(figs / "rnn_loss_curves_grid"),
            "--table-out",
            str(out / "tab_rnn_losses.tex"),
        ],
        env=env,
    )
    sanitize_text_outputs(out)


if __name__ == "__main__":
    main()
