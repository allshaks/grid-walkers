# Grid Walkers — Reproduction Code

This repository reproduces the figures, tables, and trained models from the paper
*Predictive Statistics Shape Emergent World Representations of Grid Walkers*.

The artifact includes:

- Figure and table scripts needed for the paper outputs.
- Training code for transformer (TransformerLens) and recurrent models on the
  lattice-walk task.
- Final checkpoints only: `run_config.yaml`, `loss.csv`, and `1248253440.pt`
  for each selected transformer and RNN run.
- Cached CSV results for expensive analyses, together with scripts that
  regenerate the public figures from those caches.

Generated files are written to `outputs/`.

## Setup

Install dependencies with:

```bash
uv sync
```

The dependency set is intentionally smaller than the research workspace.

## Repository Layout

```
scripts/
  run_all_figures.py    # regenerate every paper figure and table
  train_model.py        # train a transformer or RNN lattice-walk model
  figures/              # one script per paper output (fig_*.py / tab_*.py)
  caches/               # expensive analyses that rebuild the shipped CSV caches
  _shared/              # run-selection presets imported by the above (not run directly)
lattice_walk_repro/     # importable library
  analysis/             #   activation/feature/CKA analysis used by the figures
  walk_engine/          #   Green's-function lattice-walk ground-truth engine
  ...                   #   data, models, training
configs/                # smoke-test training configs
data/selected_runs/     # final checkpoints for the released runs
results/                # shipped CSV caches consumed by the figure scripts
```

## Reproduce All Outputs

Run:

```bash
uv run python scripts/run_all_figures.py --device cpu --output-dir outputs
```

The runner writes figures under `outputs/figs/` and tables directly under
`outputs/`.

### Figure and table map

Each script under `scripts/figures/` builds one paper output. Run them
individually, or all at once via `run_all_figures.py`.

| Script | Output(s) (under `outputs/`) |
| --- | --- |
| `figures/fig_walker_schematics.py` | `figs/walker_schematics.pdf` |
| `figures/fig_activation_geometry_combined.py` | `figs/fig_activation_geometry_combined.pdf` (+ `.csv`) |
| `figures/fig_activation_to_feature_r2_all_dheads.py` | `figs/fig_activation_to_feature_r2_all_dheads.pdf` (+ `.csv`) |
| `figures/fig_r2_universality_combined.py` | `figs/fig_r2_universality_combined.pdf` (+ `.csv`) |
| `figures/fig_universality.py` | `figs/fig_features.pdf`, `figs/fig_cka_full.pdf`, … |
| `figures/fig_first_layer_encoding.py` | `figs/fig_first_layer_encoding_summary.pdf` |
| `figures/fig_feature_pipeline.py` | `figs/fig_pipeline_angled_raw_logits.pdf` |
| `figures/fig_output_logit_pca_dim.py` | `figs/fig_output_logit_pca_dim_raw_logits.pdf` (+ `.csv`) |
| `figures/fig_rnn_capacity.py` | `figs/fig_rnn_capacity_loss.pdf`, `figs/fig_rnn_capacity_r2.pdf` |
| `figures/fig_rnn_geometry_variants_combined.py` | `figs/fig_rnn_geometry_variants_combined.pdf` |
| `figures/fig_cross_arch_cka.py` | `figs/fig_cka_residual_all_walkers.pdf` |
| `figures/fig_rnn_loss_curves.py` | `figs/rnn_loss_curves_grid.pdf` (+ `tab_rnn_losses.tex`) |
| `figures/tab_feature_r2_arch.py` | `tab_feature_r2_arch.tex` |
| `figures/tab_walker_losses.py` | `tab_walker_losses.tex` (+ `figs/loss_curves_grid.pdf`, `figs/run_summary.csv`) |

## Train Models

Smoke-test a transformer training run:

```bash
uv run python scripts/train_model.py --config configs/smoke_transformer.yaml --output-dir outputs/smoke_training/transformer --device cpu
```

Smoke-test an RNN training run:

```bash
uv run python scripts/train_model.py --config configs/smoke_rnn.yaml --output-dir outputs/smoke_training/rnn --device cpu
```

To retrain a released architecture, pass one of the sanitized
`data/selected_runs/**/run_config.yaml` files as `--config` and choose a fresh
output directory. Full paper-scale retraining is GPU-time intensive; the
included checkpoints are the exact final checkpoints used for the reproduced
figures and tables.

## Recompute Expensive Caches

The release ships cached CSVs so the figure reproduction command remains
practical. The analysis scripts used to rebuild those caches are included:

```bash
uv run python scripts/caches/universality_cka.py --run-preset adamw-nowd --adamw-d-heads 8,16,32,64,128 --device cpu --state-cv-folds 10 --out results/universality_adamw_nowd
uv run python scripts/caches/inventory_rnn_runs.py --runs-root data/selected_runs/rnn_runs_16_32 --runs-root data/selected_runs/rnn_runs_64 --runs-root data/selected_runs/rnn_runs_128_256 --out results/rnn_universality/run_inventory.csv
uv run python scripts/caches/analyze_rnn_zoo.py --inventory results/rnn_universality/run_inventory.csv --out results/rnn_universality --device cpu
uv run python scripts/caches/rnn_transformer_cka.py --inventory results/rnn_universality/run_inventory.csv --out results/rnn_universality/cross_arch_cka --device cpu
uv run python scripts/caches/compute_walker_o_forbidden_logits.py --device cpu --out-dir results/walker_o_forbidden_logits
```

These commands are slower than plotting from the included caches.

## Acknowledgments

The model-training infrastructure used to produce the released checkpoints was
based in part on the
[`epsilon_transformers`](https://github.com/adamimos/epsilon-transformers)
repository, whose authors we thank. The reproduction, figure, and analysis code
in this repository was written independently for this work.
