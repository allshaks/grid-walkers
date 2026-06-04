"""Train a transformer or RNN lattice-walk model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lattice_walk_repro.training_core import train_from_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Training YAML config.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for run_config.yaml, loss.csv, final.pt.")
    parser.add_argument("--device", default="cpu", help="Torch device, for example cpu or cuda:0.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override n_epochs * batches_per_epoch.")
    parser.add_argument("--seed", type=int, default=None, help="Override the config seed.")
    parser.add_argument("--log-every", type=int, default=50, help="Print every N steps.")
    train_from_config(parser.parse_args())


if __name__ == "__main__":
    main()
