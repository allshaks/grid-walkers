from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

RunSpec = tuple[str, str, str, str]


# Legacy hard-coded selections from the pre-AdamW figure scripts. These are kept
# for reproducibility; current paper figure commands use adamw-nowd presets.
PAPER_UNIVERSALITY_RUN_TABLE: list[RunSpec] = [
    ("data/selected_runs/20260427012739", "run_0_L1_H1_DH32_DM32_lattice_walk", "V1", "V1 (DH 32)"),
    ("data/selected_runs/20260427012739", "run_2_L1_H1_DH64_DM64_lattice_walk", "V1", "V1 (DH 64)"),
    ("data/selected_runs/20260427012739", "run_4_L1_H1_DH128_DM128_lattice_walk", "V1", "V1 (DH 128)"),
    ("data/selected_runs/20260427012739", "run_1_L1_H1_DH32_DM32_lattice_walk", "V2", "V2 (DH 32)"),
    ("data/selected_runs/20260427012739", "run_3_L1_H1_DH64_DM64_lattice_walk", "V2", "V2 (DH 64)"),
    ("data/selected_runs/20260427012739", "run_5_L1_H1_DH128_DM128_lattice_walk", "V2", "V2 (DH 128)"),
    ("data/selected_runs/20260427011551", "run_0_L1_H1_DH32_DM32_lattice_walk", "V3-1L", "V3 1L (DH 32, H 1)"),
    ("data/selected_runs/20260427011551", "run_2_L1_H2_DH32_DM64_lattice_walk", "V3-1L", "V3 1L (DH 32, H 2)"),
    ("data/selected_runs/20260427011551", "run_4_L1_H1_DH64_DM64_lattice_walk", "V3-1L", "V3 1L (DH 64, H 1)"),
    ("data/selected_runs/20260427011551", "run_6_L1_H2_DH64_DM128_lattice_walk", "V3-1L", "V3 1L (DH 64, H 2)"),
    ("data/selected_runs/20260426111820", "run_0_L2_H2_DH32_DM64_lattice_walk", "V3-2L", "V3 2L (DH 32)"),
    ("data/selected_runs/20260426111820", "run_1_L2_H2_DH64_DM128_lattice_walk", "V3-2L", "V3 2L (DH 64)"),
]

PAPER_LAYER0_RUN_SPECS: list[RunSpec] = [
    ("20260427012739", "run_0_L1_H1_DH32_DM32_lattice_walk", "V1", "V1 L1 DH32"),
    ("20260427012739", "run_1_L1_H1_DH32_DM32_lattice_walk", "V2", "V2 L1 DH32"),
    ("20260427012739", "run_2_L1_H1_DH64_DM64_lattice_walk", "V1", "V1 L1 DH64"),
    ("20260427012739", "run_3_L1_H1_DH64_DM64_lattice_walk", "V2", "V2 L1 DH64"),
    ("20260427012739", "run_4_L1_H1_DH128_DM128_lattice_walk", "V1", "V1 L1 DH128"),
    ("20260427012739", "run_5_L1_H1_DH128_DM128_lattice_walk", "V2", "V2 L1 DH128"),
    ("20260426111820", "run_0_L2_H2_DH32_DM64_lattice_walk", "V3-2L", "V3 2L DH32"),
    ("20260426111820", "run_1_L2_H2_DH64_DM128_lattice_walk", "V3-2L", "V3 2L DH64"),
]

DEFAULT_ADAMW_D_HEADS = (8, 16, 32, 64, 128)


def parse_d_heads(text: str | None) -> list[int]:
    if not text:
        return list(DEFAULT_ADAMW_D_HEADS)
    values = [int(part.strip()) for part in text.split(",") if part.strip()]
    if not values:
        raise ValueError("at least one d_head is required")
    return values


def run_number(run_dir: Path) -> int:
    """Run index parsed from a ``run_<i>_...`` directory name."""
    return int(run_dir.name.split("_", 2)[1])


def adamw_nowd_layer0_run_specs(d_heads: Iterable[int] = DEFAULT_ADAMW_D_HEADS) -> list[RunSpec]:
    specs: list[RunSpec] = []
    for d_head in d_heads:
        sweep = f"adamw_nowd_dh{d_head}"
        dm_h1 = d_head
        dm_h2 = 2 * d_head
        specs.extend([
            (sweep, f"run_0_L1_H1_DH{d_head}_DM{dm_h1}_lattice_walk", "V1", f"V1 L1 H1 DH{d_head}"),
            (sweep, f"run_1_L1_H1_DH{d_head}_DM{dm_h1}_lattice_walk", "V2", f"V2 L1 H1 DH{d_head}"),
            (sweep, f"run_11_L2_H2_DH{d_head}_DM{dm_h2}_lattice_walk", "V3-2L", f"V3 2L H2 DH{d_head}"),
        ])
    return specs


def adamw_nowd_universality_run_table(d_heads: Iterable[int] = DEFAULT_ADAMW_D_HEADS) -> list[RunSpec]:
    specs: list[RunSpec] = []
    for d_head in d_heads:
        sweep = f"data/selected_runs/adamw_nowd_dh{d_head}"
        dm_h1 = d_head
        dm_h2 = 2 * d_head
        specs.extend([
            (sweep, f"run_0_L1_H1_DH{d_head}_DM{dm_h1}_lattice_walk", "V1", f"V1 (DH {d_head})"),
            (sweep, f"run_1_L1_H1_DH{d_head}_DM{dm_h1}_lattice_walk", "V2", f"V2 (DH {d_head})"),
            (sweep, f"run_2_L1_H1_DH{d_head}_DM{dm_h1}_lattice_walk", "V3-1L", f"V3 1L (DH {d_head}, H 1)"),
            (sweep, f"run_5_L1_H2_DH{d_head}_DM{dm_h2}_lattice_walk", "V3-1L", f"V3 1L (DH {d_head}, H 2)"),
            (sweep, f"run_11_L2_H2_DH{d_head}_DM{dm_h2}_lattice_walk", "V3-2L", f"V3 2L (DH {d_head}, H 2)"),
        ])
    return specs


def load_run_specs_csv(path: str | Path) -> list[RunSpec]:
    rows: list[RunSpec] = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        missing = {"sweep", "run_name", "group", "label"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        for row in reader:
            rows.append((row["sweep"], row["run_name"], row["group"], row["label"]))
    if not rows:
        raise ValueError(f"{path} did not contain any run specs")
    return rows


def resolve_run_dir(
    repo: Path,
    selected_runs_root: str | Path,
    sweep: str,
    run_name: str,
) -> Path:
    sweep_path = Path(sweep)
    if sweep_path.is_absolute():
        return sweep_path / run_name
    if sweep_path.parts and sweep_path.parts[0] in {"data", "results"}:
        return repo / sweep_path / run_name
    return repo / selected_runs_root / sweep_path / run_name


def specs_for_preset(kind: str, preset: str, d_heads: Iterable[int]) -> list[RunSpec]:
    if kind == "universality":
        if preset == "paper":
            return list(PAPER_UNIVERSALITY_RUN_TABLE)
        if preset == "adamw-nowd":
            return adamw_nowd_universality_run_table(d_heads)
    if kind == "layer0":
        if preset == "paper":
            return list(PAPER_LAYER0_RUN_SPECS)
        if preset == "adamw-nowd":
            return adamw_nowd_layer0_run_specs(d_heads)
    raise ValueError(f"unknown {kind} preset: {preset}")
