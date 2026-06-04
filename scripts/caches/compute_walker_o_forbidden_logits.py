"""Per-run summary of Walker O forbidden-step output logits.

For each AdamW/no-weight-decay selected run trained on Walker O, this script
loads the final checkpoint, enumerates all valid walk prefixes adjacent to an
obstacle, and records the model output logits for both:

  - the next step(s) that would land on an obstacle, and
  - the other legal, non-obstacle next steps from the same prefix.

The summarized value is the gauge-fixed output logit ``l = z_step - mean_j z_j``
(z is the raw four-token output-logit vector). Per-run, per-step-category
statistics (notably the weighted/centered-logit medians) are written to
``results/walker_o_forbidden_logits/walker_o_forbidden_logits_summary.csv``,
which the activations->feature analysis reads to regularize Walker O's
obstacle-blocked logit channels.

Usage:
    uv run python scripts/caches/compute_walker_o_forbidden_logits.py --device cpu
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lattice_walk_repro.walk_engine.logGreensFunction import logGreensFunction  # noqa: E402
from lattice_walk_repro.analysis.model_loading import find_final_checkpoint, load_model, variant_label  # noqa: E402
from lattice_walk_repro.analysis.features import centered_logits  # noqa: E402
from scripts._shared.run_selections import run_number  # noqa: E402


RUNS_ROOT_DEFAULT = ROOT / "data/selected_runs"
OUT_DIR_DEFAULT = ROOT / "results/walker_o_forbidden_logits"
D_HEADS_DEFAULT = (8, 16, 32, 64, 128)
TOKEN_LABELS = ("L", "R", "D", "U")
PLOT_CATEGORY_ORDER = ("non_obstacle", "forbidden_L", "forbidden_R", "forbidden_D", "forbidden_U")
STEP_DIRS = torch.tensor(
    [[-1, 0], [1, 0], [0, -1], [0, 1]],
    dtype=torch.long,
)


@dataclass(frozen=True)
class PrefixBatch:
    length: int
    tokens: torch.Tensor
    xy: torch.Tensor
    forbidden_mask: torch.Tensor
    log_prob: torch.Tensor


def parse_d_heads(text: str) -> list[int]:
    values = [int(part.strip()) for part in text.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("at least one d_head is required")
    return values


def quantile(values: np.ndarray, q: float) -> float:
    if values.size == 0:
        return float("nan")
    return float(np.quantile(values, q))


def summarize(values: np.ndarray, weights: np.ndarray | None = None) -> dict[str, float | int]:
    out: dict[str, float | int] = {
        "n_logits": int(values.size),
        "min": float(np.min(values)) if values.size else float("nan"),
        "p01": quantile(values, 0.01),
        "p05": quantile(values, 0.05),
        "p25": quantile(values, 0.25),
        "median": quantile(values, 0.50),
        "mean": float(np.mean(values)) if values.size else float("nan"),
        "p75": quantile(values, 0.75),
        "p95": quantile(values, 0.95),
        "p99": quantile(values, 0.99),
        "max": float(np.max(values)) if values.size else float("nan"),
        "std": float(np.std(values)) if values.size else float("nan"),
    }
    if weights is not None and values.size and float(weights.sum()) > 0:
        w = weights / weights.sum()
        out["weighted_mean"] = float(np.sum(w * values))
    else:
        out["weighted_mean"] = float("nan")
    return out


def plot_category(step_kind: str, step: str) -> str:
    if step_kind == "forbidden":
        return f"forbidden_{step}"
    return "non_obstacle"


def marginalized_prefix_log_prob(
    g: logGreensFunction,
    x: torch.Tensor,
    y: torch.Tensor,
    length: int,
    intentions: list[list[int]] | list[tuple[int, int]] | None,
) -> torch.Tensor:
    if not intentions:
        intentions = [(0, 0)]
    length_tensor = torch.full_like(x, int(length))
    terms = []
    for target in intentions:
        target_tuple = (int(target[0]), int(target[1]))
        log_comp = g.log_completions_batch(x, y, length_tensor, target=target_tuple)
        log_total = g.log_completions(0, 0, 0, target=target_tuple)
        terms.append(log_comp - log_total)
    stacked = torch.stack(terms, dim=0)
    return torch.logsumexp(stacked, dim=0) - math.log(len(terms))


def enumerate_prefix_batches(
    *,
    top: int,
    holes: list[list[int]],
    intentions: list[list[int]] | None,
    n_ctx: int,
    device: str,
) -> list[PrefixBatch]:
    """Return unique valid prefixes and obstacle-directed next-step masks."""
    ctx_len = int(n_ctx) - 1
    g = logGreensFunction(top=top, holes=holes, backend="torch", device=device)
    step_dirs = STEP_DIRS.to(device)
    holes_tensor = torch.tensor(holes, dtype=torch.long, device=device)
    batches: list[PrefixBatch] = []

    for length in range(1, ctx_len + 1):
        tokens = torch.tensor(
            list(itertools.product(range(4), repeat=length)),
            dtype=torch.long,
            device=device,
        )
        positions = step_dirs[tokens].cumsum(dim=1)
        xy = positions[:, -1, :]

        crosses_hole = torch.zeros(tokens.shape[0], dtype=torch.bool, device=device)
        if holes_tensor.numel() > 0:
            for hx, hy in holes_tensor:
                crosses_hole |= ((positions[..., 0] == hx) & (positions[..., 1] == hy)).any(dim=1)

        prefix_log_prob = marginalized_prefix_log_prob(
            g,
            xy[:, 0],
            xy[:, 1],
            length,
            intentions,
        )
        valid = (~crosses_hole) & torch.isfinite(prefix_log_prob)

        next_xy = xy[:, None, :] + step_dirs[None, :, :]
        forbidden = torch.zeros((tokens.shape[0], 4), dtype=torch.bool, device=device)
        if holes_tensor.numel() > 0:
            for hx, hy in holes_tensor:
                forbidden |= (next_xy[..., 0] == hx) & (next_xy[..., 1] == hy)

        keep = valid & forbidden.any(dim=1)
        if keep.any():
            batches.append(PrefixBatch(
                length=length,
                tokens=tokens[keep].detach().cpu(),
                xy=xy[keep].detach().cpu(),
                forbidden_mask=forbidden[keep].detach().cpu(),
                log_prob=prefix_log_prob[keep].detach().cpu(),
            ))

    return batches


def iter_adamw_runs(runs_root: Path, d_heads: list[int]) -> list[Path]:
    runs: list[Path] = []
    for d_head in d_heads:
        sweep_dir = runs_root / f"adamw_nowd_dh{d_head}"
        if not sweep_dir.exists():
            print(f"[warn] missing {sweep_dir}", flush=True)
            continue
        runs.extend(sorted(sweep_dir.glob("run_*_lattice_walk"), key=run_number))
    return runs


def is_walker_o_run(run_dir: Path) -> bool:
    with (run_dir / "run_config.yaml").open() as f:
        cfg = yaml.safe_load(f)
    pcfg = cfg.get("process_config", {})
    return variant_label(pcfg.get("holes", []) or [], pcfg.get("intentions", None)) == "V3"


@torch.no_grad()
def collect_run_samples(
    run_dir: Path,
    *,
    device: str,
    batch_size: int,
    prefix_cache: dict[tuple, list[PrefixBatch]],
) -> tuple[pd.DataFrame, dict[str, object]]:
    with (run_dir / "run_config.yaml").open() as f:
        cfg = yaml.safe_load(f)
    mc = cfg["model_config"]
    pcfg = cfg["process_config"]
    holes = pcfg.get("holes", []) or []
    intentions = pcfg.get("intentions", None)

    ckpt = find_final_checkpoint(run_dir)
    if ckpt is None:
        raise FileNotFoundError(f"No numeric checkpoint in {run_dir}")

    cache_key = (
        int(pcfg["top"]),
        tuple(tuple(h) for h in holes),
        tuple(tuple(i) for i in (intentions or [(0, 0)])),
        int(mc["n_ctx"]),
        device,
    )
    if cache_key not in prefix_cache:
        prefix_cache[cache_key] = enumerate_prefix_batches(
            top=int(pcfg["top"]),
            holes=holes,
            intentions=intentions,
            n_ctx=int(mc["n_ctx"]),
            device=device,
        )
    prefix_batches = prefix_cache[cache_key]

    model = load_model(cfg, ckpt, device)
    rows: list[pd.DataFrame] = []

    for prefix_batch in prefix_batches:
        tokens_all = prefix_batch.tokens
        for start in range(0, tokens_all.shape[0], batch_size):
            end = min(tokens_all.shape[0], start + batch_size)
            tokens = tokens_all[start:end].to(device)
            logits = model(tokens.int())[:, -1, :].detach().cpu()
            centered = centered_logits(logits)
            log_probs = torch.log_softmax(logits, dim=-1)

            forbidden = prefix_batch.forbidden_mask[start:end]
            allowed_logits = logits.clone()
            allowed_logits[forbidden] = -float("inf")
            best_allowed = allowed_logits.max(dim=-1).values

            xy = prefix_batch.xy[start:end]
            prefix_log_prob = prefix_batch.log_prob[start:end]

            for step_kind, is_forbidden, mask in (
                ("forbidden", True, forbidden),
                ("non_obstacle", False, ~forbidden),
            ):
                sample_idx, token_idx = torch.nonzero(mask, as_tuple=True)
                if sample_idx.numel() == 0:
                    continue
                frame = pd.DataFrame({
                    "sweep": run_dir.parent.name,
                    "run": run_dir.name,
                    "run_number": run_number(run_dir),
                    "checkpoint": ckpt.name,
                    "n_layers": int(mc["n_layers"]),
                    "n_heads": int(mc["n_heads"]),
                    "d_head": int(mc["d_head"]),
                    "d_model": int(mc["d_model"]),
                    "prefix_len": int(prefix_batch.length),
                    "x": xy[sample_idx, 0].numpy(),
                    "y": xy[sample_idx, 1].numpy(),
                    "step_token": token_idx.numpy(),
                    "step": [TOKEN_LABELS[int(i)] for i in token_idx.numpy()],
                    "step_kind": step_kind,
                    "is_forbidden": is_forbidden,
                    "plot_category": [
                        plot_category(step_kind, TOKEN_LABELS[int(i)])
                        for i in token_idx.numpy()
                    ],
                    "prefix_prob": torch.exp(prefix_log_prob[sample_idx]).numpy(),
                    "raw_logit": logits[sample_idx, token_idx].numpy(),
                    "centered_logit": centered[sample_idx, token_idx].numpy(),
                    "log_prob": log_probs[sample_idx, token_idx].numpy(),
                    "margin_to_best_allowed": (
                        logits[sample_idx, token_idx] - best_allowed[sample_idx]
                    ).numpy(),
                })
                rows.append(frame)

    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    if rows:
        samples = pd.concat(rows, ignore_index=True)
    else:
        samples = pd.DataFrame()
    meta = {
        "sweep": run_dir.parent.name,
        "run": run_dir.name,
        "run_number": run_number(run_dir),
        "checkpoint": ckpt.name,
        "n_layers": int(mc["n_layers"]),
        "n_heads": int(mc["n_heads"]),
        "d_head": int(mc["d_head"]),
        "d_model": int(mc["d_model"]),
        "n_prefixes_with_forbidden": int(sum(batch.tokens.shape[0] for batch in prefix_batches)),
    }
    return samples, meta


def build_summary(samples: pd.DataFrame, metas: list[dict[str, object]]) -> pd.DataFrame:
    rows = []
    meta_by_run = {str(meta["run"]): meta for meta in metas}
    for (run, category), sub in samples.groupby(["run", "plot_category"], sort=False):
        values = sub["centered_logit"].to_numpy(dtype=np.float64)
        weights = sub["prefix_prob"].to_numpy(dtype=np.float64)
        row = dict(meta_by_run[run])
        row["plot_category"] = category
        row["step_kind"] = str(sub["step_kind"].iloc[0])
        row["step"] = str(sub["step"].iloc[0]) if bool(sub["is_forbidden"].iloc[0]) else "any"
        row["is_forbidden"] = bool(sub["is_forbidden"].iloc[0])
        row.update(summarize(values, weights=weights))
        row["raw_mean"] = float(sub["raw_logit"].mean())
        row["raw_median"] = float(sub["raw_logit"].median())
        row["log_prob_mean"] = float(sub["log_prob"].mean())
        row["log_prob_median"] = float(sub["log_prob"].median())
        row["margin_mean"] = float(sub["margin_to_best_allowed"].mean())
        row["margin_median"] = float(sub["margin_to_best_allowed"].median())
        rows.append(row)
    out = pd.DataFrame(rows)
    category_rank = {category: i for i, category in enumerate(PLOT_CATEGORY_ORDER)}
    out["category_rank"] = out["plot_category"].map(category_rank)
    out = out.sort_values(["d_head", "n_layers", "n_heads", "category_rank"])
    return out.drop(columns=["category_rank"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    parser.add_argument("--d-heads", type=parse_d_heads, default=list(D_HEADS_DEFAULT))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args()

    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    all_samples: list[pd.DataFrame] = []
    metas: list[dict[str, object]] = []
    prefix_cache: dict[tuple, list[PrefixBatch]] = {}

    runs = [run for run in iter_adamw_runs(args.runs_root, args.d_heads) if is_walker_o_run(run)]
    print(f"[info] found {len(runs)} Walker O runs", flush=True)
    for run_dir in runs:
        print(f"[load] {run_dir}", flush=True)
        samples, meta = collect_run_samples(
            run_dir,
            device=args.device,
            batch_size=args.batch_size,
            prefix_cache=prefix_cache,
        )
        n_forbidden = int(samples["is_forbidden"].sum()) if not samples.empty else 0
        n_non_obstacle = int((~samples["is_forbidden"]).sum()) if not samples.empty else 0
        print(
            f"       {n_forbidden} forbidden and {n_non_obstacle} non-obstacle logits "
            f"from {meta['checkpoint']}",
            flush=True,
        )
        all_samples.append(samples)
        metas.append(meta)

    samples_df = pd.concat(all_samples, ignore_index=True)
    summary_df = build_summary(samples_df, metas)

    summary_path = out_dir / "walker_o_forbidden_logits_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"[done] wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
