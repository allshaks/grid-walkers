"""Cross-architecture state-mean lCKA between RNNs and transformers (Analysis C).

Per walker, builds two CKA structures:

  Residual-stream / hidden-layer matrix (all vs all)
      Rows/cols: every transformer residual-stream hook (resid_pre,
      resid_mid, resid_post for every block) for the canonical transformer +
      every per-layer hidden state of every RNN in the inventory. State-mean
      lCKA is computed pairwise across all of these. There is **no**
      assumption that a particular transformer hook should align with a
      particular RNN layer. LayerNorm hooks are deliberately excluded since
      RNNs have no analogue.

  Logits matrix (logits-only)
      Rows/cols: transformer logits + every RNN's logits. Logits are
      compared only with logits.

Both linear decodability (activation → v_t) and linear encodability
(v_t → activation) are written into a per-(model, hook) CSV so the
companion plotting code can show both directions.

Outputs (under --out):
  cka_residual_matrix_walker_<W>.csv  full all-vs-all resid+RNN matrix
  cka_logits_matrix_walker_<W>.csv    logits-vs-logits matrix
  cka_residual_block_summary.csv      within-T / within-R / RNN×T block stats

Usage:
    uv run python scripts/caches/rnn_transformer_cka.py \\
        --inventory results/rnn_universality/run_inventory.csv \\
        --out results/rnn_universality/cross_arch_cka/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lattice_walk_repro.analysis.lattice_metrics import (
    equiv_weights_disp_len,
    linear_cka,
)
from lattice_walk_repro.analysis.rnn import collect_run as collect_rnn_run
from lattice_walk_repro.analysis.ground_truth import compute_ground_truth
from lattice_walk_repro.analysis.model_loading import find_final_checkpoint, load_model
from lattice_walk_repro.analysis.features import build_features, build_state_ids, state_mean


TRANSFORMER_BY_WALKER = {
    "L": ("data/selected_runs/adamw_nowd_dh64", "run_0_L1_H1_DH64_DM64_lattice_walk"),
    "D": ("data/selected_runs/adamw_nowd_dh64", "run_1_L1_H1_DH64_DM64_lattice_walk"),
    "O": ("data/selected_runs/adamw_nowd_dh64", "run_11_L2_H2_DH64_DM128_lattice_walk"),
}

# Sentinel string used as a hook key for the (virtual) transformer logits
# output. The model returns logits directly from `run_with_cache`, so the
# logits live alongside the cache rather than inside it.
LOGITS_HOOK = "logits"


def transformer_resid_hook_sequence(n_layers: int) -> list[tuple[str, str]]:
    """Transformer residual-stream hooks only (no LayerNorm, no logits)."""
    seq = [("blocks.0.hook_resid_pre", "T.pre")]
    for layer in range(n_layers):
        seq.append((f"blocks.{layer}.hook_resid_mid", f"T.L{layer}.post_attn"))
        seq.append((f"blocks.{layer}.hook_resid_post", f"T.L{layer}.post_mlp"))
    return seq


def rnn_layer_hook_sequence(num_layers: int) -> list[tuple[str, str]]:
    """RNN per-layer hidden-state hooks (logits handled separately)."""
    return [(f"rnn.layer_{layer}.hook_hidden", f"layer_{layer}") for layer in range(num_layers)]


# Backwards-compatible aliases retained for downstream importers (geometry /
# trajectory scripts).
def transformer_hook_sequence(n_layers: int) -> list[tuple[str, str]]:
    """Alias for residual-stream sequence, kept for backward compatibility."""
    return [(h, s.replace("T.", "")) for h, s in transformer_resid_hook_sequence(n_layers)]


def rnn_hook_sequence(num_layers: int) -> list[tuple[str, str]]:
    """Layer hooks + logits (used by older geometry/trajectory scripts)."""
    seq = list(rnn_layer_hook_sequence(num_layers))
    seq.append(("output_layer.hook_logits", "logits"))
    return seq


@torch.no_grad()
def collect_transformer(
    run_dir: Path, hooks: list[str], device: str, gt_cache: dict
) -> dict:
    cfg = yaml.safe_load((run_dir / "run_config.yaml").read_text())
    mc = cfg["model_config"]
    pcfg = cfg["process_config"]
    n_ctx = int(mc["n_ctx"])
    ctx_len = n_ctx - 1
    n_layers = int(mc["n_layers"])

    holes_t = tuple(tuple(h) for h in (pcfg.get("holes", []) or []))
    intentions_t = tuple(tuple(i) for i in (pcfg.get("intentions", None) or [(0, 0)]))
    key = (int(pcfg["top"]), holes_t, intentions_t, n_ctx)
    if key not in gt_cache:
        gt_cache[key] = compute_ground_truth(
            pcfg["top"],
            pcfg.get("holes", []) or [],
            pcfg.get("intentions", None),
            n_ctx,
            device,
        )
    nn_inputs, gt_proj, valid_mask, disp, n_support = gt_cache[key]

    ckpt = find_final_checkpoint(run_dir)
    model = load_model(cfg, ckpt, device)
    hook_set = set(hooks)
    logits, cache = model.run_with_cache(
        nn_inputs.int(),
        names_filter=lambda x: x in hook_set,
    )
    out = {h: cache[h].reshape(-1, cache[h].shape[-1]).cpu() for h in hooks if h in cache}
    # Centred logits live in a 3-dim subspace of R^4. Mean-centring matches
    # the convention used elsewhere (universality_cka uses mean-centred
    # log-probs as the 4D target).
    logits_flat = logits.reshape(-1, logits.shape[-1]).cpu()
    out[LOGITS_HOOK] = logits_flat - logits_flat.mean(dim=-1, keepdim=True)
    del model, cache, logits
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "kind": "transformer",
        "label": f"T-L{n_layers}-DH{mc['d_head']}",
        "n_layers": n_layers,
        "n_ctx": n_ctx,
        "ctx_len": ctx_len,
        "nn_inputs": nn_inputs.detach().cpu(),
        "gt_proj": gt_proj.detach().cpu(),
        "valid_mask": valid_mask.detach().cpu(),
        "disp": disp.detach().cpu(),
        "n_support": int(n_support),
        "cache": out,
    }


def collect_resid_state_means(
    run: dict,
    hook_pairs: list[tuple[str, str]],
    valid_mask: torch.Tensor,
    state_ids: torch.Tensor,
    weights: torch.Tensor,
    ids_ref: torch.Tensor,
) -> list[tuple[str, str, torch.Tensor]]:
    """Returns (hook_name, hook_short, state_mean) tuples."""
    out = []
    for hook_name, hook_short in hook_pairs:
        A = run["cache"].get(hook_name)
        if A is None:
            continue
        A_flat = A.reshape(-1, A.shape[-1])
        S, ids, _, _ = state_mean(A_flat[valid_mask], state_ids[valid_mask], weights[valid_mask])
        if not torch.equal(ids, ids_ref):
            raise RuntimeError(
                f"state id mismatch on {run['label']} {hook_name}"
            )
        out.append((hook_name, hook_short, S))
    return out


def collect_logits_state_mean(
    run: dict,
    valid_mask: torch.Tensor,
    state_ids: torch.Tensor,
    weights: torch.Tensor,
    ids_ref: torch.Tensor,
) -> torch.Tensor | None:
    """RNN: ``output_layer.hook_logits``. Transformer: ``LOGITS_HOOK``."""
    A = run["cache"].get("output_layer.hook_logits", run["cache"].get(LOGITS_HOOK))
    if A is None:
        return None
    A_flat = A.reshape(-1, A.shape[-1])
    A_flat = A_flat - A_flat.mean(dim=-1, keepdim=True)  # centre across vocab
    S, ids, _, _ = state_mean(A_flat[valid_mask], state_ids[valid_mask], weights[valid_mask])
    if not torch.equal(ids, ids_ref):
        raise RuntimeError(f"state id mismatch on logits of {run['label']}")
    return S


def cross_arch_walker(
    walker_code: str,
    rnn_runs: list[dict],
    rnn_labels: list[str],
    transformer_run: dict,
    transformer_label: str,
    out_dir: Path,
    cv_folds: int,
    cv_seed: int,
) -> dict:
    """Compute the two CKA matrices for one walker."""
    base = transformer_run
    disp = base["disp"]
    valid_mask = base["valid_mask"]
    ctx_len = base["ctx_len"]
    state_ids = build_state_ids(disp, ctx_len)
    weights = equiv_weights_disp_len(disp)[0].reshape(-1)
    feats = build_features(disp, ctx_len)
    F3 = torch.stack([feats["x/t"], feats["y/t"], feats["log(t)"]], dim=1)
    # state_mean here only supplies the canonical state-id ordering (ids_ref)
    # used to align every model's state-means below.
    _, ids_ref, _, _ = state_mean(
        F3[valid_mask], state_ids[valid_mask], weights[valid_mask]
    )

    # --- Residual-stream / hidden-layer set ---
    resid_rows: list[dict] = []  # entries: arch, model_label, hook_name, hook_short, S

    t_resid_seq = transformer_resid_hook_sequence(transformer_run["n_layers"])
    for hook_name, hook_short, S in collect_resid_state_means(
        transformer_run, t_resid_seq, valid_mask, state_ids, weights, ids_ref
    ):
        resid_rows.append(
            {
                "arch": "T",
                "model_label": transformer_label,
                "hook_name": hook_name,
                "hook_short": hook_short,
                "S": S,
            }
        )

    for rnn, lbl in zip(rnn_runs, rnn_labels):
        r_seq = rnn_layer_hook_sequence(rnn["num_layers"])
        for hook_name, hook_short, S in collect_resid_state_means(
            rnn, r_seq, valid_mask, state_ids, weights, ids_ref
        ):
            resid_rows.append(
                {
                    "arch": "R",
                    "model_label": lbl,
                    "hook_name": hook_name,
                    "hook_short": f"{lbl}.{hook_short}",
                    "S": S,
                }
            )

    n = len(resid_rows)
    K = np.ones((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            v = linear_cka(resid_rows[i]["S"], resid_rows[j]["S"], center=True)
            K[i, j] = v
            K[j, i] = v
    resid_labels = [r["hook_short"] for r in resid_rows]
    resid_mat = pd.DataFrame(K, index=resid_labels, columns=resid_labels)
    out_dir.mkdir(parents=True, exist_ok=True)
    resid_mat.to_csv(out_dir / f"cka_residual_matrix_walker_{walker_code}.csv")

    # --- Logits set ---
    logits_rows: list[dict] = []
    t_logits_S = collect_logits_state_mean(transformer_run, valid_mask, state_ids, weights, ids_ref)
    if t_logits_S is not None:
        logits_rows.append(
            {
                "arch": "T",
                "model_label": transformer_label,
                "hook_short": f"{transformer_label}.logits",
                "S": t_logits_S,
            }
        )
    for rnn, lbl in zip(rnn_runs, rnn_labels):
        S = collect_logits_state_mean(rnn, valid_mask, state_ids, weights, ids_ref)
        if S is not None:
            logits_rows.append(
                {
                    "arch": "R",
                    "model_label": lbl,
                    "hook_short": f"{lbl}.logits",
                    "S": S,
                }
            )

    m = len(logits_rows)
    L_mat = np.ones((m, m), dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            v = linear_cka(logits_rows[i]["S"], logits_rows[j]["S"], center=True)
            L_mat[i, j] = v
            L_mat[j, i] = v
    logits_labels = [r["hook_short"] for r in logits_rows]
    logits_mat = pd.DataFrame(L_mat, index=logits_labels, columns=logits_labels)
    logits_mat.to_csv(out_dir / f"cka_logits_matrix_walker_{walker_code}.csv")

    # --- Block-wise summary (residual matrix only; logits matrix is small) ---
    arch = np.array([r["arch"] for r in resid_rows])
    mask_r = arch == "R"
    mask_t = arch == "T"

    def block_stats(mask_a: np.ndarray, mask_b: np.ndarray, exclude_diag: bool):
        sub = K[np.ix_(mask_a, mask_b)]
        if exclude_diag and sub.shape[0] == sub.shape[1] and bool(np.array_equal(mask_a, mask_b)):
            sub = sub[~np.eye(sub.shape[0], dtype=bool)]
        return float(sub.mean()), float(sub.min()), float(sub.max()), int(sub.size)

    rr_mean, rr_min, rr_max, rr_n = block_stats(mask_r, mask_r, exclude_diag=True)
    tt_mean, tt_min, tt_max, tt_n = block_stats(mask_t, mask_t, exclude_diag=True)
    rt_mean, rt_min, rt_max, rt_n = block_stats(mask_r, mask_t, exclude_diag=False)
    summary = pd.DataFrame(
        [
            {"block": "within_RNN_layers", "mean": rr_mean, "min": rr_min, "max": rr_max, "n_pairs": rr_n},
            {"block": "within_Transformer_resid", "mean": tt_mean, "min": tt_min, "max": tt_max, "n_pairs": tt_n},
            {"block": "RNN_layers_vs_Transformer_resid", "mean": rt_mean, "min": rt_min, "max": rt_max, "n_pairs": rt_n},
        ]
    )
    summary["walker_code"] = walker_code
    summary.to_csv(out_dir / f"cka_residual_block_summary_walker_{walker_code}.csv", index=False)

    return {
        "resid_K": K,
        "resid_rows": resid_rows,
        "logits_K": L_mat,
        "logits_rows": logits_rows,
        "summary": summary,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inventory",
        type=Path,
        default=ROOT / "results/rnn_universality/run_inventory.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results/rnn_universality/cross_arch_cka/",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--limit-walkers",
        type=str,
        default=None,
        help="Comma-separated subset of walker codes (e.g. 'L,D').",
    )
    parser.add_argument(
        "--rnn-filter",
        type=str,
        default=None,
        help="Optional substring filter on RNN run_name.",
    )
    parser.add_argument("--cv-folds", type=int, default=10)
    parser.add_argument("--cv-seed", type=int, default=20260518)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(args.inventory)
    if args.limit_walkers:
        keep = {s.strip().upper() for s in args.limit_walkers.split(",")}
        inv = inv[inv["walker_code"].isin(keep)].reset_index(drop=True)
    if args.rnn_filter:
        inv = inv[inv["run_name"].str.contains(args.rnn_filter)].reset_index(drop=True)
    if inv.empty:
        raise SystemExit("inventory empty after filter")

    gt_cache: dict = {}
    all_summaries = []

    for walker_code in ["L", "D", "O"]:
        sub = inv[inv["walker_code"] == walker_code]
        if sub.empty:
            continue
        if walker_code not in TRANSFORMER_BY_WALKER:
            print(f"[warn] no transformer mapping for walker {walker_code}, skipping")
            continue
        sweep, run_name = TRANSFORMER_BY_WALKER[walker_code]
        t_run_dir = ROOT / sweep / run_name
        if not t_run_dir.exists():
            print(f"[warn] missing transformer run {t_run_dir}, skipping walker {walker_code}")
            continue

        t_cfg = yaml.safe_load((t_run_dir / "run_config.yaml").read_text())
        t_n_layers = int(t_cfg["model_config"]["n_layers"])
        t_hooks = [h for h, _ in transformer_resid_hook_sequence(t_n_layers)]

        print(f"[walker {walker_code}] loading transformer {run_name}")
        transformer_run = collect_transformer(t_run_dir, t_hooks, args.device, gt_cache)
        transformer_label = transformer_run["label"]

        rnn_runs = []
        rnn_labels = []
        sub_sorted = sub.sort_values(["rnn_type", "num_layers", "hidden_size"]).reset_index(drop=True)
        for _, row in sub_sorted.iterrows():
            run_dir = ROOT / row["run_path"]
            if not run_dir.exists():
                run_dir = Path(row["run_path"])
            print(f"[walker {walker_code}] loading RNN {run_dir.name}")
            rnn_runs.append(collect_rnn_run(run_dir, args.device, gt_cache))
            rnn_labels.append(
                f"R-{row['rnn_type']}-L{int(row['num_layers'])}-H{int(row['hidden_size'])}"
            )

        result = cross_arch_walker(
            walker_code,
            rnn_runs,
            rnn_labels,
            transformer_run,
            transformer_label,
            args.out,
            args.cv_folds,
            args.cv_seed,
        )
        all_summaries.append(result["summary"])

        print(f"\n=== walker {walker_code} :: residual-set block stats ===")
        print(result["summary"].to_string(index=False, float_format=lambda z: f"{z:.4f}"))
        # Logits matrix block stats (small enough to print directly)
        L_mat = result["logits_K"]
        arch = np.array([r["arch"] for r in result["logits_rows"]])
        if (arch == "T").any() and (arch == "R").any():
            t_idx = np.where(arch == "T")[0]
            r_idx = np.where(arch == "R")[0]
            ck = L_mat[np.ix_(t_idx, r_idx)]
            print(
                f"=== walker {walker_code} :: logits-vs-logits T×R CKA "
                f"mean={ck.mean():.4f} min={ck.min():.4f} max={ck.max():.4f} (n_pairs={ck.size})"
            )
        print()

    if all_summaries:
        pd.concat(all_summaries, ignore_index=True).to_csv(args.out / "cka_residual_block_summary.csv", index=False)

    print(f"\nWrote outputs under {args.out}")


if __name__ == "__main__":
    main()
