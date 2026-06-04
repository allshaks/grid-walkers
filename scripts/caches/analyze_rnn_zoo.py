"""Full-sweep RNN representation analysis across the RNN run inventory.

Runs two checks across every RNN run in the inventory:

  A1. Final val/test loss vs Bayes-optimal (excess = loss - 1, since training
      already normalises by the analytic lower bound, see ``scripts/train_model.py``).
  A2. Held-out CV decode/encode R² for the 3D feature
      ``[x/t, y/t, log(t)]`` and for the 3D effective-field target
      q_t = (q_u, q_v, q_uv), at every RNN hook. Decode uses raw per-position
      datapoints + OLS (matches transformer methodology); encode uses state
      means + OLS. For Walker O the blocked channels are regularized using
      per-direction medians computed on-the-fly from the RNN's own logits at
      obstacle-adjacent positions (path (a)).

Per-walker grouping is mandatory: ground-truth features and state IDs are
walker-specific, so within-walker comparisons are the only meaningful
across-run metric. Single point estimate per (L, H, type, walker) cell — the
new sweeps have one seed per cell, so there is no within-cell variance to
report.

Usage:
    uv run python scripts/caches/analyze_rnn_zoo.py \\
        --inventory results/rnn_universality/run_inventory.csv \\
        --out results/rnn_universality/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lattice_walk_repro.analysis.lattice_metrics import (
    equiv_weights_disp_len,
    linear_cka,
)
from lattice_walk_repro.analysis.features import (
    build_features,
    build_state_ids,
    state_mean,
    state_mean_features,
    weighted_state_mean_features,
)
from lattice_walk_repro.analysis.rnn import collect_run, decode_cv_ols
from lattice_walk_repro.analysis.r2 import joint_ols
from lattice_walk_repro.analysis.effective_field import regularized_q


# --------------------------------------------------------------------------
# Direction order used by all walkers (model token ids).
# --------------------------------------------------------------------------
DIR_ORDER = ("L", "R", "D", "U")


def compute_rnn_forbidden_medians(run: dict) -> torch.Tensor:
    """Compute per-direction median centered logit from an RNN run at
    obstacle-adjacent positions (where gt_proj has at least one -inf).

    This is the RNN analogue of the transformer forbidden-logit median that
    ``scripts/caches/compute_walker_o_forbidden_logits.py`` computes.  We use the
    network's own logits (stored in ``run["cache"]["output_layer.hook_logits"]``)
    as the renormalization floor for blocked channels.

    Returns
    -------
    Tensor of shape [4] with per-direction medians in (L, R, D, U) order.
    Falls back to zeros if no obstacle-adjacent positions are found.
    """
    logp_gt = run["gt_proj"].reshape(-1, 4)  # [N*ctx_len, 4]
    valid = run["valid_mask"]                 # [N*ctx_len]

    # Obstacle-adjacent = valid AND at least one -inf in gt
    blocked_any = (~logp_gt.isfinite()).any(dim=-1)
    obstacle_mask = valid & blocked_any       # [N*ctx_len]

    if obstacle_mask.sum() == 0:
        return torch.zeros(4, dtype=torch.float64)

    # RNN logits at obstacle-adjacent positions
    logits_flat = run["cache"]["output_layer.hook_logits"].reshape(-1, 4)
    logits_at_obs = logits_flat[obstacle_mask].double()  # [M, 4]

    # Mean-center per position (gauge fix)
    centered = logits_at_obs - logits_at_obs.mean(dim=-1, keepdim=True)

    # For each direction, only take positions where that direction is blocked
    blocked = (~logp_gt[obstacle_mask].isfinite())  # [M, 4]

    medians = torch.zeros(4, dtype=torch.float64)
    for d in range(4):
        vals = centered[:, d][blocked[:, d]]
        if vals.numel() > 0:
            medians[d] = vals.median()
        # else leave as 0.0 (rare: direction never blocked in this run)
    return medians


HOOK_ORDER_TEMPLATE = [
    "rnn.layer_0.hook_hidden",
    "rnn.layer_1.hook_hidden",
    "rnn.hook_top_hidden",
    "output_layer.hook_logits",
]


def cell_label(num_layers: int, hidden_size: int, rnn_type: str, walker_code: str) -> str:
    return f"{rnn_type[0]}{num_layers}/H{hidden_size}/{walker_code}"


def hooks_present(run: dict) -> list[str]:
    return [h for h in HOOK_ORDER_TEMPLATE if h in run["cache"]]


def prepare_walker_features(run: dict, walker_code: str) -> dict:
    """Per-walker centered features and state IDs, computed once and shared
    across every run with the same (top, holes, intentions, n_ctx).

    For Walkers L and D (no blocked channels), the q_t state means are
    precomputed here and stored in Fq_state / idsq.  For Walker O the blocked
    channels differ per run (medians are run-specific), so Fq_state is left
    as None and must be computed inside compute_run_rows for each run.
    """
    valid_mask = run["valid_mask"]
    disp = run["disp"]
    gt_proj = run["gt_proj"]
    ctx_len = run["ctx_len"]

    state_ids_full = build_state_ids(disp, ctx_len)
    features = build_features(disp, ctx_len)
    F3_full = torch.stack([features["x/t"], features["y/t"], features["log(t)"]], dim=1)
    logp_full = gt_proj.reshape(-1, 4)
    finite_mask = valid_mask & logp_full.isfinite().all(dim=-1)
    F4_full = logp_full[finite_mask]
    F4_full = F4_full - F4_full.mean(dim=-1, keepdim=True)

    w_full = equiv_weights_disp_len(disp)[0].reshape(-1)
    F3_state, ids3 = state_mean_features(F3_full[valid_mask], state_ids_full[valid_mask])
    F3_state_c = F3_state - F3_state.mean(dim=0, keepdim=True)
    F4_state, ids4 = weighted_state_mean_features(
        F4_full, state_ids_full[finite_mask], w_full[finite_mask]
    )
    F4_state_c = F4_state - F4_state.mean(dim=0, keepdim=True)

    # --- q_t features: (q_u, q_v, q_uv) ---
    # For L/D (no blocked channels): use all valid positions; medians are zero.
    # For O: per-run medians required; precomputed Fq_state is None.
    if walker_code != "O":
        # No blocked channels — use valid_mask for q_t too
        zero_medians = torch.zeros(4, dtype=torch.float64)
        Fq_full = regularized_q(logp_full[valid_mask].float(), zero_medians)  # [M, 3]
        Fq_state, idsq = weighted_state_mean_features(
            Fq_full.double(), state_ids_full[valid_mask], w_full[valid_mask]
        )
        Fq_state_c = Fq_state - Fq_state.mean(dim=0, keepdim=True)
    else:
        # Walker O: precomputed q_t not possible — deferred to compute_run_rows
        Fq_state = None
        Fq_state_c = None
        idsq = None

    # Raw per-position features for decode (matches transformer methodology).
    # F3_full is finite at every valid position. F4_full is restricted to
    # finite_mask (excludes obstacle-adjacent positions). Fq_full_LD is the
    # closed-form q_t at every valid position for L/D walkers; for Walker O
    # it is computed per run inside compute_run_rows.
    if walker_code != "O":
        Fq_full_LD = regularized_q(logp_full[valid_mask].float(), zero_medians).double()
    else:
        Fq_full_LD = None

    return {
        "walker_code": walker_code,
        "valid_mask": valid_mask,
        "finite_mask": finite_mask,
        "state_ids_full": state_ids_full,
        "w_full": w_full,
        "F3_full": F3_full,  # raw [N*ctx_len, 3]; use with valid_mask
        "F4_full": F4_full,  # raw [n_finite, 4], already centered
        "Fq_full_LD": Fq_full_LD,  # raw [n_valid, 3] for L/D; None for O
        "F3_state": F3_state,
        "F3_state_c": F3_state_c,
        "ids3": ids3,
        "F4_state": F4_state,
        "F4_state_c": F4_state_c,
        "ids4": ids4,
        "Fq_state": Fq_state,
        "Fq_state_c": Fq_state_c,
        "idsq": idsq,
    }


def compute_run_rows(run: dict, run_meta: dict, walker_features: dict, cv_folds: int, cv_seed: int):
    """Decode R², subspace R², and CKA per hook for one run.

    In addition to the 3D geometric target (z_t) and legacy 4D log-prob target,
    this now computes decode/encode R² for the 3D effective-field target q_t.
    For Walker O, per-direction medians are computed on-the-fly from this run's
    own logits at obstacle-adjacent positions.
    """
    rows = []
    valid_mask = walker_features["valid_mask"]
    finite_mask = walker_features["finite_mask"]
    state_ids_full = walker_features["state_ids_full"]
    w_full = walker_features["w_full"]
    F3_full = walker_features["F3_full"]
    F4_full = walker_features["F4_full"]
    F3_state = walker_features["F3_state"]
    F3_state_c = walker_features["F3_state_c"]
    ids3 = walker_features["ids3"]
    F4_state = walker_features["F4_state"]
    F4_state_c = walker_features["F4_state_c"]
    ids4 = walker_features["ids4"]
    walker_code = walker_features["walker_code"]

    # --- Prepare q_t targets (run-specific for Walker O) ---
    Fq_state = walker_features["Fq_state"]
    Fq_state_c = walker_features["Fq_state_c"]
    idsq = walker_features["idsq"]
    Fq_full = walker_features["Fq_full_LD"]  # None for Walker O, set below

    if walker_code == "O":
        # Compute per-direction medians from this run's own logits, then
        # regularize the full gt_proj (including obstacle-adjacent positions).
        rnn_medians = compute_rnn_forbidden_medians(run)  # [4]
        logp_full = run["gt_proj"].reshape(-1, 4)
        # Use all valid positions where not all 4 channels are blocked
        n_blocked = (~logp_full.isfinite()).sum(dim=-1)
        q_mask = valid_mask & (n_blocked < 4)
        Fq_full = regularized_q(logp_full[q_mask].float(), rnn_medians).double()  # [M, 3]
        Fq_state, idsq = weighted_state_mean_features(
            Fq_full, state_ids_full[q_mask], w_full[q_mask]
        )
        Fq_state_c = Fq_state - Fq_state.mean(dim=0, keepdim=True)
    else:
        # For L/D: q_mask is identical to valid_mask (no blocked channels)
        q_mask = valid_mask

    for hook in hooks_present(run):
        A = run["cache"][hook]
        A_flat = A.reshape(-1, A.shape[-1])

        # State means for encode direction and subspace/CKA diagnostics.
        S3, sids3, _, _ = state_mean(A_flat[valid_mask], state_ids_full[valid_mask], w_full[valid_mask])
        if not torch.equal(sids3, ids3):
            raise RuntimeError(f"state id mismatch for {run_meta['cell_label']} {hook} (3D)")
        _, _, subspace_r2_3d = joint_ols(F3_state_c, S3)
        # Decode: raw per-position datapoints + OLS (matches transformer).
        decode_r2_3d = decode_cv_ols(A_flat[valid_mask], F3_full[valid_mask], cv_folds, cv_seed)
        # Encode: state means + OLS (3D source, 161 train classes per fold => well-conditioned).
        encode_r2_3d = decode_cv_ols(F3_state, S3, cv_folds, cv_seed)
        cka_3d = linear_cka(S3, F3_state, center=True)

        S4, sids4, _, _ = state_mean(A_flat[finite_mask], state_ids_full[finite_mask], w_full[finite_mask])
        if not torch.equal(sids4, ids4):
            raise RuntimeError(f"state id mismatch for {run_meta['cell_label']} {hook} (4D)")
        _, _, subspace_r2_4d = joint_ols(F4_state_c, S4)
        decode_r2_4d = decode_cv_ols(A_flat[finite_mask], F4_full, cv_folds, cv_seed)
        encode_r2_4d = decode_cv_ols(F4_state, S4, cv_folds, cv_seed)
        cka_4d = linear_cka(S4, F4_state, center=True)

        # --- q_t effective-field target ---
        Sq, sidsq, _, _ = state_mean(
            A_flat[q_mask], state_ids_full[q_mask], w_full[q_mask]
        )
        if not torch.equal(sidsq, idsq):
            raise RuntimeError(f"state id mismatch for {run_meta['cell_label']} {hook} (q_t)")
        decode_r2_q = decode_cv_ols(A_flat[q_mask], Fq_full.float(), cv_folds, cv_seed)
        encode_r2_q = decode_cv_ols(Fq_state.float(), Sq, cv_folds, cv_seed)

        rows.append(
            {
                **run_meta,
                "hook": hook,
                "hook_label": hook.replace("rnn.", "").replace("output_layer.", ""),
                "n_state_classes_3d": int(S3.shape[0]),
                "n_state_classes_4d": int(S4.shape[0]),
                "n_state_classes_q": int(Sq.shape[0]),
                "subspace_r2_3d_feature_to_activation": subspace_r2_3d,
                "decode_r2_3d_activation_to_feature_cv": decode_r2_3d,
                "encode_r2_3d_feature_to_activation_cv": encode_r2_3d,
                "cka_3d": cka_3d,
                "subspace_r2_4d_logprob_to_activation": subspace_r2_4d,
                "decode_r2_4d_activation_to_logprob_cv": decode_r2_4d,
                "encode_r2_4d_logprob_to_activation_cv": encode_r2_4d,
                "cka_4d": cka_4d,
                "decode_r2_3d_activation_to_q_cv": decode_r2_q,
                "encode_r2_3d_q_to_activation_cv": encode_r2_q,
            }
        )
    return rows


def load_inventory(inventory_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(inventory_csv)
    expected = {
        "run_path",
        "num_layers",
        "hidden_size",
        "rnn_type",
        "walker_code",
        "final_val_loss",
        "final_test_loss",
    }
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"inventory missing columns: {missing}")
    return df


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
        default=ROOT / "results/rnn_universality/",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cv-folds", type=int, default=10)
    parser.add_argument("--cv-seed", type=int, default=20260518)
    parser.add_argument(
        "--limit-walkers",
        type=str,
        default=None,
        help="Comma-separated subset of walker codes (e.g. 'L,D').",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    inv = load_inventory(args.inventory)
    if args.limit_walkers:
        keep = {s.strip().upper() for s in args.limit_walkers.split(",")}
        inv = inv[inv["walker_code"].isin(keep)].reset_index(drop=True)
    if inv.empty:
        raise SystemExit("inventory empty after filter")

    inv_sorted = inv.sort_values(
        ["walker_code", "rnn_type", "num_layers", "hidden_size"]
    ).reset_index(drop=True)

    gt_cache: dict = {}
    walker_features_cache: dict = {}
    rep_rows = []
    loss_rows = []

    for _, inv_row in inv_sorted.iterrows():
        run_dir = ROOT / inv_row["run_path"]
        if not run_dir.exists():
            run_dir = Path(inv_row["run_path"])
        print(f"[load] {inv_row['walker_code']} {inv_row['rnn_type']} L{inv_row['num_layers']} H{inv_row['hidden_size']} :: {run_dir.name}")
        run = collect_run(run_dir, args.device, gt_cache)

        walker_code = inv_row["walker_code"]
        if walker_code not in walker_features_cache:
            walker_features_cache[walker_code] = prepare_walker_features(run, walker_code)

        cell_lbl = cell_label(
            int(inv_row["num_layers"]),
            int(inv_row["hidden_size"]),
            str(inv_row["rnn_type"]),
            walker_code,
        )
        run_meta = {
            "sweep_dir": inv_row["sweep_dir"],
            "run_name": inv_row["run_name"],
            "num_layers": int(inv_row["num_layers"]),
            "hidden_size": int(inv_row["hidden_size"]),
            "rnn_type": str(inv_row["rnn_type"]),
            "walker_code": walker_code,
            "cell_label": cell_lbl,
        }

        rows = compute_run_rows(
            run,
            run_meta,
            walker_features_cache[walker_code],
            args.cv_folds,
            args.cv_seed,
        )
        rep_rows.extend(rows)

        loss_rows.append(
            {
                **run_meta,
                "final_val_loss": float(inv_row["final_val_loss"]),
                "final_test_loss": float(inv_row["final_test_loss"]),
                "excess_val_loss": float(inv_row["final_val_loss"]) - 1.0,
                "excess_test_loss": float(inv_row["final_test_loss"]) - 1.0
                if not pd.isna(inv_row["final_test_loss"])
                else float("nan"),
            }
        )

    rep_df = pd.DataFrame(rep_rows)
    rep_df.to_csv(args.out / "rnn_zoo_representation.csv", index=False)

    loss_df = pd.DataFrame(loss_rows)
    loss_df.to_csv(args.out / "rnn_zoo_losses.csv", index=False)

    print(f"\nWrote outputs under {args.out}")


if __name__ == "__main__":
    main()
