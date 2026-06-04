"""Universality numbers across V1/V2/V3 lattice-walk transformers.

For each selected run (default: V1×3 + V2×3 + V3-1L×4 + V3-2L×2) we compute
state-mean activations at the **post-attention** hook (`blocks.0.hook_resid_mid`) and
the **post-MLP** hook (`blocks.0.hook_resid_post`), then:

  (1) M×M state-mean linear CKA matrix per hook. All pairs use the same global
      support intersection — i.e., walks valid in all 12 runs. CKA on
      state-means is unweighted: averaging within state already collapses the
      sample-level weight distribution.

  (2) 4×4 group-averaged CKA matrix per hook over groups
      {V1, V2, V3-1L, V3-2L} — paper-headline summary of (1).

  (3) Joint OLS partial-coefficient analysis per (run, hook): fit
      `A_c ≈ F · B` with `F = [x/t, y/t, log t]`, report subspace R²,
      pairwise angles between rows of B, and feature-axis non-leakage R²s.
      `T-t` is included as a robustness column but is essentially redundant
      with `log t` at ctx_len=8.

  (4) Diagnostics: within_state_var_frac per (run, hook), row-shuffle null
      CKA per hook.

Outputs CSVs only — see scripts/figures/fig_universality.py for figures.

Usage:
    python scripts/caches/universality_cka.py --device cuda \\
        --out results/universality/

Outputs (under --out):
    cka_state_<hook_short>.{csv}           # run-by-run matrix per hook
    cka_group_<hook_short>.{csv}           # 4×4 variant-group averages
    per_run_<hook_short>.csv               # 12 rows: subspace R², angles, leakage
    summary.csv                            # run metadata + diagnostics
    row_shuffle_null.csv                   # null sanity check
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

_repo_root = Path(__file__).resolve().parents[2]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from lattice_walk_repro.analysis.lattice_metrics import (
    equiv_weights_disp_len,
    linear_cka,
)
from lattice_walk_repro.analysis.features import (
    build_features,
    build_state_ids,
    state_mean,
)
from lattice_walk_repro.analysis.ground_truth import compute_ground_truth
from lattice_walk_repro.analysis.r2 import joint_ols
from lattice_walk_repro.analysis.model_loading import (
    find_final_checkpoint,
    load_model,
    variant_label,
)
from scripts._shared.run_selections import (
    PAPER_UNIVERSALITY_RUN_TABLE,
    load_run_specs_csv,
    parse_d_heads,
    resolve_run_dir,
    specs_for_preset,
)


# Backwards-compatible module-level name for notebooks/imports that still use
# the original hard-coded paper selection directly.
RUN_TABLE = PAPER_UNIVERSALITY_RUN_TABLE

GROUP_ORDER = ["V1", "V2", "V3-1L", "V3-2L"]

# Same TL hook names for both 1L and 2L runs (Sasha confirmed). Short names
# are what the paper text will use; full TL names are mentioned in captions.
HOOKS = {
    "pre_mlp":  "blocks.0.hook_resid_mid",   # post-attention universality target
    "post_mlp": "blocks.0.hook_resid_post",  # post-MLP contrast
}


# --------------------------------------------------------------------------- #
# Activation collection
# --------------------------------------------------------------------------- #

@torch.no_grad()
def collect_run(run_dir: Path, device: str, gt_cache: dict):
    """Load a run's final checkpoint, run forward pass, return activations and
    metadata. Cached per (top, holes, intentions, n_ctx) on the gt side.

    Returns dict with activations at each hook in HOOKS plus metadata.
    """
    cfg = yaml.safe_load(open(run_dir / "run_config.yaml"))
    mc = cfg["model_config"]
    pcfg = cfg["process_config"]
    n_ctx = mc["n_ctx"]
    n_layers = mc["n_layers"]
    d_model = mc["d_model"]
    d_head = mc["d_head"]
    n_heads = mc["n_heads"]
    top = pcfg["top"]
    holes = pcfg.get("holes", []) or []
    intentions = pcfg.get("intentions", None)
    raw_variant = variant_label(holes, intentions)

    holes_t = tuple(tuple(h) for h in holes)
    intentions_t = tuple(tuple(i) for i in (intentions or [(0, 0)]))
    key = (int(top), holes_t, intentions_t, int(n_ctx))
    if key not in gt_cache:
        gt_cache[key] = compute_ground_truth(top, holes, intentions, n_ctx, device)
    nn_inputs, _gt_proj, valid_mask, disp, _n_support = gt_cache[key]

    ckpt = find_final_checkpoint(run_dir)
    model = load_model(cfg, ckpt, device)
    hook_set = set(HOOKS.values())
    _, cache = model.run_with_cache(
        nn_inputs.int(),
        names_filter=lambda x: x in hook_set,
    )
    A_by_hook = {k: cache[v].reshape(-1, d_model).cpu() for k, v in HOOKS.items()}

    del model, cache
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "raw_variant": raw_variant,            # V1 / V2 / V3 (no layer info)
        "n_layers": n_layers,
        "n_heads": n_heads,
        "d_head": d_head,
        "d_model": d_model,
        "n_ctx": n_ctx,
        "top": top,
        "disp": disp.cpu(),                   # [N, ctx_len, 2]
        "valid_mask": valid_mask.cpu(),       # [N*ctx_len]
        "A": A_by_hook,                        # dict[hook_short -> [N*ctx_len, d_model]]
    }


# --------------------------------------------------------------------------- #
# State-mean and feature construction
# --------------------------------------------------------------------------- #


def within_state_var_frac(A: torch.Tensor, S: torch.Tensor, state_ids: torch.Tensor,
                          unique_ids: torch.Tensor) -> float:
    """Fraction of total activation variance that is within-state.

    var_total = mean‖a − ā_global‖²
    var_between = (Σ_s n_s ‖S_s − ā_global‖²) / N
    var_within = var_total − var_between
    Returns var_within / var_total.
    """
    A = A.double()
    S = S.double()
    a_global = A.mean(dim=0, keepdim=True)
    var_total = ((A - a_global) ** 2).sum().item() / A.shape[0]

    # map each sample's state_id -> row of S
    inv = torch.searchsorted(unique_ids, state_ids)
    counts = torch.zeros(unique_ids.shape[0], dtype=torch.float64)
    counts.index_add_(0, inv, torch.ones_like(state_ids, dtype=torch.float64))
    diff = S - a_global
    sq = (diff ** 2).sum(dim=1)
    var_between = (counts * sq).sum().item() / A.shape[0]

    var_within = max(var_total - var_between, 0.0)
    return float(var_within / max(var_total, 1e-12))


# --------------------------------------------------------------------------- #
# Joint OLS partial-coefficient analysis
# --------------------------------------------------------------------------- #


def feature_axis_angles(B: torch.Tensor) -> dict:
    """B [k, d_model]. Returns pairwise angles (degrees) between rows."""
    Bn = B / B.norm(dim=1, keepdim=True).clamp_min(1e-12)
    cos = (Bn @ Bn.T).clamp(-1.0, 1.0)
    deg = torch.rad2deg(torch.acos(cos))
    return {
        "theta_xy":      float(deg[0, 1].item()),
        "theta_x_logt":  float(deg[0, 2].item()),
        "theta_y_logt":  float(deg[1, 2].item()),
    }


def feature_axis_leakage(A: torch.Tensor, F: torch.Tensor, B: torch.Tensor,
                         feat_names: list) -> dict:
    """For each (feature, axis) pair with feature ≠ axis: project A_c onto unit
    vector b_axis / ‖b_axis‖, then compute R² of regressing the projection on
    the *other* feature.

    A:    [n, d_model] state-mean activations (raw, not centered)
    F:    [n, k] features (already centered)
    B:    [k, d_model] partial coefs
    feat_names: ['x/t', 'y/t', 'log(t)']
    Returns dict like {'leak_x_to_y': ...,  'leak_x_to_logt': ...}.
    """
    A = A.double()
    F = F.double()
    B = B.double()
    A_c = A - A.mean(dim=0, keepdim=True)

    Bn = B / B.norm(dim=1, keepdim=True).clamp_min(1e-12)  # [k, d]
    proj = A_c @ Bn.T  # [n, k] -- projection of centered activation onto each axis
    # Drop column means (rounding); proj should already be ~zero-mean
    proj = proj - proj.mean(dim=0, keepdim=True)

    # 1-D R² between vectors a and b (both already centered)
    def r2(a, b):
        a_var = (a ** 2).sum()
        b_var = (b ** 2).sum()
        cov = (a * b).sum()
        if a_var <= 0 or b_var <= 0:
            return 0.0
        return float((cov ** 2) / (a_var * b_var + 1e-12))

    short = {"x/t": "x", "y/t": "y", "log(t)": "logt"}
    out = {}
    for fi, fn in enumerate(feat_names):
        for ai, an in enumerate(feat_names):
            if fi == ai:
                continue
            key = f"leak_{short[fn]}_to_{short[an]}"
            out[key] = r2(F[:, fi], proj[:, ai])
    return out


@torch.no_grad()
def state_class_folds(state_ids: torch.Tensor, n_folds: int, seed: int) -> list[torch.Tensor]:
    """Deterministic folds over whole state classes.

    At this point each row is already a state mean for one `(x, y, t)` class,
    so splitting rows is equivalent to holding out whole classes of walks.
    """
    n = state_ids.numel()
    n_folds = max(2, min(int(n_folds), n))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    return [torch.from_numpy(idx.astype(np.int64)) for idx in np.array_split(perm, n_folds) if len(idx)]


def _r2_from_sums(ss_res: float, ss_tot: float) -> float:
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


@torch.no_grad()
def state_class_cv_ols(
    F: torch.Tensor,
    A: torch.Tensor,
    state_ids: torch.Tensor,
    n_folds: int = 10,
    seed: int = 0,
) -> float:
    """Cross-validated multi-output R² with held-out state classes."""
    F = F.double()
    A = A.double()
    folds = state_class_folds(state_ids, n_folds, seed)
    all_idx = torch.arange(A.shape[0])
    ss_res = 0.0
    ss_tot = 0.0
    for test_idx in folds:
        train_mask = torch.ones(A.shape[0], dtype=torch.bool)
        train_mask[test_idx] = False
        train_idx = all_idx[train_mask]

        F_train = F[train_idx]
        A_train = A[train_idx]
        F_mean = F_train.mean(dim=0, keepdim=True)
        F_train_c = F_train - F_mean
        B, b, _ = joint_ols(F_train_c, A_train)

        F_test_c = F[test_idx] - F_mean
        A_test = A[test_idx]
        pred = F_test_c @ B.double() + b.double()
        baseline = A_train.mean(dim=0, keepdim=True)
        ss_res += ((A_test - pred) ** 2).sum().item()
        ss_tot += ((A_test - baseline) ** 2).sum().item()
    return _r2_from_sums(ss_res, ss_tot)


@torch.no_grad()
def state_class_cv_feature_axis_leakage(
    A: torch.Tensor,
    F: torch.Tensor,
    state_ids: torch.Tensor,
    feat_names: list[str],
    n_folds: int = 10,
    seed: int = 0,
) -> dict:
    """Held-out leakage using axes fitted only on training state classes."""
    F = F.double()
    A = A.double()
    folds = state_class_folds(state_ids, n_folds, seed)
    all_idx = torch.arange(A.shape[0])
    short = {"x/t": "x", "y/t": "y", "log(t)": "logt"}
    pieces: dict[tuple[int, int], list[tuple[torch.Tensor, torch.Tensor]]] = {}

    for test_idx in folds:
        train_mask = torch.ones(A.shape[0], dtype=torch.bool)
        train_mask[test_idx] = False
        train_idx = all_idx[train_mask]

        F_train = F[train_idx]
        A_train = A[train_idx]
        F_mean = F_train.mean(dim=0, keepdim=True)
        A_mean = A_train.mean(dim=0, keepdim=True)
        F_train_c = F_train - F_mean
        B, _b, _r2 = joint_ols(F_train_c, A_train)
        B = B.double()
        Bn = B / B.norm(dim=1, keepdim=True).clamp_min(1e-12)

        F_test_c = F[test_idx] - F_mean
        A_test_c = A[test_idx] - A_mean
        proj = A_test_c @ Bn.T
        for fi in range(len(feat_names)):
            for ai in range(len(feat_names)):
                if fi == ai:
                    continue
                pieces.setdefault((fi, ai), []).append((F_test_c[:, fi], proj[:, ai]))

    def r2(a: torch.Tensor, b: torch.Tensor) -> float:
        a = a - a.mean()
        b = b - b.mean()
        a_var = (a ** 2).sum()
        b_var = (b ** 2).sum()
        if a_var <= 0 or b_var <= 0:
            return 0.0
        return float(((a * b).sum() ** 2) / (a_var * b_var + 1e-12))

    out = {}
    for (fi, ai), fold_pieces in pieces.items():
        feature_vals = torch.cat([p[0] for p in fold_pieces])
        projection_vals = torch.cat([p[1] for p in fold_pieces])
        key = f"leak_{short[feat_names[fi]]}_to_{short[feat_names[ai]]}_state_cv{n_folds}"
        out[key] = r2(feature_vals, projection_vals)
    return out


# --------------------------------------------------------------------------- #
# CKA matrices and plots
# --------------------------------------------------------------------------- #

@torch.no_grad()
def pairwise_cka_matrix(state_means: list, weights_per_state: list = None):
    """Returns M×M symmetric CKA matrix.

    state_means:        list of M tensors [n_states, d_model_i]
    weights_per_state:  optional list of M tensors [n_states]; if given, uses
                        per-pair averaged weights for the weighted CKA.
                        We use a single shared weight vector (sample-count by
                        state, identical across runs) — but the equiv-class
                        weights *are* identical across runs because they only
                        depend on (dx, dy, t), so we can pass any of them.
    """
    M = len(state_means)
    K = np.zeros((M, M))
    for i in range(M):
        K[i, i] = 1.0
        for j in range(i + 1, M):
            w = weights_per_state[i] if weights_per_state is not None else None
            v = linear_cka(state_means[i], state_means[j],
                           center=True, weights=w)
            K[i, j] = v
            K[j, i] = v
    return K


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="results/universality")
    p.add_argument("--repo_root", default=str(_repo_root))
    p.add_argument("--run-preset", default="adamw-nowd", choices=["paper", "adamw-nowd"],
                   help="Named run selection to analyze. Use paper to reproduce the legacy pre-AdamW table.")
    p.add_argument("--run-table", default=None,
                   help="Optional CSV with columns: sweep,run_name,group,label. Overrides --run-preset.")
    p.add_argument("--selected-runs-root", default="data/selected_runs",
                   help="Base directory used when CSV/preset sweep entries are not repo-relative paths.")
    p.add_argument("--adamw-d-heads", default="8,16,32,64,128",
                   help="Comma-separated d_head values for --run-preset adamw-nowd.")
    p.add_argument("--state-cv-folds", type=int, default=10,
                   help="Number of held-out state-class folds for feature-fit diagnostics.")
    p.add_argument("--state-cv-seed", type=int, default=0,
                   help="Seed for deterministic state-class fold assignment.")
    args = p.parse_args()

    repo = Path(args.repo_root).resolve()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = repo / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    d_heads = parse_d_heads(args.adamw_d_heads)
    run_table = (
        load_run_specs_csv(args.run_table)
        if args.run_table
        else specs_for_preset("universality", args.run_preset, d_heads)
    )

    # 1. Load all selected runs (collect activations on the full enumerated walk set)
    runs = []
    gt_cache = {}
    expected_raw = {"V1": "V1", "V2": "V2", "V3-1L": "V3", "V3-2L": "V3"}
    print(f"[selection] {len(run_table)} runs from {args.run_table or args.run_preset}")
    for sweep, sub, group_key, pretty_label in run_table:
        if group_key not in expected_raw:
            raise ValueError(f"unsupported group {group_key!r} for {pretty_label}")
        run_dir = resolve_run_dir(repo, args.selected_runs_root, sweep, sub)
        print(f"[load] {pretty_label}  ({sweep}/{sub})")
        info = collect_run(run_dir, args.device, gt_cache)
        assert info["raw_variant"] == expected_raw[group_key], (
            f"variant mismatch at {run_dir}: got {info['raw_variant']}, "
            f"expected {expected_raw[group_key]} (group {group_key})")
        # Group sanity for V3-1L/V3-2L
        if group_key == "V3-1L":
            assert info["n_layers"] == 1
        if group_key == "V3-2L":
            assert info["n_layers"] == 2
        info["run_dir"] = str(run_dir)
        info["group"] = group_key
        info["pretty_label"] = pretty_label
        runs.append(info)

    # Sanity: all runs share the same n_ctx and the same walk enumeration
    n_ctx = runs[0]["n_ctx"]
    ctx_len = n_ctx - 1
    N_walks = runs[0]["disp"].shape[0]
    for r in runs:
        assert r["n_ctx"] == n_ctx
        assert r["disp"].shape[0] == N_walks
        assert torch.equal(r["disp"], runs[0]["disp"])  # same walk enumeration

    # 2. Global support intersection across all selected runs
    global_mask = runs[0]["valid_mask"].clone()
    for r in runs[1:]:
        global_mask = global_mask & r["valid_mask"]
    n_kept = int(global_mask.sum().item())
    print(f"[intersect] {n_kept} / {global_mask.numel()} (walk, position) pairs valid in all selected runs")

    # 3. Build features (same for all runs since walks are identical) and state IDs
    disp = runs[0]["disp"]
    feats_all = build_features(disp, ctx_len)
    feat_names = ["x/t", "y/t", "log(t)"]
    F_full = torch.stack([feats_all[k] for k in feat_names], dim=1)  # [N*ctx_len, 3]
    F_with_T = torch.stack([feats_all[k] for k in feat_names + ["T-t"]], dim=1)
    state_ids_full = build_state_ids(disp, ctx_len)

    # Apply global mask
    F = F_full[global_mask]
    F4 = F_with_T[global_mask]
    state_ids = state_ids_full[global_mask]

    # Equiv-class weights (identical across runs since they only depend on disp)
    w2d, _, _ = equiv_weights_disp_len(disp.to(disp.device))
    w_full = w2d.reshape(-1)
    w = w_full[global_mask]

    # 4. Per-run state-means at each hook
    print("[state-mean] computing")
    per_run_state = []
    for r in runs:
        S_by_hook = {}
        wsv_by_hook = {}
        ids_ref = None
        for hk in HOOKS.keys():
            A_g = r["A"][hk][global_mask]
            S, ids, _sw, _cnt = state_mean(A_g, state_ids, w)
            if ids_ref is None:
                ids_ref = ids
            else:
                assert torch.equal(ids, ids_ref)
            S_by_hook[hk] = S
            wsv_by_hook[hk] = within_state_var_frac(A_g, S, state_ids, ids)
        per_run_state.append({"S": S_by_hook, "wsv": wsv_by_hook, "state_ids": ids_ref})
    n_states = next(iter(per_run_state[0]["S"].values())).shape[0]
    print(f"[state-mean] n_states = {n_states}")

    pretty_labels = [r["pretty_label"] for r in runs]
    groups = [r["group"] for r in runs]

    # 5. Run-by-run unweighted state-mean CKA per hook
    cka_matrices = {}
    for hk in HOOKS.keys():
        S_list = [pr["S"][hk] for pr in per_run_state]
        K = pairwise_cka_matrix(S_list, weights_per_state=None)
        cka_matrices[hk] = K
        df = pd.DataFrame(K, index=pretty_labels, columns=pretty_labels)
        df.to_csv(out_dir / f"cka_state_{hk}.csv")
        off = K[~np.eye(len(K), dtype=bool)]
        off_summary = "n/a" if off.size == 0 else f"{off.min():.3f} / {off.max():.3f}"
        print(f"[cka {hk}] diag mean={K.diagonal().mean():.4f}  "
              f"off-diag min/max = {off_summary}")

    # 6. 4×4 group-averaged CKA per hook
    for hk, K in cka_matrices.items():
        G = np.zeros((len(GROUP_ORDER), len(GROUP_ORDER)))
        for i, gi in enumerate(GROUP_ORDER):
            rows_i = [k for k, g in enumerate(groups) if g == gi]
            for j, gj in enumerate(GROUP_ORDER):
                cols_j = [k for k, g in enumerate(groups) if g == gj]
                vals = []
                for ri in rows_i:
                    for cj in cols_j:
                        if ri == cj and gi == gj:
                            continue   # exclude self-pairs from within-group mean
                        vals.append(K[ri, cj])
                G[i, j] = float(np.mean(vals)) if vals else float("nan")
        pd.DataFrame(G, index=GROUP_ORDER, columns=GROUP_ORDER).to_csv(
            out_dir / f"cka_group_{hk}.csv")

    # 7. Joint OLS analysis per (run, hook) on state means
    print("[joint-ols] computing per-(run,hook)")
    feat_state = state_mean(F, state_ids, torch.ones_like(w))[0]    # [n_states, 3]
    feat4_state = state_mean(F4, state_ids, torch.ones_like(w))[0]  # [n_states, 4]
    feat_state_c = feat_state - feat_state.mean(dim=0, keepdim=True)
    feat4_state_c = feat4_state - feat4_state.mean(dim=0, keepdim=True)

    for hk in HOOKS.keys():
        rows = []
        for r, pr in zip(runs, per_run_state):
            S = pr["S"][hk]
            B3, _, r2_3 = joint_ols(feat_state_c, S)
            _, _, r2_4 = joint_ols(feat4_state_c, S)
            angles = feature_axis_angles(B3)
            leakage = feature_axis_leakage(S, feat_state_c, B3, feat_names)
            row = {
                "label": r["pretty_label"],
                "group": r["group"],
                "n_layers": r["n_layers"],
                "n_heads": r["n_heads"],
                "d_head": r["d_head"],
                "d_model": r["d_model"],
                "r2_subspace": r2_3,
                "r2_subspace_with_Tt": r2_4,   # robustness column
                **angles,
                **leakage,
                f"r2_subspace_state_cv{args.state_cv_folds}": state_class_cv_ols(
                    feat_state,
                    S,
                    pr["state_ids"],
                    n_folds=args.state_cv_folds,
                    seed=args.state_cv_seed,
                ),
                f"r2_subspace_with_Tt_state_cv{args.state_cv_folds}": state_class_cv_ols(
                    feat4_state,
                    S,
                    pr["state_ids"],
                    n_folds=args.state_cv_folds,
                    seed=args.state_cv_seed,
                ),
                **state_class_cv_feature_axis_leakage(
                    S,
                    feat_state,
                    pr["state_ids"],
                    feat_names,
                    n_folds=args.state_cv_folds,
                    seed=args.state_cv_seed,
                ),
                "within_state_var_frac": pr["wsv"][hk],
            }
            rows.append(row)
        pd.DataFrame(rows).to_csv(out_dir / f"per_run_{hk}.csv", index=False)
        print(f"[joint-ols {hk}] saved")

    # 8. Row-shuffle null (one number per hook): cross-group pair
    rng = np.random.default_rng(0)
    perm = torch.from_numpy(rng.permutation(n_states))
    null_rows = []
    if "V1" in groups and "V3-1L" in groups:
        v1_idx = next(i for i, g in enumerate(groups) if g == "V1")
        v3_idx = next(i for i, g in enumerate(groups) if g == "V3-1L")
        for hk in HOOKS.keys():
            S0 = per_run_state[v1_idx]["S"][hk]
            S1 = per_run_state[v3_idx]["S"][hk]
            null = linear_cka(S0, S1[perm], center=True, weights=None)
            actual = linear_cka(S0, S1, center=True, weights=None)
            null_rows.append({"hook": hk,
                              "actual_v1_v3_1l_pair": actual,
                              "row_shuffle_null": null})
    pd.DataFrame(null_rows).to_csv(out_dir / "row_shuffle_null.csv", index=False)

    # 9. Summary CSV
    summary_rows = []
    for r, pr in zip(runs, per_run_state):
        row = {
            "label": r["pretty_label"],
            "group": r["group"],
            "n_layers": r["n_layers"],
            "n_heads": r["n_heads"],
            "d_head": r["d_head"],
            "d_model": r["d_model"],
            "n_ctx": r["n_ctx"],
            "run_dir": r["run_dir"],
        }
        for hk in HOOKS.keys():
            row[f"wsv_{hk}"] = pr["wsv"][hk]
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(out_dir / "summary.csv", index=False)
    print(f"[done] outputs in {out_dir}")


if __name__ == "__main__":
    main()
