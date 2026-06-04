"""Per-hook R² profiles for the lattice-walk transformers.

Exports ``joint_ols`` (affine subspace R²), the hook list ``HOOK_NAMES_ALL``,
and ``compute_r2_profile_extended``, which loads a run's residual-stream cache
and reports the joint weighted R² of a linear probe at each hook against the 3D
geometric feature and the 4D mean-centered log-probability vector.
"""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

from lattice_walk_repro.analysis.ground_truth import compute_ground_truth
from lattice_walk_repro.analysis.model_loading import find_final_checkpoint, load_model
from lattice_walk_repro.analysis.features import (
    build_features,
    build_state_ids,
    state_mean,
    state_mean_features,
)
from lattice_walk_repro.analysis.lattice_metrics import equiv_weights_disp_len


# Extended hook list including second-layer hooks for 2-layer networks.
# For 1-layer networks the L2 positions are filled with NaN.
HOOK_NAMES_ALL = [
    ("blocks.0.hook_resid_pre",  "resid\npre"),
    ("blocks.0.hook_resid_mid",  "post\nattn\n(L1)"),
    ("blocks.0.hook_resid_post", "post\nMLP\n(L1)"),
    ("blocks.1.hook_resid_mid",  "post\nattn\n(L2)"),
    ("blocks.1.hook_resid_post", "post\nMLP\n(L2)"),
    ("ln_final.hook_normalized", "LN\nfinal"),
]


@torch.no_grad()
def joint_ols(F: torch.Tensor, A: torch.Tensor):
    """Affine fit A ≈ F·B + b, where columns of F are centered features.

    Returns:
        B    [k, d_model]  partial regression coefficients
        b    [d_model]     intercept
        r2   float         joint R² across all output dims
    """
    F = F.double()
    A = A.double()
    ones = torch.ones(F.shape[0], 1, dtype=F.dtype, device=F.device)
    Faug = torch.cat([F, ones], dim=1)
    beta = torch.linalg.pinv(Faug) @ A
    B = beta[:-1]
    b = beta[-1]
    pred = F @ B + b
    A_c = A - A.mean(dim=0, keepdim=True)
    ss_tot = (A_c ** 2).sum().item()
    ss_res = ((A - pred) ** 2).sum().item()
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return B.float(), b.float(), float(r2)


@torch.no_grad()
def compute_r2_profile_extended(run_dir: Path, device: str, gt_cache: dict) -> dict:
    """Joint weighted R² of a linear probe at each hook in ``HOOK_NAMES_ALL``.

    For 1-layer networks the two L2 hook positions are filled with float('nan').
    Returns {"r2_3d": list[float|nan], "r2_4d": list[float|nan]} aligned to
    HOOK_NAMES_ALL.
    """
    cfg = yaml.safe_load(open(run_dir / "run_config.yaml"))
    mc = cfg["model_config"]
    pcfg = cfg["process_config"]
    n_ctx = mc["n_ctx"]
    n_layers = int(mc["n_layers"])
    top = pcfg["top"]
    holes = pcfg.get("holes", []) or []
    intentions = pcfg.get("intentions", None)

    key = (int(top), tuple(tuple(h) for h in holes),
           tuple(tuple(i) for i in (intentions or [(0, 0)])), int(n_ctx))
    if key not in gt_cache:
        gt_cache[key] = compute_ground_truth(top, holes, intentions, n_ctx, device)
    nn_inputs, gt_proj, valid_mask, disp, _n = gt_cache[key]

    ckpt = find_final_checkpoint(run_dir)
    model = load_model(cfg, ckpt, device)

    # Only request hooks that actually exist for this network depth.
    L2_HOOKS = {"blocks.1.hook_resid_mid", "blocks.1.hook_resid_post"}
    hook_tl_names = {
        tl for tl, _ in HOOK_NAMES_ALL
        if tl not in L2_HOOKS or n_layers >= 2
    }
    _, cache = model.run_with_cache(
        nn_inputs.int(),
        names_filter=lambda x: x in hook_tl_names,
    )
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    ctx_len = n_ctx - 1

    feats_dict = build_features(disp, ctx_len)
    F3 = torch.stack([feats_dict["x/t"], feats_dict["y/t"], feats_dict["log(t)"]], dim=1)
    state_ids_full = build_state_ids(disp, ctx_len)

    log_probs_full = gt_proj.reshape(-1, 4)
    finite_mask_full = log_probs_full.isfinite().all(dim=-1) & valid_mask
    log_probs_finite = log_probs_full[finite_mask_full]
    F4 = log_probs_finite - log_probs_finite.mean(dim=-1, keepdim=True)

    w_full = equiv_weights_disp_len(disp)[0].reshape(-1)

    r2_3d, r2_4d = [], []
    for tl_name, _ in HOOK_NAMES_ALL:
        if tl_name not in cache:
            # L2 hook not present for 1-layer network
            r2_3d.append(float("nan"))
            r2_4d.append(float("nan"))
            continue

        A_full = cache[tl_name].reshape(-1, cache[tl_name].shape[-1])

        # 3D: all valid states
        A3 = A_full[valid_mask]
        F3v = F3[valid_mask]
        sids3 = state_ids_full[valid_mask]
        S3, ids3, _, _ = state_mean(A3, sids3, w_full[valid_mask])
        Fs3, _ = state_mean_features(F3v.double(), sids3)
        r2_3d.append(joint_ols(Fs3, S3.double())[2])

        # 4D: states with all four log-probs finite
        A4 = A_full[finite_mask_full]
        sids4 = state_ids_full[finite_mask_full]
        S4, ids4, _, _ = state_mean(A4, sids4, w_full[finite_mask_full])
        Fs4, ids4_f = state_mean_features(F4.double(), sids4)
        r2_4d.append(joint_ols(Fs4, S4.double())[2])

    return {"r2_3d": r2_3d, "r2_4d": r2_4d}
