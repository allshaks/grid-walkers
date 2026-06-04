"""Geometry helpers for the RNN-vs-transformer comparison figure.

Per-hook state-mean activations + 3D PCA with sign alignment against a
reference cloud, used to build the side-by-side 3D PCA panels.
"""

from __future__ import annotations

import numpy as np
import torch

from lattice_walk_repro.analysis.lattice_metrics import equiv_weights_disp_len
from lattice_walk_repro.analysis.features import build_state_ids, state_mean


def pca_3d(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, vh = np.linalg.svd(Xc, full_matrices=False)
    coords = Xc @ vh[:3].T
    denom = float(np.sum(s**2))
    explained = (s[:3] ** 2 / denom) if denom > 0 else np.zeros(3)
    return coords, explained


def align_pca_signs_to_reference(panel: dict, reference: dict) -> np.ndarray | None:
    """Flip PCA score signs so matching states face the same way as reference.

    PCA axes have arbitrary signs. For visualization grids, a panel can look
    artificially different from an analogous panel just because PC3, say, was
    returned with the opposite sign. This keeps the PCA basis and variance
    unchanged, and only reflects displayed score coordinates by +/-1.
    """
    if "ids" not in panel or "ids" not in reference:
        return None

    panel_ids = np.asarray(panel["ids"])
    ref_ids = np.asarray(reference["ids"])
    common = np.intersect1d(panel_ids, ref_ids)
    if common.size < 3:
        return None

    panel_pos = {int(v): i for i, v in enumerate(panel_ids)}
    ref_pos = {int(v): i for i, v in enumerate(ref_ids)}
    panel_rows = np.array([panel_pos[int(v)] for v in common], dtype=int)
    ref_rows = np.array([ref_pos[int(v)] for v in common], dtype=int)

    panel_match = panel["coords"][panel_rows]
    ref_match = reference["coords"][ref_rows]
    panel_centered = panel_match - panel_match.mean(axis=0, keepdims=True)
    ref_centered = ref_match - ref_match.mean(axis=0, keepdims=True)

    signs = np.ones(3, dtype=float)
    for axis in range(3):
        if float(np.dot(panel_centered[:, axis], ref_centered[:, axis])) < 0.0:
            signs[axis] = -1.0

    panel["coords"] = panel["coords"] * signs
    panel["pca_signs"] = signs
    return signs


def collect_state_means(run: dict, hook_pairs: list[tuple[str, str]]) -> list[dict]:
    """Compute state-mean activations for every hook present in the run."""
    disp = run["disp"]
    ctx_len = run["ctx_len"]
    valid_mask = run["valid_mask"]
    state_ids = build_state_ids(disp, ctx_len)
    weights = equiv_weights_disp_len(disp)[0].reshape(-1)

    # Meta features for colouring: t (context position).
    N = disp.shape[0]
    pos = torch.arange(ctx_len, dtype=torch.long).unsqueeze(0).expand(N, -1).reshape(-1) + 1
    pos_state, ids_pos = _state_mean_int(pos[valid_mask], state_ids[valid_mask])

    out = []
    for hook_name, hook_short in hook_pairs:
        A = run["cache"].get(hook_name)
        if A is None:
            continue
        A_flat = A.reshape(-1, A.shape[-1])
        S, ids, _, _ = state_mean(A_flat[valid_mask], state_ids[valid_mask], weights[valid_mask])
        if not torch.equal(ids, ids_pos):
            raise RuntimeError(f"state id mismatch on {hook_name}")
        coords, explained = pca_3d(S.numpy())
        out.append(
            {
                "hook_name": hook_name,
                "hook_short": hook_short,
                "S": S,
                "ids": ids.numpy(),
                "coords": coords,
                "explained": explained,
                "color": pos_state.numpy(),
            }
        )
    return out


def _state_mean_int(values: torch.Tensor, state_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    unique_ids, inv = torch.unique(state_ids, return_inverse=True)
    out = torch.zeros(unique_ids.shape[0], dtype=torch.float64)
    counts = torch.zeros(unique_ids.shape[0], dtype=torch.float64)
    out.index_add_(0, inv, values.double())
    counts.index_add_(0, inv, torch.ones_like(values, dtype=torch.float64))
    return (out / counts.clamp_min(1.0)).float(), unique_ids
