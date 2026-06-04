"""Shared analysis primitives for the lattice-walk figure scripts.

These were previously copy-pasted across several ``scripts/*.py`` figure
generators. They are collected here so the feature construction, state-mean
aggregation, and low-dimensional projection logic lives in exactly one place.

All functions are pure (no I/O) and operate on torch tensors.
"""

from __future__ import annotations

import torch


def centered_logits(logits: torch.Tensor) -> torch.Tensor:
    """Mean-center logits over the last (vocabulary) axis."""
    return logits - logits.mean(dim=-1, keepdim=True)


def build_features(disp: torch.Tensor, ctx_len: int) -> dict:
    """Returns dict of flat [N*ctx_len] feature columns: x/t, y/t, log(t), T-t."""
    N = disp.shape[0]
    x = disp[..., 0].float()
    y = disp[..., 1].float()
    t = (torch.arange(ctx_len, dtype=torch.float32) + 1).unsqueeze(0).expand(N, -1)
    return {
        "x/t":    (x / t).reshape(-1),
        "y/t":    (y / t).reshape(-1),
        "log(t)": torch.log(t).reshape(-1),
        "T-t":    (float(ctx_len) - t).reshape(-1),
    }


def build_state_ids(disp: torch.Tensor, ctx_len: int) -> torch.Tensor:
    """disp [N, ctx_len, 2] -> flat int state IDs encoding (x, y, t).

    State ID = (((t-1) * range_x) + dx_shifted) * range_y + dy_shifted.
    Returns [N*ctx_len] long.
    """
    N = disp.shape[0]
    x = disp[..., 0].reshape(-1).long()
    y = disp[..., 1].reshape(-1).long()
    t = (torch.arange(ctx_len) + 1).unsqueeze(0).expand(N, -1).reshape(-1).long()
    dx_min, dy_min = int(x.min().item()), int(y.min().item())
    base_x = int((x.max() - x.min()).item()) + 1
    base_y = int((y.max() - y.min()).item()) + 1
    return (((t - 1) * base_x) + (x - dx_min)) * base_y + (y - dy_min)


def state_mean_features(
    F: torch.Tensor, state_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unweighted mean of rows of F grouped by state_id; return (F_state, unique_ids)."""
    unique_ids, inv = torch.unique(state_ids, return_inverse=True)
    out = torch.zeros(unique_ids.shape[0], F.shape[1], dtype=torch.float64)
    counts = torch.zeros(unique_ids.shape[0], 1, dtype=torch.float64)
    out.index_add_(0, inv, F.double())
    counts.index_add_(0, inv, torch.ones(F.shape[0], 1, dtype=torch.float64))
    return (out / counts.clamp_min(1.0)).float(), unique_ids


def weighted_state_mean_features(
    F: torch.Tensor, state_ids: torch.Tensor, weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted state means for log-prob vectors."""
    unique_ids, inv = torch.unique(state_ids, return_inverse=True)
    out = torch.zeros(unique_ids.shape[0], F.shape[1], dtype=torch.float64)
    sw = torch.zeros(unique_ids.shape[0], 1, dtype=torch.float64)
    w = weights.double().unsqueeze(1)
    out.index_add_(0, inv, F.double() * w)
    sw.index_add_(0, inv, w)
    return (out / sw.clamp_min(1e-12)).float(), unique_ids


def state_mean(A: torch.Tensor, state_ids: torch.Tensor, weights: torch.Tensor):
    """Group rows of A by state_ids; return (S, unique_ids, summed_weights, counts).

    A:          [n_samples, d_model]   (already restricted to global mask)
    state_ids:  [n_samples] long       (already restricted)
    weights:    [n_samples]            (already restricted, sample weights)
    """
    unique_ids, inv = torch.unique(state_ids, return_inverse=True)
    n_states = unique_ids.shape[0]
    d = A.shape[1]
    counts = torch.zeros(n_states, dtype=torch.float64)
    counts.index_add_(0, inv, torch.ones_like(state_ids, dtype=torch.float64))
    sum_w = torch.zeros(n_states, dtype=torch.float64)
    sum_w.index_add_(0, inv, weights.double())
    S_sum = torch.zeros(n_states, d, dtype=torch.float64)
    S_sum.index_add_(0, inv, A.double())
    S = S_sum / counts.unsqueeze(1).clamp_min(1.0)
    return S.float(), unique_ids, sum_w.float(), counts.float()


def pca_project(
    X: torch.Tensor,
    n_components: int,
    *,
    return_evr: bool = False,
    dtype: torch.dtype = torch.float64,
):
    """Center X and return its top-``n_components`` PCA coordinates via SVD.

    coords = Xc @ V[:, :n_components]  (equivalently U[:, :n] * S[:n]).
    With ``return_evr=True`` also returns the explained-variance ratio of the
    kept components. Returns torch tensors; callers convert to numpy as needed.
    """
    Xd = X.to(dtype)
    Xc = Xd - Xd.mean(dim=0, keepdim=True)
    _, s, vt = torch.linalg.svd(Xc, full_matrices=False)
    coords = Xc @ vt[:n_components].T
    if return_evr:
        vals = s.square()
        evr = vals[:n_components] / vals.sum().clamp_min(1e-30)
        return coords, evr
    return coords


def weighted_procrustes_align(
    source: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    *,
    allow_reflection: bool = True,
    eps: float = 1e-12,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Align source to target via weighted orthogonal Procrustes + scale + translation.

    With ``allow_reflection=False`` the rotation is constrained to det(R)>0.
    For PCA-display overlays reflection is harmless (PCA signs are arbitrary),
    so it defaults to allowed.
    """
    S = source.to(dtype)
    T = target.to(dtype)
    w = weights.to(dtype).clamp_min(0)
    wsum = w.sum().clamp_min(eps)
    s_mu = (w[:, None] * S).sum(dim=0, keepdim=True) / wsum
    t_mu = (w[:, None] * T).sum(dim=0, keepdim=True) / wsum
    S0 = S - s_mu
    T0 = T - t_mu
    M = S0.T @ (w[:, None] * T0)
    U, _singular, Vt = torch.linalg.svd(M)
    R = U @ Vt
    if not allow_reflection and torch.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    num = (w[:, None] * T0).pow(2).sum().sqrt()
    den = (w[:, None] * (S0 @ R)).pow(2).sum().sqrt().clamp_min(eps)
    return S0 @ R * (num / den) + t_mu
