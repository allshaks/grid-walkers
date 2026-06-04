"""Regression / CKA / weighting utilities for lattice-walk representation analysis.

Lifted from paper_plots.ipynb (cells 12, 21) into an importable module so that
batch sweep analysis (`scripts/analyze_sweep.py`) and per-run interpretability
scripts can share a single source of truth.
"""

import torch


@torch.no_grad()
def equiv_weights_disp_len(disp: torch.Tensor):
    """Inverse-degeneracy weights over (dx, dy, l) equivalence classes.

    disp: [N, ctx_len, 2] integer cumulative displacements at each position.
    Returns:
        w:         [N, ctx_len]  weights = 1 / count of (dx, dy, l) class
        counts:    [N, ctx_len]  the class sizes
        group_ids: [N*ctx_len]   integer id for each sample's (dx, dy, l) group
    """
    N, L, _ = disp.shape
    device = disp.device
    dx = disp[..., 0].reshape(-1)
    dy = disp[..., 1].reshape(-1)
    l = (torch.arange(L, device=device).unsqueeze(0).expand(N, -1) + 1).reshape(-1)
    dx_min, dy_min = dx.min(), dy.min()
    dxs = dx - dx_min
    dys = dy - dy_min
    base_y = int(dys.max().item()) + 1
    base_x = int(dxs.max().item()) + 1
    key = ((l * base_x) + dxs) * base_y + dys
    uniq, counts = torch.unique(key, return_counts=True)
    inv = torch.searchsorted(uniq, key)
    c = counts[inv].to(torch.float32)
    group_ids = inv.clone()
    w = (1.0 / c).reshape(N, L)
    return w, c.reshape(N, L), group_ids


def _center(X):
    return X - X.mean(dim=0, keepdim=True)


@torch.no_grad()
def linear_cka(X, Y, eps=1e-12, center=True, weights=None):
    """Weighted linear CKA. If weights [n] provided, uses weighted centering
    and scales rows by sqrt(w_i) before computing HSIC."""
    X, Y = X.float(), Y.float()
    if weights is not None:
        w = weights.float().to(X.device)
        w = w / w.sum()
        w_col = w.unsqueeze(1)
        if center:
            X = X - (w_col * X).sum(dim=0, keepdim=True)
            Y = Y - (w_col * Y).sum(dim=0, keepdim=True)
        sqrt_w = torch.sqrt(w).unsqueeze(1)
        X, Y = X * sqrt_w, Y * sqrt_w
    elif center:
        X, Y = _center(X), _center(Y)
    XT_Y = X.T @ Y
    hsic = (XT_Y * XT_Y).sum()
    norm_x = torch.sqrt((X.T @ X).pow(2).sum().clamp_min(eps))
    norm_y = torch.sqrt((Y.T @ Y).pow(2).sum().clamp_min(eps))
    return (hsic / (norm_x * norm_y + eps)).item()


@torch.no_grad()
def _logo_r2(X, y, w, group_ids):
    """Leave-One-Group-Out cross-validated weighted R²."""
    unique_groups = torch.unique(group_ids)
    total_ss_res = 0.0
    total_ss_tot = 0.0
    w_col_all = w.unsqueeze(1)
    y_wmean_global = (w_col_all * y).sum(dim=0, keepdim=True) / w.sum()

    for g in unique_groups:
        test_mask = group_ids == g
        train_mask = ~test_mask
        X_tr, y_tr, w_tr = X[train_mask], y[train_mask], w[train_mask]
        X_te, y_te, w_te = X[test_mask], y[test_mask], w[test_mask]
        sqrt_w_tr = torch.sqrt(w_tr).unsqueeze(1)
        Xaug_tr = torch.cat([X_tr * sqrt_w_tr, sqrt_w_tr], dim=1)
        beta = torch.linalg.pinv(Xaug_tr) @ (y_tr * sqrt_w_tr)
        pred_te = X_te @ beta[:-1] + beta[-1]
        w_te_col = w_te.unsqueeze(1)
        total_ss_res += (w_te_col * (pred_te - y_te) ** 2).sum().item()
        total_ss_tot += (w_te_col * (y_te - y_wmean_global) ** 2).sum().item()

    return 1.0 - total_ss_res / (total_ss_tot + 1e-12)


@torch.no_grad()
def fit_and_evaluate(X, y, weights=None, group_ids=None):
    """Affine regression X -> y; returns weighted R² (LOGO-CV if group_ids given).

    X, y: 2-D flat tensors [n_samples, d_x] / [n_samples, d_y] — already masked
          and reshaped from (walk, position) pairs.
    weights:   [n_samples], optional sample weights.
    group_ids: [n_samples], optional integer group labels for LOGO-CV. When
               present, R² is computed entirely on held-out samples.

    Uses pinv (SVD-based pseudoinverse) so rank-deficient X (e.g. embedding
    layer at low-E checkpoints) is handled correctly. The default ``gels``
    driver used by ``lstsq`` on CUDA gives wrong predictions in that case.
    """
    X = X.double()
    y = y.double()
    if weights is not None:
        w = weights.double().to(X.device)
        w = w * len(w) / w.sum()
    else:
        w = torch.ones(X.shape[0], device=X.device, dtype=X.dtype)

    if group_ids is not None:
        return _logo_r2(X, y, w, group_ids)

    sqrt_w = torch.sqrt(w).unsqueeze(1)
    Xw, yw = X * sqrt_w, y * sqrt_w
    Xaug = torch.cat([Xw, sqrt_w], dim=1)
    beta = torch.linalg.pinv(Xaug) @ yw
    pred = X @ beta[:-1] + beta[-1]
    w_col = w.unsqueeze(1)
    y_wmean = (w_col * y).sum(dim=0, keepdim=True) / w.sum()
    ss_res = (w_col * (pred - y) ** 2).sum().item()
    ss_tot = (w_col * (y - y_wmean) ** 2).sum().item()
    return 1.0 - ss_res / (ss_tot + 1e-12)
