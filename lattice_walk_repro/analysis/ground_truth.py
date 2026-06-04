"""Ground-truth Bayes-optimal next-step distribution for the lattice walks.

Wraps the Green's-function walk engine in the ``walk_engine`` subpackage to build the
optimal log-next-step distribution projected onto every enumerated walk prefix
(plus the |support| count). This is the regression target used across the
figure and cache scripts.
"""

from __future__ import annotations

import torch

from lattice_walk_repro.walk_engine.compute_walk_grid import (
    compute_log_completion_grid,
    compute_walk_displacements,
)
from lattice_walk_repro.walk_engine.logGreensFunction import logGreensFunction
from lattice_walk_repro.walk_engine.path_completions import path_crosses_hole


def gt_cache_key(top, holes, intentions, n_ctx):
    holes_t = tuple(tuple(h) for h in (holes or []))
    intentions_t = tuple(tuple(i) for i in (intentions or [(0, 0)]))
    return (int(top), holes_t, intentions_t, int(n_ctx))


@torch.no_grad()
def compute_ground_truth(top, holes, intentions, n_ctx, device):
    """Build the Bayes-optimal log-next-step distribution, project it onto
    every length-(n_ctx-1) walk, and compute |support| over length-n_ctx walks.

    The |support| count matches the training-plan definition (number of
    length-n_ctx walks with finite log-completion under holes/intentions).

    Returns:
        nn_inputs:  [N, ctx_len] enumerated walks (token ids), ctx_len=n_ctx-1
        gt_proj:    [N, ctx_len, 4] log-next-step at each (walk, position)
        valid_mask: [N*ctx_len] bool, True where (walk, position) is reachable
        disp:       [N, ctx_len, 2] cumulative displacements
        n_support:  int, |support| = # length-n_ctx walks finite under holes
    """
    ctx_len = n_ctx - 1
    G = logGreensFunction(top=top, holes=holes, backend="torch", device=device)
    res = compute_log_completion_grid(
        G,
        L=ctx_len,
        d=ctx_len,
        state_batch_size=512,
        walk_batch_size=2048,
        intentions=intentions,
    )
    nn_inputs = res.steps.to(device)
    vals = res.values
    gt_log_next_step_prob = torch.logsumexp(
        vals.reshape(vals.shape[0], 4, vals.shape[1] // 4), dim=2
    ).to(device, torch.float32)
    # Proper log-normalization: subtract log(sum of exp across 4 directions).
    # The naive -(sum)/4 normalization breaks when any direction is -inf (hole
    # variant), producing logZ=+inf and nan GT values. logsumexp handles -inf
    # correctly (ignores it in the sum).
    log_norm = torch.logsumexp(gt_log_next_step_prob, dim=1, keepdim=True)
    gt_log_next_step = gt_log_next_step_prob - log_norm

    N = nn_inputs.shape[0]
    disp = compute_walk_displacements(nn_inputs)
    x_t, y_t = disp[:, :, 0], disp[:, :, 1]
    l_t = torch.arange(1, ctx_len + 1, device=device).unsqueeze(0).expand(N, -1)
    j_idx = res.index_grid.to(device)[l_t, x_t + n_ctx - 1, y_t + n_ctx - 1]
    if holes:
        crosses = torch.tensor(
            [path_crosses_hole(nn_inputs[i], holes) for i in range(N)],
            device=device,
        )
        j_idx[crosses] = -1
    gt_proj = gt_log_next_step[j_idx]
    # Keep ALL reachable samples; per-direction -inf is handled by the
    # stratification step downstream (group by block pattern, drop -inf
    # columns within each stratum before regressing).
    valid_mask = j_idx.reshape(-1) >= 0

    # |support| of length-n_ctx walks (matches scripts/compute_support_size.py)
    res_full = compute_log_completion_grid(
        G, L=0, d=n_ctx, state_batch_size=512, walk_batch_size=2048,
        intentions=intentions,
    )
    n_support = int(torch.isfinite(res_full.values[0, :]).sum().item())

    return nn_inputs, gt_proj, valid_mask, disp, n_support
