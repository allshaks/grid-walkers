"""Walker O effective-field helpers for the activations->feature analysis.

Build the three-component effective field q = (q_u, q_v, q_uv) for Walker O,
substituting the per-direction median centered logit at obstacle-blocked
(``-inf``) channels, and read those medians from the cached forbidden-logit
summary CSV.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

# Direction labels in the order (L, R, D, U) used by the model token ids.
DIR_ORDER = ("L", "R", "D", "U")


def load_median_table(csv_path: Path) -> dict[tuple[str, str], dict[str, float]]:
    """Build a {(sweep, run) -> {direction -> median centered logit}} table.

    Only the four `forbidden_<DIR>` categories are kept — one median per
    direction per run. Runs that lack any forbidden category are silently
    skipped (this should not happen for Walker O runs).
    """
    df = pd.read_csv(csv_path)
    df = df[df["plot_category"].str.startswith("forbidden_")].copy()
    df["direction"] = df["plot_category"].str.replace("forbidden_", "", regex=False)
    out: dict[tuple[str, str], dict[str, float]] = {}
    for (sweep, run), sub in df.groupby(["sweep", "run"]):
        out[(sweep, run)] = {row["direction"]: float(row["median"]) for _, row in sub.iterrows()}
    return out


def medians_vec(medians_for_run: dict[str, float]) -> torch.Tensor:
    """Return the per-direction medians as a [4] tensor in (L, R, D, U) order."""
    return torch.tensor([medians_for_run[d] for d in DIR_ORDER], dtype=torch.float64)


def regularized_q(log_probs: torch.Tensor, medians: torch.Tensor) -> torch.Tensor:
    """Compute the three-component effective field (q_u, q_v, q_uv) with the
    per-direction renormalized infinities substituted at blocked channels.

    Parameters
    ----------
    log_probs : Tensor of shape [..., 4]
        Log-probabilities in model token order (L, R, D, U). Blocked channels
        carry -inf.
    medians : Tensor of shape [4]
        Per-direction median centered logit (the regularized -inf surrogate),
        in the same (L, R, D, U) order.

    Returns
    -------
    Tensor of shape [..., 3] giving (q_u, q_v, q_uv).
    """
    log_probs = log_probs.double()
    medians = medians.to(log_probs).double()
    blocked = ~torch.isfinite(log_probs)
    # Number of blocked channels per state
    b = blocked.sum(dim=-1, keepdim=True).double()
    # Sum of non-blocked raw log-probs (-inf masked to 0)
    log_probs_safe = torch.where(blocked, torch.zeros_like(log_probs), log_probs)
    S = log_probs_safe.sum(dim=-1, keepdim=True)
    # Sum of medians over blocked channels
    medians_b = medians.expand_as(log_probs) * blocked.double()
    Sigma_M = medians_b.sum(dim=-1, keepdim=True)
    # The mean log-prob is fixed by the centering constraint:
    # sum_c (l_c) / 4 = mean_reg, and blocked l_c = M_c + mean_reg.
    mean_reg = (S + Sigma_M) / (4.0 - b).clamp(min=1e-9)
    # Centered logits
    bar_ell = torch.where(
        blocked,
        medians.expand_as(log_probs),
        log_probs - mean_reg,
    )
    # bar_ell now satisfies bar_ell.sum(dim=-1) ≈ 0 by construction (up to fp).
    lL = bar_ell[..., 0]
    lR = bar_ell[..., 1]
    lD = bar_ell[..., 2]
    lU = bar_ell[..., 3]
    q_u = -0.25 * (-lL + lR - lD + lU)
    q_v = -0.25 * (-lL + lR + lD - lU)
    q_uv = -0.25 * (lL + lR - lD - lU)
    return torch.stack([q_u, q_v, q_uv], dim=-1)
