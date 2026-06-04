"""Small matplotlib helpers shared by the lattice-walk figure scripts.

Kept separate from ``analysis/`` so the math modules stay free of plotting
dependencies. Both helpers were previously duplicated across figure scripts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def equalize_3d(
    ax,
    coords: np.ndarray,
    *,
    trim_quantile: float = 0.0,
    half_scale: float = 0.5,
    pad_frac: float = 0.0,
    box_aspect=None,
) -> None:
    """Set equal-aspect cubic limits on a 3D axis around ``coords``.

    ``trim_quantile`` clips outliers via symmetric percentiles before sizing the
    cube; ``half_scale``/``pad_frac`` set the half-extent as
    ``half_scale * max_range * (1 + 2*pad_frac)``; ``box_aspect`` is forwarded to
    ``ax.set_box_aspect`` when not None.
    """
    if trim_quantile > 0:
        lo = 100.0 * trim_quantile
        hi = 100.0 * (1.0 - trim_quantile)
        mins = np.percentile(coords, lo, axis=0)
        maxs = np.percentile(coords, hi, axis=0)
    else:
        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
    centers = 0.5 * (mins + maxs)
    half = half_scale * float(np.max(maxs - mins)) * (1.0 + 2.0 * pad_frac)
    if not np.isfinite(half) or half <= 0:
        half = 1.0
    ax.set_xlim(centers[0] - half, centers[0] + half)
    ax.set_ylim(centers[1] - half, centers[1] + half)
    ax.set_zlim(centers[2] - half, centers[2] + half)
    if box_aspect is not None:
        ax.set_box_aspect(box_aspect)


def save_all(fig, stem: Path, *, dpi: int) -> None:
    """Save ``fig`` as both PDF and PNG next to ``stem`` (suffix replaced)."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        path = stem.with_suffix(f".{suffix}")
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(f"Wrote {path}")
