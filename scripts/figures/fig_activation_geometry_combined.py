"""Compact combined activation geometry figure.

This combines the GT-vs-activation overlay with the all-walk 3D activation
panels. The two source figures use the same path-length colour encoding, so
the combined layout shares one colourbar and places the GT comparison next to
the layerwise 3D activation sequence to save vertical manuscript space.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lattice_walk_repro.analysis.ground_truth import compute_ground_truth  # noqa: E402
from lattice_walk_repro.analysis.model_loading import find_final_checkpoint, load_model  # noqa: E402
from lattice_walk_repro.analysis.lattice_metrics import equiv_weights_disp_len  # noqa: E402
from lattice_walk_repro.analysis.features import centered_logits, pca_project, weighted_procrustes_align  # noqa: E402
from lattice_walk_repro.plot_utils import equalize_3d as _equalize_3d  # noqa: E402


DEFAULT_OUT = ROOT / "outputs/figs/fig_activation_geometry_combined.pdf"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 6.8,
    "axes.titlesize": 7.4,
    "axes.labelsize": 6.4,
    "xtick.labelsize": 5.4,
    "ytick.labelsize": 5.4,
    "legend.fontsize": 6.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
})


# ============================================================================
# Per-stage 3D PCA point clouds of all-walk activations
# ============================================================================

STAGES = [
    ("post_attention_residual", "Post-attention residual", "blocks.0.hook_resid_mid"),
    ("post_mlp_residual", "Post-MLP residual", "blocks.0.hook_resid_post"),
    ("output_logits", "Output logits", "logits"),
]

POST_ATTENTION_ALIGNMENT = "feature_pca_pc1_z_pathlen_oriented"
@dataclass(frozen=True)
class RunSpec:
    label: str
    group: str
    run_dir: Path


def default_stage_runs(d_head: int, walker_o_run: int) -> list[RunSpec]:
    sweep = ROOT / f"data/selected_runs/adamw_nowd_dh{d_head}"
    d_model_h1 = d_head
    d_model_h2 = 2 * d_head
    o_runs = {
        11: f"run_11_L2_H2_DH{d_head}_DM{d_model_h2}_lattice_walk",
    }
    if walker_o_run not in o_runs:
        raise ValueError(f"unsupported Walker O-L2 run {walker_o_run}; choose one of {sorted(o_runs)}")
    return [
        RunSpec("Walker L", "V1", sweep / f"run_0_L1_H1_DH{d_head}_DM{d_model_h1}_lattice_walk"),
        RunSpec("Walker D", "V2", sweep / f"run_1_L1_H1_DH{d_head}_DM{d_model_h1}_lattice_walk"),
        RunSpec("Walker O-L2", "V3-2L", sweep / o_runs[walker_o_run]),
    ]


def parse_view(text: str) -> tuple[float, float]:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("view must be 'elev,azim'")
    return float(parts[0]), float(parts[1])


def pca_project_with_ev(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    X = points.astype(np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    U, s, _vt = np.linalg.svd(X, full_matrices=False)
    coords = U[:, :3] * s[:3]
    if coords.shape[1] < 3:
        coords = np.pad(coords, ((0, 0), (0, 3 - coords.shape[1])), mode="constant")

    vals = s * s
    total = float(vals.sum())
    ratios = vals[:3] / total if total > 0 else np.zeros(min(3, len(vals)), dtype=np.float64)
    if ratios.shape[0] < 3:
        ratios = np.pad(ratios, (0, 3 - ratios.shape[0]), mode="constant")
    return coords, ratios, float(ratios.sum())


def geometric_features(disp: torch.Tensor, ctx_len: int, valid_mask: torch.Tensor) -> np.ndarray:
    n_walks = disp.shape[0]
    xy = disp.to(torch.float32)
    t = (
        torch.arange(1, ctx_len + 1, device=disp.device, dtype=torch.float32)
        .unsqueeze(0)
        .expand(n_walks, -1)
    )
    features = torch.stack(
        [
            xy[..., 0] / t,
            xy[..., 1] / t,
            torch.log(t),
        ],
        dim=-1,
    )
    return features.reshape(-1, 3)[valid_mask].cpu().numpy()


def orient_post_attention_target(target: np.ndarray, path_lengths: np.ndarray) -> np.ndarray:
    """Fix PCA sign ambiguity so path length has the same vertical orientation."""
    oriented = target.copy()
    if np.corrcoef(oriented[:, 2], path_lengths)[0, 1] > 0:
        oriented[:, 2] *= -1.0
    return oriented


def equalize_3d(ax, coords: np.ndarray, trim_quantile: float = 0.0015, pad_frac: float = 0.08) -> None:
    _equalize_3d(ax, coords, trim_quantile=trim_quantile, pad_frac=pad_frac, box_aspect=(1, 1, 1))


def draw_plane_shadows(ax, coords: np.ndarray, scatter_size: float) -> None:
    x_wall = ax.get_xlim()[0]
    z_floor = ax.get_zlim()[0]
    shadow_kwargs = dict(
        marker="s",
        s=0.7 * scatter_size,
        color="#7a7a7a",
        alpha=0.075,
        linewidths=0,
        depthshade=False,
        rasterized=True,
    )
    ax.scatter(
        coords[:, 0],
        coords[:, 1],
        np.full(coords.shape[0], z_floor),
        **shadow_kwargs,
    )
    ax.scatter(
        np.full(coords.shape[0], x_wall),
        coords[:, 1],
        coords[:, 2],
        **shadow_kwargs,
    )


def stage_ev_text(ratios: np.ndarray, cum3: float) -> str:
    return "EV {:.0f}/{:.0f}/{:.0f}%\ncum {:.0f}%".format(
        100.0 * ratios[0],
        100.0 * ratios[1],
        100.0 * ratios[2],
        100.0 * cum3,
    )


@torch.no_grad()
def load_run_activations(
    spec: RunSpec,
    device: str,
    center_output_logits: bool,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    with open(spec.run_dir / "run_config.yaml") as f:
        cfg = yaml.safe_load(f)

    mc = cfg["model_config"]
    pcfg = cfg.get("process_config", {})
    n_ctx = int(mc["n_ctx"])
    ctx_len = n_ctx - 1
    nn_inputs, _gt_proj, valid_mask, disp, n_support = compute_ground_truth(
        int(pcfg["top"]),
        pcfg.get("holes", []) or [],
        pcfg.get("intentions", None),
        n_ctx,
        device,
    )

    ckpt = find_final_checkpoint(spec.run_dir)
    if ckpt is None:
        raise FileNotFoundError(f"No numeric checkpoint in {spec.run_dir}")

    hooks = {hook for _key, _label, hook in STAGES if hook != "logits"}
    model = load_model(cfg, ckpt, device)
    logits, cache = model.run_with_cache(
        nn_inputs.int(),
        prepend_bos=False,
        names_filter=lambda name: name in hooks,
    )

    valid = valid_mask.to(torch.bool)
    path_lengths = (
        torch.arange(1, ctx_len + 1, device=device)
        .unsqueeze(0)
        .expand(nn_inputs.shape[0], -1)
        .reshape(-1)[valid]
        .float()
        .cpu()
        .numpy()
    )
    feature_target, _feature_ratios, _feature_cum3 = pca_project_with_ev(
        geometric_features(disp, ctx_len, valid)
    )
    feature_target = orient_post_attention_target(feature_target[:, [1, 2, 0]], path_lengths)
    procrustes_weights = equiv_weights_disp_len(disp)[0].reshape(-1)[valid].cpu().numpy()

    panels: dict[str, dict[str, object]] = {}
    ev_rows: list[dict[str, object]] = []
    for key, label, hook in STAGES:
        if hook == "logits":
            values = centered_logits(logits) if center_output_logits else logits
        else:
            if hook not in cache:
                raise KeyError(f"Hook {hook!r} was not captured for {spec.run_dir}")
            values = cache[hook]
        flat = values.reshape(-1, values.shape[-1])[valid].detach().cpu().numpy()
        coords, ratios, cum3 = pca_project_with_ev(flat)
        if key == "post_attention_residual":
            coords = weighted_procrustes_align(
                torch.as_tensor(coords), torch.as_tensor(feature_target), torch.as_tensor(procrustes_weights)
            ).cpu().numpy()
        panels[key] = {
            "label": label,
            "coords": coords,
            "ratios": ratios,
            "cum3": cum3,
        }
        ev_rows.append({
            "walker": spec.label,
            "group": spec.group,
            "stage": key,
            "stage_label": label,
            "run_dir": str(spec.run_dir),
            "checkpoint": str(ckpt),
            "n_points": int(coords.shape[0]),
            "n_support": int(n_support),
            "pc1_ev": float(ratios[0]),
            "pc2_ev": float(ratios[1]),
            "pc3_ev": float(ratios[2]),
            "cum3_ev": float(cum3),
            "center_output_logits": bool(center_output_logits),
            "alignment": POST_ATTENTION_ALIGNMENT if key == "post_attention_residual" else "none",
        })

    del model, cache, logits
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    row = {
        "label": spec.label,
        "group": spec.group,
        "run_dir": str(spec.run_dir),
        "checkpoint": str(ckpt),
        "ctx_len": ctx_len,
        "path_lengths": path_lengths,
        "panels": panels,
    }
    return row, ev_rows


# ============================================================================
# Ground-truth predictive vectors vs final-LN activations (Procrustes-aligned)
# ============================================================================

DEFAULT_HOOK = "ln_final.hook_normalized"
@dataclass(frozen=True)
class OverlayRun:
    label: str
    run_dir: Path


WALKER_O_RUNS = {
    2: ("run_2_L1_H1_DH{d_head}_DM{d_head}_lattice_walk", "Walker O"),
    5: ("run_5_L1_H2_DH{d_head}_DM{d_model}_lattice_walk", "Walker O"),
    11: ("run_11_L2_H2_DH{d_head}_DM{d_model}_lattice_walk", "Walker O"),
}


def default_overlay_runs(d_head: int, include_walker_o: bool, walker_o_run: int) -> list[OverlayRun]:
    sweep = ROOT / f"data/selected_runs/adamw_nowd_dh{d_head}"
    runs = [
        OverlayRun("Walker L", sweep / f"run_0_L1_H1_DH{d_head}_DM{d_head}_lattice_walk"),
        OverlayRun("Walker D", sweep / f"run_1_L1_H1_DH{d_head}_DM{d_head}_lattice_walk"),
    ]
    # Previous appendix draft also included Walker O:
    #   --include-walker-o --walker-o-run 5
    if include_walker_o:
        if walker_o_run not in WALKER_O_RUNS:
            raise ValueError(f"unsupported Walker O run {walker_o_run}; choose one of {sorted(WALKER_O_RUNS)}")
        o_template, o_label = WALKER_O_RUNS[walker_o_run]
        o_run_name = o_template.format(d_head=d_head, d_model=2 * d_head)
        runs.append(OverlayRun(o_label, sweep / o_run_name))
    return runs


def q_from_log_probs(gt_log_probs: torch.Tensor) -> torch.Tensor:
    """Walsh logit coordinates q=(q_u, q_v, q_uv) in token order L,R,D,U."""
    if not torch.isfinite(gt_log_probs).all():
        finite = torch.isfinite(gt_log_probs)
        floor = gt_log_probs[finite].min() - 1.0
        gt_log_probs = torch.where(finite, gt_log_probs, floor)
    l_l, l_r, l_d, l_u = [gt_log_probs[..., i] for i in range(4)]
    q_u = -0.25 * (l_r + l_u - l_l - l_d)
    q_v = -0.25 * (l_r + l_d - l_l - l_u)
    q_uv = -0.25 * (l_r + l_l - l_u - l_d)
    return torch.stack([q_u, q_v, q_uv], dim=-1)


def gt_mode_title(mode: str) -> str:
    if mode == "q":
        return r"GT $\mathbf{q}_t$ vectors"
    if mode == "log":
        return "GT log-prob. vectors"
    if mode == "probs":
        return "GT probability vectors"
    raise ValueError(f"unknown --gt-mode {mode!r}")


def gt_features_from_log_probs(gt_log_probs: torch.Tensor, mode: str) -> torch.Tensor:
    """Finite predictive-vector representation for PCA.

    The default manuscript figure uses q coordinates. The log-probability and
    probability modes are retained for diagnostics, especially obstacle cases
    where impossible moves produce -inf log-probabilities.
    """
    if mode == "q":
        return q_from_log_probs(gt_log_probs)
    if mode == "log":
        finite = torch.isfinite(gt_log_probs)
        floor = gt_log_probs[finite].min() - 1.0
        return torch.where(finite, gt_log_probs, floor)
    if mode == "probs":
        return torch.exp(gt_log_probs).nan_to_num(0.0, posinf=0.0, neginf=0.0)
    raise ValueError(f"unknown --gt-mode {mode!r}")


@torch.no_grad()
def load_overlay_data(
    run: OverlayRun,
    hook: str,
    gt_mode: str,
    device: str,
    allow_procrustes_reflection: bool,
) -> dict[str, np.ndarray]:
    with open(run.run_dir / "run_config.yaml") as f:
        cfg = yaml.safe_load(f)
    mc = cfg["model_config"]
    pcfg = cfg.get("process_config", {})
    n_ctx = int(mc["n_ctx"])
    ctx_len = n_ctx - 1

    holes = pcfg.get("holes", []) or []
    intentions = pcfg.get("intentions", None)
    nn_inputs, gt_proj, valid_mask, disp, _n_support = compute_ground_truth(
        pcfg["top"], holes, intentions, n_ctx, device
    )

    ckpt = find_final_checkpoint(run.run_dir)
    if ckpt is None:
        raise FileNotFoundError(f"No numeric checkpoint in {run.run_dir}")
    model = load_model(cfg, ckpt, device)
    _, cache = model.run_with_cache(nn_inputs.int(), names_filter=lambda name: name == hook)
    if hook not in cache:
        available = sorted(cache.keys())
        raise KeyError(f"Hook {hook!r} was not captured; captured hooks: {available}")
    acts = cache[hook]
    del model, cache
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    valid = valid_mask.to(torch.bool)
    gt_flat = gt_features_from_log_probs(gt_proj.reshape(-1, gt_proj.shape[-1])[valid], gt_mode)
    act_flat = acts.reshape(-1, acts.shape[-1])[valid]
    weights = equiv_weights_disp_len(disp)[0].reshape(-1)[valid].to(act_flat.device)
    path_lengths = (
        torch.arange(1, ctx_len + 1, device=act_flat.device)
        .unsqueeze(0)
        .expand(nn_inputs.shape[0], -1)
        .reshape(-1)[valid]
        .float()
    )

    gt_2d = pca_project(gt_flat, 2)
    act_2d = pca_project(act_flat, 2)
    act_2d_aligned = weighted_procrustes_align(
        act_2d, gt_2d, weights.to(act_2d.device), allow_reflection=allow_procrustes_reflection
    )
    gt_3d = pca_project(gt_flat, 3)
    act_3d = pca_project(act_flat, 3)
    act_3d_aligned = weighted_procrustes_align(
        act_3d, gt_3d, weights.to(act_3d.device), allow_reflection=allow_procrustes_reflection
    )

    return {
        "label": run.label,
        "run_dir": str(run.run_dir),
        "checkpoint": str(ckpt),
        "gt_2d": gt_2d.cpu().numpy(),
        "act_2d": act_2d_aligned.cpu().numpy(),
        "gt_3d": gt_3d.cpu().numpy(),
        "act_3d": act_3d_aligned.cpu().numpy(),
        "path_lengths": path_lengths.cpu().numpy(),
        "ctx_len": np.array(ctx_len),
        "n_points": np.array(int(valid.sum().item())),
    }


def square_limits(
    a: np.ndarray,
    b: np.ndarray,
    trim_quantile: float = 0.0025,
    pad_frac: float = 0.12,
) -> tuple[tuple[float, float], tuple[float, float]]:
    x_all = np.concatenate([a[:, 0], b[:, 0]])
    y_all = np.concatenate([a[:, 1], b[:, 1]])
    if trim_quantile > 0:
        lo = 100.0 * trim_quantile
        hi = 100.0 * (1.0 - trim_quantile)
        x0, x1 = np.percentile(x_all, [lo, hi])
        y0, y1 = np.percentile(y_all, [lo, hi])
    else:
        x0, x1 = float(x_all.min()), float(x_all.max())
        y0, y1 = float(y_all.min()), float(y_all.max())
    pad = pad_frac * max(x1 - x0, y1 - y0) + 1e-9
    x0, x1 = x0 - pad, x1 + pad
    y0, y1 = y0 - pad, y1 + pad
    side = max(x1 - x0, y1 - y0)
    xc, yc = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    return (xc - 0.5 * side, xc + 0.5 * side), (yc - 0.5 * side, yc + 0.5 * side)


def _common_path_length_scale(rows: list[dict[str, object]]) -> int:
    ctx_lens = {int(row["ctx_len"]) for row in rows}
    if len(ctx_lens) != 1:
        raise ValueError(f"cannot share path-length legend across context lengths: {sorted(ctx_lens)}")
    return ctx_lens.pop()


def _add_block_title(fig, axes: list[object], title: str) -> None:
    boxes = [ax.get_position(original=True) for ax in axes]
    left = min(box.x0 for box in boxes)
    right = max(box.x1 for box in boxes)
    top = max(box.y1 for box in boxes)
    fig.text(
        0.5 * (left + right),
        top + 0.034,
        title,
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
    )


def _plot_overlay_block(
    fig,
    gs,
    rows: list[dict[str, np.ndarray]],
    gt_mode: str,
    cmap,
    norm,
    trim_quantile: float,
    scatter_size: float,
    alpha: float,
) -> list[object]:
    axes: list[object] = []
    col_titles = [gt_mode_title(gt_mode), "Final LN activations"]
    for row_idx, row in enumerate(rows):
        gt = row["gt_2d"]
        act = row["act_2d"]
        xlim, ylim = square_limits(gt, act, trim_quantile=trim_quantile, pad_frac=0.16)
        row_axes = []
        for col_idx, coords in enumerate([gt, act]):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            row_axes.append(ax)
            axes.append(ax)
            ax.scatter(
                coords[:, 0],
                coords[:, 1],
                marker="s",
                s=scatter_size,
                c=row["path_lengths"],
                cmap=cmap,
                norm=norm,
                alpha=alpha,
                linewidths=0,
                rasterized=True,
            )
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(True, color="#d6d6d6", linewidth=0.45, alpha=0.55)
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], pad=2.0)
            if row_idx == len(rows) - 1:
                ax.set_xlabel("PC1", labelpad=1.5)
            if col_idx == 0:
                ax.set_ylabel("PC2", labelpad=1.5)
            for spine in ax.spines.values():
                spine.set_linewidth(0.6)
        row_axes[0].text(
            -0.22,
            0.50,
            str(row["label"]),
            transform=row_axes[0].transAxes,
            rotation=90,
            va="center",
            ha="center",
            fontsize=7.0,
        )
    return axes


def _plot_stage_block(
    fig,
    gs,
    rows: list[dict[str, object]],
    cmap,
    norm,
    trim_quantile: float,
    view: tuple[float, float],
    scatter_size: float,
    alpha: float,
) -> list[object]:
    axes: list[object] = []
    for row_idx, row in enumerate(rows):
        path_lengths = row["path_lengths"]
        for col_idx, (stage_key, stage_label, _hook) in enumerate(STAGES):
            ax = fig.add_subplot(gs[row_idx, col_idx], projection="3d")
            axes.append(ax)
            panel = row["panels"][stage_key]
            coords = panel["coords"]
            equalize_3d(ax, coords, trim_quantile=trim_quantile)
            draw_plane_shadows(ax, coords, scatter_size)
            ax.scatter(
                coords[:, 0],
                coords[:, 1],
                coords[:, 2],
                marker="s",
                s=scatter_size,
                c=path_lengths,
                cmap=cmap,
                norm=norm,
                linewidths=0,
                alpha=alpha,
                depthshade=False,
                rasterized=True,
            )
            ax.view_init(*view)
            ax.grid(False)
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.set_zlabel("")
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            ax.set_zticklabels([])
            ax.tick_params(length=0, pad=-5)
            if row_idx == 0:
                ax.set_title(stage_label, pad=1.5)
            if col_idx == 0:
                ax.text2D(
                    -0.20,
                    0.50,
                    str(row["label"]),
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=7.0,
                )
            ax.text2D(
                0.035,
                0.94,
                stage_ev_text(panel["ratios"], panel["cum3"]),
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=5.1,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "0.86",
                    "linewidth": 0.32,
                    "alpha": 0.84,
                    "pad": 1.0,
                },
            )
    return axes


def plot_combined(
    overlay_rows: list[dict[str, np.ndarray]],
    stage_rows: list[dict[str, object]],
    out_path: Path,
    gt_mode: str,
    overlay_trim_quantile: float,
    stage_trim_quantile: float,
    view: tuple[float, float],
    overlay_scatter_size: float,
    stage_scatter_size: float,
    alpha: float,
) -> None:
    ctx_len = _common_path_length_scale([*overlay_rows, *stage_rows])

    from matplotlib import cm, colors

    cmap = colors.ListedColormap(cm.magma(np.linspace(0.05, 0.85, ctx_len)))
    bounds = np.arange(0.5, ctx_len + 1.5, 1)
    norm = colors.BoundaryNorm(bounds, cmap.N)

    fig = plt.figure(figsize=(7.35, 4.65))
    outer = fig.add_gridspec(
        1,
        2,
        left=0.065,
        right=0.995,
        top=0.875,
        bottom=0.145,
        width_ratios=[1.05, 1.72],
        wspace=0.13,
    )
    overlay_gs = outer[0, 0].subgridspec(2, 2, wspace=0.06, hspace=0.06)
    stage_gs = outer[0, 1].subgridspec(3, 3, wspace=-0.08, hspace=-0.06)

    overlay_axes = _plot_overlay_block(
        fig,
        overlay_gs,
        overlay_rows,
        gt_mode,
        cmap,
        norm,
        trim_quantile=overlay_trim_quantile,
        scatter_size=overlay_scatter_size,
        alpha=alpha,
    )
    stage_axes = _plot_stage_block(
        fig,
        stage_gs,
        stage_rows,
        cmap,
        norm,
        trim_quantile=stage_trim_quantile,
        view=view,
        scatter_size=stage_scatter_size,
        alpha=alpha,
    )
    _add_block_title(fig, overlay_axes, "Predictive vectors vs final activations")
    _add_block_title(fig, stage_axes, "Layerwise all-walk activation PCA")

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(
        sm,
        ax=[*overlay_axes, *stage_axes],
        location="bottom",
        shrink=0.34,
        pad=0.025,
        ticks=np.arange(1, ctx_len + 1),
    )
    cbar.set_label("Path length", labelpad=1.2)
    cbar.ax.tick_params(labelsize=5.6, length=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=360, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), dpi=360, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    csv_path = out_path.with_suffix(".csv")

    overlay_rows = []
    for run in default_overlay_runs(128, include_walker_o=False, walker_o_run=11):
        print(f"[overlay] {run.label}: {run.run_dir}", flush=True)
        row = load_overlay_data(
            run,
            DEFAULT_HOOK,
            "q",
            args.device,
            allow_procrustes_reflection=True,
        )
        overlay_rows.append(row)
        print(f"          n_points={int(row['n_points'])} ckpt={Path(row['checkpoint']).name}", flush=True)

    stage_rows = []
    ev_rows = []
    for spec in default_stage_runs(64, 11):
        print(f"[stage] {spec.label}: {spec.run_dir}", flush=True)
        row, ev = load_run_activations(spec, args.device, True)
        stage_rows.append(row)
        ev_rows.extend(ev)
        print(f"        n_points={len(row['path_lengths'])} ckpt={Path(row['checkpoint']).name}", flush=True)

    plot_combined(
        overlay_rows,
        stage_rows,
        out_path,
        gt_mode="q",
        overlay_trim_quantile=0.0,
        stage_trim_quantile=0.0015,
        view=parse_view("22,-58"),
        overlay_scatter_size=2.0,
        stage_scatter_size=1.0,
        alpha=0.90,
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ev_rows).to_csv(csv_path, index=False)
    print(f"[done] wrote {out_path}", flush=True)
    print(f"[done] wrote {out_path.with_suffix('.png')}", flush=True)
    print(f"[done] wrote {csv_path}", flush=True)


if __name__ == "__main__":
    main()
