"""Mechanistic diagnostics for the first attention layer in Walker L.

The default run is the AdamW/no-weight-decay d_head=128 Walker L model used in
the residual-hook discussion. The script checks a simple account of the first
attention layer:

1. the single head attends almost uniformly over the prefix;
2. its value vectors are approximately additive in token identity and position;
3. time-averaging the token part gives the displacement statistics x/t,y/t;
4. time-averaging the position part gives the low-dimensional time hook.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lattice_walk_repro.analysis.ground_truth import compute_ground_truth  # noqa: E402
from lattice_walk_repro.analysis.model_loading import find_final_checkpoint, load_model  # noqa: E402
from lattice_walk_repro.analysis.lattice_metrics import equiv_weights_disp_len  # noqa: E402
from lattice_walk_repro.analysis.features import pca_project as _pca_project  # noqa: E402


DEFAULT_RUN_DIR = (
    ROOT
    / "data/selected_runs/adamw_nowd_dh128/run_0_L1_H1_DH128_DM128_lattice_walk"
)
DEFAULT_OUT_PREFIX = ROOT / "outputs/figs/fig_first_layer_encoding"
DEFAULT_METRICS = ROOT / "outputs/metrics/first_layer_encoding_metrics.csv"

HOOK_V = "blocks.0.attn.hook_v"
HOOK_PATTERN = "blocks.0.attn.hook_pattern"
HOOK_Z = "blocks.0.attn.hook_z"
HOOK_ATTN_OUT = "blocks.0.hook_attn_out"

STEP_DIRS = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.float64)
TOKEN_LABELS = ["L", "R", "D", "U"]
TOKEN_COLORS = ["#4C78A8", "#F58518", "#54A24B", "#A16DB4"]


mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.3,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.7,
    "ytick.labelsize": 6.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


@dataclass(frozen=True)
class ValueDecomposition:
    name: str
    values: torch.Tensor  # [pos, token, dim]
    grand: torch.Tensor  # [dim]
    token: torch.Tensor  # [token, dim]
    position: torch.Tensor  # [pos, dim]
    interaction: torch.Tensor  # [pos, token, dim]
    shares: dict[str, float]
    additive_r2: float


def weighted_affine_prediction(
    X: torch.Tensor,
    Y: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    X = X.double()
    Y = Y.double()
    w = weights.double().to(X.device)
    w = w * len(w) / w.sum()
    sqrt_w = torch.sqrt(w).unsqueeze(1)
    X_aug = torch.cat([X * sqrt_w, sqrt_w], dim=1)
    beta = torch.linalg.pinv(X_aug) @ (Y * sqrt_w)
    return X @ beta[:-1] + beta[-1]


def weighted_r2(Y: torch.Tensor, Yhat: torch.Tensor, weights: torch.Tensor) -> float:
    Y = Y.double()
    Yhat = Yhat.double()
    w = weights.double().to(Y.device)
    w = w / w.sum()
    mean = (w[:, None] * Y).sum(dim=0, keepdim=True)
    ss_tot = (w[:, None] * (Y - mean).square()).sum()
    ss_res = (w[:, None] * (Y - Yhat).square()).sum()
    return float(1.0 - ss_res / ss_tot.clamp_min(1e-30))


def weighted_residual(X: torch.Tensor, Y: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return Y.double() - weighted_affine_prediction(X, Y, weights)


def weighted_center(X: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    w = weights.double().to(X.device)
    w = w / w.sum()
    return X.double() - (w[:, None] * X.double()).sum(dim=0, keepdim=True)


def pca_project(X: torch.Tensor, n_components: int = 2) -> tuple[np.ndarray, np.ndarray]:
    coords, evr = _pca_project(X, n_components, return_evr=True)
    return coords.cpu().numpy(), evr.cpu().numpy()


def reference_pca(
    reference: torch.Tensor,
    blocks: list[torch.Tensor],
    n_components: int = 2,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Fit ordinary PCA on a reference point set, then project all blocks."""
    ref = reference.double()
    mean = ref.mean(dim=0, keepdim=True)
    ref_c = ref - mean
    _u, s, vt = torch.linalg.svd(ref_c, full_matrices=False)
    basis = vt[:n_components].T
    vals = s.square()
    evr = vals[:n_components] / vals.sum().clamp_min(1e-30)
    projected = [((X.double() - mean) @ basis).cpu().numpy() for X in blocks]
    return projected, evr.cpu().numpy()


def equalize_2d_axes(ax, points: np.ndarray, pad_frac: float = 0.08) -> None:
    mins = np.min(points, axis=0)
    maxs = np.max(points, axis=0)
    center = 0.5 * (mins + maxs)
    half = 0.5 * float(np.max(maxs - mins))
    if not np.isfinite(half) or half <= 0:
        half = 1.0
    half *= 1.0 + 2.0 * pad_frac
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_aspect("equal", adjustable="box")
    ax.set_box_aspect(1)


def orient_2d_to_directions(coords: np.ndarray) -> np.ndarray:
    """Rotate/reflection-align four token coordinates to physical dx,dy axes."""
    C = coords.astype(np.float64)
    C = C - C.mean(axis=0, keepdims=True)
    D = STEP_DIRS - STEP_DIRS.mean(axis=0, keepdims=True)
    u, _s, vt = np.linalg.svd(C.T @ D, full_matrices=False)
    return C @ (u @ vt)


def decompose_values(values: torch.Tensor, name: str) -> ValueDecomposition:
    V = values.double()
    grand = V.mean(dim=(0, 1))
    token = V.mean(dim=0) - grand
    position = V.mean(dim=1) - grand
    interaction = V - grand - token.unsqueeze(0) - position.unsqueeze(1)
    centered = V - grand
    ss_tot = centered.square().sum().item()
    ss_token = token.unsqueeze(0).expand_as(V).square().sum().item()
    ss_pos = position.unsqueeze(1).expand_as(V).square().sum().item()
    ss_int = interaction.square().sum().item()
    shares = {
        "token": ss_token / ss_tot,
        "position": ss_pos / ss_tot,
        "interaction": ss_int / ss_tot,
    }
    return ValueDecomposition(
        name=name,
        values=V,
        grand=grand,
        token=token,
        position=position,
        interaction=interaction,
        shares=shares,
        additive_r2=1.0 - ss_int / ss_tot,
    )


def token_position_means(v: torch.Tensor, tokens: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Return mean value for each (position, token) and max within-cell RMS."""
    n_pos = v.shape[1]
    means = []
    max_rms = 0.0
    for pos in range(n_pos):
        pos_rows = []
        for tok in range(4):
            mask = tokens[:, pos] == tok
            cell = v[mask, pos]
            mu = cell.mean(dim=0)
            pos_rows.append(mu)
            rms = (cell - mu).square().mean().sqrt().item()
            max_rms = max(max_rms, rms)
        means.append(torch.stack(pos_rows, dim=0))
    return torch.stack(means, dim=0), max_rms


def make_uniform_pattern(n_pos: int, device: torch.device) -> torch.Tensor:
    pattern = torch.zeros(n_pos, n_pos, dtype=torch.float64, device=device)
    for q in range(n_pos):
        pattern[q, : q + 1] = 1.0 / float(q + 1)
    return pattern


def cumulative_position_code(position_effect: torch.Tensor) -> torch.Tensor:
    numer = torch.cumsum(position_effect.double(), dim=0)
    denom = torch.arange(1, position_effect.shape[0] + 1, dtype=torch.float64).unsqueeze(1)
    return numer / denom


def time_average_token_code(tokens: torch.Tensor, token_effect: torch.Tensor) -> torch.Tensor:
    rows = token_effect[tokens.long()]
    numer = torch.cumsum(rows.double(), dim=1)
    denom = torch.arange(1, rows.shape[1] + 1, dtype=torch.float64).view(1, -1, 1)
    return numer / denom


def flatten_valid(X: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    return X.reshape(-1, X.shape[-1])[valid_mask.cpu()]


def collect(run_dir: Path, checkpoint: Path | None, device: str):
    cfg = yaml.safe_load(open(run_dir / "run_config.yaml"))
    mc = cfg["model_config"]
    pcfg = cfg["process_config"]
    nn_inputs, _gt_proj, valid_mask, disp, _ = compute_ground_truth(
        pcfg["top"],
        pcfg.get("holes", []) or [],
        pcfg.get("intentions", None),
        mc["n_ctx"],
        device,
    )
    checkpoint = checkpoint or find_final_checkpoint(run_dir)
    if checkpoint is None:
        raise FileNotFoundError(f"no numeric checkpoint in {run_dir}")

    model = load_model(cfg, checkpoint, device)
    hooks = {HOOK_V, HOOK_PATTERN, HOOK_Z, HOOK_ATTN_OUT}
    _logits, cache = model.run_with_cache(
        nn_inputs.int(),
        names_filter=lambda name: name in hooks,
    )

    v_head = cache[HOOK_V][..., 0, :].detach().cpu().double()
    pattern = cache[HOOK_PATTERN][:, 0].detach().cpu().double()
    z = cache[HOOK_Z][..., 0, :].detach().cpu().double()
    attn_out = cache[HOOK_ATTN_OUT].detach().cpu().double()
    tokens = nn_inputs.detach().cpu().long()
    valid = valid_mask.detach().cpu()
    disp_cpu = disp.detach().cpu()

    W_O = model.blocks[0].attn.W_O[0].detach().cpu().double()
    b_O = model.blocks[0].attn.b_O.detach().cpu().double()
    value_write = torch.einsum("btd,dm->btm", v_head, W_O)

    del model, cache
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return cfg, checkpoint, tokens, valid, disp_cpu, v_head, value_write, pattern, z, attn_out, W_O, b_O


def build_features(disp: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_walks, ctx_len, _ = disp.shape
    t = torch.arange(1, ctx_len + 1, dtype=torch.float64).unsqueeze(0).expand(n_walks, -1)
    x_over_t = disp[..., 0].double() / t
    y_over_t = disp[..., 1].double() / t
    X_xy = torch.stack([x_over_t, y_over_t], dim=-1).reshape(-1, 2)[valid]
    t_flat = t.reshape(-1)[valid]
    weights = equiv_weights_disp_len(disp)[0].reshape(-1)[valid].double()
    return X_xy, t_flat, weights


def mean_by_t(Y: torch.Tensor, t: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    out = []
    for value in sorted(torch.unique(t).tolist()):
        mask = t == value
        w = weights[mask]
        w = w / w.sum()
        out.append((w[:, None] * Y[mask].double()).sum(dim=0))
    return torch.stack(out, dim=0)


def compute_metrics(
    tokens: torch.Tensor,
    valid: torch.Tensor,
    disp: torch.Tensor,
    v_head: torch.Tensor,
    value_write: torch.Tensor,
    pattern: torch.Tensor,
    z: torch.Tensor,
    attn_out: torch.Tensor,
    W_O: torch.Tensor,
    b_O: torch.Tensor,
    head_dec: ValueDecomposition,
    write_dec: ValueDecomposition,
) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    n_pos = tokens.shape[1]
    uniform = make_uniform_pattern(n_pos, pattern.device)
    finite = torch.tril(torch.ones(n_pos, n_pos, dtype=torch.bool))
    mean_pattern = pattern.mean(dim=0)
    dev = pattern - uniform.unsqueeze(0)

    z_uniform = torch.einsum("qk,bkd->bqd", uniform, v_head)
    attn_uniform = torch.einsum("btd,dm->btm", z_uniform, W_O) + b_O

    X_xy, t_flat, weights = build_features(disp, valid)
    z_flat = flatten_valid(z, valid)
    z_uniform_flat = flatten_valid(z_uniform, valid)
    attn_flat = flatten_valid(attn_out, valid)
    attn_uniform_flat = flatten_valid(attn_uniform, valid)

    token_avg = time_average_token_code(tokens, write_dec.token)
    pos_avg = cumulative_position_code(write_dec.position)
    pos_avg_by_sample = pos_avg[torch.arange(n_pos).view(1, -1).expand(tokens.shape[0], -1)]
    token_avg_flat = flatten_valid(token_avg, valid)
    pos_avg_flat = flatten_valid(pos_avg_by_sample, valid)

    attn_resid_xy = weighted_residual(X_xy, attn_flat, weights)
    pos_centered = weighted_center(pos_avg_flat, weights)
    resid_centered = weighted_center(attn_resid_xy, weights)

    token_xy_hat = weighted_affine_prediction(X_xy, token_avg_flat, weights)
    attn_xy_hat = weighted_affine_prediction(X_xy, attn_flat, weights)
    pos_direct_r2 = weighted_r2(resid_centered, pos_centered, weights)

    metrics = {
        "attention_mean_abs_dev_from_uniform": float(dev[:, finite].abs().mean().item()),
        "attention_max_abs_dev_from_uniform": float(dev[:, finite].abs().max().item()),
        "attention_mean_std_across_sequences": float(pattern[:, finite].std(dim=0).mean().item()),
        "uniform_z_r2": weighted_r2(z_flat, z_uniform_flat, weights),
        "uniform_attn_out_r2": weighted_r2(attn_flat, attn_uniform_flat, weights),
        "token_avg_explained_by_x_over_t_y_over_t_r2": weighted_r2(token_avg_flat, token_xy_hat, weights),
        "attn_out_explained_by_x_over_t_y_over_t_r2": weighted_r2(attn_flat, attn_xy_hat, weights),
        "attn_xy_residual_direct_position_avg_r2": pos_direct_r2,
        "head_value_additive_r2": head_dec.additive_r2,
        "head_value_token_share": head_dec.shares["token"],
        "head_value_position_share": head_dec.shares["position"],
        "head_value_interaction_share": head_dec.shares["interaction"],
        "write_value_additive_r2": write_dec.additive_r2,
        "write_value_token_share": write_dec.shares["token"],
        "write_value_position_share": write_dec.shares["position"],
        "write_value_interaction_share": write_dec.shares["interaction"],
    }
    tensors = {
        "mean_pattern": mean_pattern,
        "uniform_pattern": uniform,
        "attn_resid_xy": attn_resid_xy,
        "pos_avg": pos_avg,
        "pos_avg_flat": pos_avg_flat,
        "t_flat": t_flat,
        "weights": weights,
    }
    return metrics, tensors


def light_grid(ax, axis: str = "both") -> None:
    ax.set_axisbelow(True)
    ax.grid(True, axis=axis, color="#eeeeee", linewidth=0.6, zorder=0)


def scatter_token_points(ax, coords: np.ndarray, s: float = 36.0) -> None:
    for tok, (label, color) in enumerate(zip(TOKEN_LABELS, TOKEN_COLORS)):
        ax.scatter(coords[tok, 0], coords[tok, 1], s=s, color=color, edgecolor="white", linewidth=0.6, zorder=3)
        ax.annotate(
            label,
            xy=(coords[tok, 0], coords[tok, 1]),
            xytext=(3, -3),
            textcoords="offset points",
            color=color,
            fontsize=7.5,
            ha="left",
            va="top",
            zorder=4,
        )
    ax.axhline(0, color="#dddddd", linewidth=0.7, zorder=0)
    ax.axvline(0, color="#dddddd", linewidth=0.7, zorder=0)


def plot_summary(
    out_prefix: Path,
    checkpoint: Path,
    metrics: dict[str, float],
    tensors: dict[str, torch.Tensor],
    write_dec: ValueDecomposition,
) -> None:
    fig = plt.figure(figsize=(7.65, 2.85))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.0], wspace=0.56)

    ax = fig.add_subplot(gs[0, 0])
    mean_pattern = tensors["mean_pattern"].numpy()
    masked = np.ma.masked_where(np.triu(np.ones_like(mean_pattern, dtype=bool), k=1), mean_pattern)
    im = ax.imshow(masked, cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.set_title(r"$\bf{A}$  Uniform attention")
    ax.set_xlabel("key position")
    ax.set_ylabel("query position")
    ax.set_xticks(range(mean_pattern.shape[0]))
    ax.set_yticks(range(mean_pattern.shape[0]))
    ax.set_xticklabels(range(1, mean_pattern.shape[0] + 1))
    ax.set_yticklabels(range(1, mean_pattern.shape[0] + 1))
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.025)
    cbar.outline.set_visible(False)
    ax.set_box_aspect(1)

    ax = fig.add_subplot(gs[0, 1])
    token_coords, token_evr = pca_project(write_dec.token, n_components=2)
    token_coords = orient_2d_to_directions(token_coords)
    scatter_token_points(ax, token_coords)
    ax.plot(token_coords[[0, 1], 0], token_coords[[0, 1], 1], color="#999999", linewidth=0.8, zorder=1)
    ax.plot(token_coords[[2, 3], 0], token_coords[[2, 3], 1], color="#999999", linewidth=0.8, zorder=1)
    ax.set_title(r"$\bf{B}$  Token code")
    ax.set_xlabel(f"PC1 ({100 * token_evr[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({100 * token_evr[1]:.1f}%)")
    equalize_2d_axes(ax, token_coords, pad_frac=0.18)
    light_grid(ax)

    ax = fig.add_subplot(gs[0, 2])
    t = tensors["t_flat"]
    weights = tensors["weights"]
    attn_resid_centered = weighted_center(tensors["attn_resid_xy"], weights)
    pos_avg_centered = weighted_center(tensors["pos_avg_flat"], weights)
    emp_hd = mean_by_t(attn_resid_centered, t, weights)
    pred_hd = mean_by_t(pos_avg_centered, t, weights)
    projected, evr = reference_pca(emp_hd, [emp_hd, pred_hd], n_components=2)
    emp, pred = projected
    cmap = mpl.colormaps["viridis"]
    norm = mpl.colors.Normalize(vmin=1, vmax=emp.shape[0])
    ax.plot(pred[:, 0], pred[:, 1], "-", color="#222222", linewidth=1.15, label="main-effect average", zorder=2)
    ax.scatter(pred[:, 0], pred[:, 1], c=np.arange(1, pred.shape[0] + 1), cmap=cmap, norm=norm, s=24, marker="s", edgecolor="white", linewidth=0.45, zorder=3)
    ax.plot(emp[:, 0], emp[:, 1], "--", color="#D55E00", linewidth=1.25, label="attention residual", zorder=4)
    ax.scatter(emp[:, 0], emp[:, 1], facecolors="none", edgecolors="#D55E00", s=42, linewidth=0.9, zorder=5)
    for i, (x, y) in enumerate(emp, start=1):
        ax.annotate(
            f"{i}",
            xy=(x, y),
            xytext=(-1.5, 8.5),
            textcoords="offset points",
            fontsize=6.6,
            ha="right",
            va="top",
            zorder=8,
            # bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=0.25),
        )
    ax.set_title(r"$\bf{C}$  Time-averaged position code")
    ax.set_xlabel(f"centroid PC1 ({100 * evr[0]:.1f}%)")
    ax.set_ylabel(f"centroid PC2 ({100 * evr[1]:.1f}%)")
    equalize_2d_axes(ax, np.vstack([pred, emp]))
    ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(20))
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(20))
    light_grid(ax)
    ax.legend(frameon=False, fontsize=6.8, loc="lower right", handlelength=1.5)

    out_png = out_prefix.with_name(out_prefix.name + "_summary.png")
    out_pdf = out_png.with_suffix(".pdf")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=330, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")
    print(f"Saved {out_pdf}")


def plot_value_codes(
    out_prefix: Path,
    head_dec: ValueDecomposition,
    write_dec: ValueDecomposition,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(8.3, 4.85), constrained_layout=True)
    rows = [(head_dec, "head values $v$"), (write_dec, "value writes $vW_O$")]
    share_keys = ["token", "position", "interaction"]
    share_labels = ["token\nmain effect", "position\nmain effect", "token-position\ninteraction"]
    share_colors = ["#4C78A8", "#72B7B2", "#BAB0AC"]

    for row_idx, (dec, row_label) in enumerate(rows):
        n_pos = dec.values.shape[0]

        ax = axes[row_idx, 0]
        token_coords, token_evr = pca_project(dec.token, n_components=2)
        token_coords = orient_2d_to_directions(token_coords)
        scatter_token_points(ax, token_coords, s=34)
        ax.plot(token_coords[[0, 1], 0], token_coords[[0, 1], 1], color="#999999", linewidth=0.75)
        ax.plot(token_coords[[2, 3], 0], token_coords[[2, 3], 1], color="#999999", linewidth=0.75)
        ax.set_title("token main effect")
        ax.set_xlabel(f"PC1 ({100 * token_evr[0]:.1f}%)")
        ax.set_ylabel(f"{row_label}\nPC2 ({100 * token_evr[1]:.1f}%)")
        light_grid(ax)
        ax.set_aspect("equal", adjustable="datalim")

        ax = axes[row_idx, 2]
        vals = [dec.shares[key] for key in share_keys]
        ax.bar(share_labels, vals, color=share_colors, width=0.62)
        for x, value in enumerate(vals):
            ax.text(x, value + 0.018, f"{100 * value:.2g}%", ha="center", va="bottom", fontsize=6.8)
        ax.set_ylim(0.0, 1.0)
        ax.set_title("variance decomposition")
        ax.set_ylabel("share of centered variance")
        light_grid(ax, axis="y")

        ax = axes[row_idx, 1]
        pos_coords, pos_evr = pca_project(dec.position, n_components=2)
        pos = np.arange(1, n_pos + 1)
        ax.plot(pos, pos_coords[:, 0], "-o", color="#4C78A8", markersize=3.5, linewidth=1.0, label=f"PC1 ({100 * pos_evr[0]:.1f}%)")
        ax.plot(pos, pos_coords[:, 1], "-o", color="#F58518", markersize=3.5, linewidth=1.0, label=f"PC2 ({100 * pos_evr[1]:.1f}%)")
        ax.axhline(0.0, color="#dddddd", linewidth=0.7)
        ax.set_title("position main effect")
        ax.set_xlabel("source position")
        ax.set_ylabel("coordinate")
        ax.set_xticks(pos)
        light_grid(ax)
        if row_idx == 0:
            ax.legend(frameon=False, fontsize=6.8, loc="best", handlelength=1.5)

    out_png = out_prefix.with_name(out_prefix.name + "_value_codes.png")
    out_pdf = out_png.with_suffix(".pdf")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=330, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")
    print(f"Saved {out_pdf}")


def save_metrics(path: Path, metrics: dict[str, float], checkpoint: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["checkpoint", "metric", "value"])
        writer.writeheader()
        for key, value in sorted(metrics.items()):
            writer.writerow({"checkpoint": checkpoint.name, "metric": key, "value": value})
    print(f"Saved {path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-prefix", type=Path, default=DEFAULT_OUT_PREFIX)
    p.add_argument("--metrics-out", type=Path, default=DEFAULT_METRICS)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(DEFAULT_RUN_DIR)
    run_dir = run_dir if run_dir.is_absolute() else ROOT / run_dir
    checkpoint = None
    out_prefix = args.out_prefix if args.out_prefix.is_absolute() else ROOT / args.out_prefix
    metrics_out = args.metrics_out if args.metrics_out.is_absolute() else ROOT / args.metrics_out

    (
        _cfg,
        checkpoint,
        tokens,
        valid,
        disp,
        v_head,
        value_write,
        pattern,
        z,
        attn_out,
        W_O,
        b_O,
    ) = collect(run_dir, checkpoint, args.device)

    head_values, head_cell_rms = token_position_means(v_head, tokens)
    write_values, write_cell_rms = token_position_means(value_write, tokens)
    head_dec = decompose_values(head_values, "head_values")
    write_dec = decompose_values(write_values, "value_writes")

    metrics, tensors = compute_metrics(
        tokens,
        valid,
        disp,
        v_head,
        value_write,
        pattern,
        z,
        attn_out,
        W_O,
        b_O,
        head_dec,
        write_dec,
    )
    metrics["head_value_max_within_token_position_rms"] = head_cell_rms
    metrics["write_value_max_within_token_position_rms"] = write_cell_rms

    plot_summary(out_prefix, checkpoint, metrics, tensors, write_dec)
    plot_value_codes(out_prefix, head_dec, write_dec)
    save_metrics(metrics_out, metrics, checkpoint)

    print("\nKey metrics")
    for key in [
        "attention_mean_abs_dev_from_uniform",
        "attention_max_abs_dev_from_uniform",
        "uniform_attn_out_r2",
        "write_value_additive_r2",
        "write_value_token_share",
        "write_value_position_share",
        "write_value_interaction_share",
        "token_avg_explained_by_x_over_t_y_over_t_r2",
        "attn_xy_residual_direct_position_avg_r2",
    ]:
        print(f"{key}: {metrics[key]:.8f}")


if __name__ == "__main__":
    main()
