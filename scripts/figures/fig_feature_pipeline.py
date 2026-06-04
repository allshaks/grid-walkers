
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from transformer_lens import HookedTransformer, HookedTransformerConfig

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lattice_walk_repro.analysis.features import (  # noqa: E402
    build_features,
    build_state_ids,
    centered_logits,
    pca_project as _pca_project,
    state_mean_features,
)
from lattice_walk_repro.plot_utils import equalize_3d  # noqa: E402
from lattice_walk_repro.analysis.ground_truth import compute_ground_truth  # noqa: E402
from scripts._shared.run_selections import (  # noqa: E402
    parse_d_heads,
    resolve_run_dir,
    specs_for_preset,
)

OUT_DIR = ROOT / "results/predictive_transform_grouped_pipeline_no_softmax"

GROUP_DISPLAY = {
    "V1": "Walker L",
    "V2": "Walker D",
    "V3-2L": "Walker O-2L",
}

CAMERA_STAGE_LABELS = {
    "resid_mid[0]": "Post-attention",
    "LN2[0]": "LayerNorm 2",
    "resid_post[0]": "Post-MLP",
    "LN_final": "Final LayerNorm",
    "output logits": "Centered logits",
}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7,
    "axes.titlesize": 7.4,
    "axes.labelsize": 6.5,
    "xtick.labelsize": 5.5,
    "ytick.labelsize": 5.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
})


# ============================================================================
# Layer-0 resid_mid state means, joint feature-basis fit, synthetic grids
# ============================================================================

def final_checkpoint(run_dir: Path) -> Path:
    pts = list(run_dir.glob("*.pt"))
    if not pts:
        raise FileNotFoundError(f"No checkpoints in {run_dir}")
    return max(pts, key=lambda p: int(p.stem) if p.stem.isdigit() else -1)


def load_model_from_run(run_dir: Path) -> tuple[HookedTransformer, dict, Path]:
    with open(run_dir / "run_config.yaml") as f:
        run_config = yaml.safe_load(f)
    cfg = dict(run_config["model_config"])
    cfg["dtype"] = torch.float32
    cfg["device"] = "cpu"
    cfg["d_vocab"] = 4
    model = HookedTransformer(HookedTransformerConfig(**cfg))
    ckpt = final_checkpoint(run_dir)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    return model, run_config, ckpt


@torch.no_grad()
def collect_resid_mid0_state_means(
    model: HookedTransformer,
    run_config: dict,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    pcfg = run_config["process_config"]
    n_ctx = int(run_config["model_config"]["n_ctx"])
    nn_inputs, _gt, valid_mask, disp, n_support = compute_ground_truth(
        int(pcfg["top"]),
        pcfg.get("holes", []) or [],
        pcfg.get("intentions", None),
        n_ctx,
        device,
    )
    hook = "blocks.0.hook_resid_mid"
    _, cache = model.run_with_cache(
        nn_inputs.int(),
        prepend_bos=False,
        return_type=None,
        names_filter=lambda name: name == hook,
    )
    acts = cache[hook].reshape(-1, model.cfg.d_model).cpu()
    A = acts[valid_mask.cpu()]
    feat = build_features(disp.cpu(), n_ctx - 1)
    F = torch.stack([feat["x/t"], feat["y/t"], feat["log(t)"]], dim=1)[valid_mask.cpu()]
    ids = build_state_ids(disp.cpu(), n_ctx - 1)[valid_mask.cpu()]
    S, unique_ids = state_mean_features(A, ids)
    F_state, unique_ids_f = state_mean_features(F, ids)
    assert torch.equal(unique_ids, unique_ids_f)
    meta = {
        "n_support": n_support,
        "n_valid_prefixes": int(valid_mask.sum().item()),
        "n_states": int(S.shape[0]),
    }
    return S.numpy().astype(np.float64), F_state.numpy().astype(np.float64), unique_ids.numpy(), meta


def joint_fit_basis(S: np.ndarray, F: np.ndarray) -> dict:
    F_c = F - F.mean(axis=0, keepdims=True)
    X = np.column_stack([F_c, np.ones(F_c.shape[0])])
    beta = np.linalg.pinv(X) @ S
    B = beta[:-1]
    intercept = beta[-1]
    pred = F_c @ B + intercept
    ss_tot = np.sum((S - S.mean(axis=0, keepdims=True)) ** 2)
    ss_res = np.sum((S - pred) ** 2)
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    D = B / np.clip(np.linalg.norm(B, axis=1, keepdims=True), 1e-12, None)
    G = D @ D.T
    eigvals, eigvecs = np.linalg.eigh(G)
    eigvals = np.clip(eigvals, 1e-12, None)
    Q = (eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T) @ D
    for i in range(3):
        if np.dot(Q[i], D[i]) < 0:
            Q[i] *= -1

    raw_cos = D @ D.T
    ortho_cos = Q @ Q.T
    alignment = np.sum(Q * D, axis=1)
    return {
        "B": B,
        "intercept": intercept,
        "Q": Q,
        "r2": float(r2),
        "raw_cos": raw_cos,
        "ortho_cos": ortho_cos,
        "alignment": alignment,
    }


def coordinate_ranges(coords: np.ndarray, n_log_slices: int) -> tuple[list[np.ndarray], dict]:
    ranges = []
    rows = []
    names = ["x_over_t", "y_over_t", "log_t"]
    for i, name in enumerate(names):
        lo = float(coords[:, i].min())
        hi = float(coords[:, i].max())
        width = hi - lo
        if i < 2:
            pad = 0.05 * width
            vals = np.linspace(lo - pad, hi + pad, 21)
            rows.append({"axis": name, "min": lo, "max": hi, "plot_min": lo - pad, "plot_max": hi + pad})
        else:
            pad = 0.05 * width
            vals = np.linspace(lo - pad, hi + pad, n_log_slices)
            rows.append({"axis": name, "min": lo, "max": hi, "plot_min": lo - pad, "plot_max": hi + pad})
        ranges.append(vals)
    return ranges, {"ranges": rows}


def make_synthetic_grid(center: np.ndarray, Q: np.ndarray, ranges: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    gx, gy, gz = np.meshgrid(ranges[0], ranges[1], ranges[2], indexing="xy")
    coords = np.column_stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)])
    points = center + coords @ Q
    return points.astype(np.float64), coords.astype(np.float64)


def pca_project(points: np.ndarray) -> np.ndarray:
    return _pca_project(torch.as_tensor(points), 3).numpy()


def explained_variance(points: np.ndarray) -> tuple[np.ndarray, float]:
    centered = points - points.mean(axis=0, keepdims=True)
    s = np.linalg.svd(centered, compute_uv=False)
    vals = s * s
    ratios = vals / vals.sum()
    return ratios[:3], float(ratios[:3].sum())


@torch.no_grad()
def transform_single_layer_readout(
    model,
    resid_mid0: np.ndarray,
    batch_size: int = 4096,
    center_output_logits: bool = True,
) -> dict[str, np.ndarray]:
    block0 = model.blocks[0]
    chunks: dict[str, list[np.ndarray]] = {k: [] for k in ["ln2_0", "resid_post_0", "ln_final", "logits"]}
    for start in range(0, len(resid_mid0), batch_size):
        batch = torch.tensor(resid_mid0[start : start + batch_size, None, :], dtype=torch.float32)
        ln2_0 = block0.ln2(batch)
        resid_post_0 = batch + block0.mlp(ln2_0)
        ln_final = model.ln_final(resid_post_0)
        logits = model.unembed(ln_final)
        logit_values = centered_logits(logits) if center_output_logits else logits
        chunks["ln2_0"].append(ln2_0[:, 0, :].cpu().numpy())
        chunks["resid_post_0"].append(resid_post_0[:, 0, :].cpu().numpy())
        chunks["ln_final"].append(ln_final[:, 0, :].cpu().numpy())
        chunks["logits"].append(logit_values[:, 0, :].cpu().numpy())
    return {k: np.concatenate(v, axis=0).astype(np.float64) for k, v in chunks.items()}


@torch.no_grad()
def transform_two_layer_readout(
    model,
    resid_mid0: np.ndarray,
    batch_size: int = 4096,
    center_output_logits: bool = True,
) -> dict[str, np.ndarray]:
    block0 = model.blocks[0]
    block1 = model.blocks[1]
    keys = ["ln2_0", "resid_post_0", "ln1_1", "resid_mid_1", "ln2_1", "resid_post_1", "ln_final", "logits"]
    chunks: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    for start in range(0, len(resid_mid0), batch_size):
        batch = torch.tensor(resid_mid0[start : start + batch_size, None, :], dtype=torch.float32)
        ln2_0 = block0.ln2(batch)
        resid_post_0 = batch + block0.mlp(ln2_0)

        # This is a one-position synthetic continuation through layer 1: the
        # synthetic current-token residual is the only key/value context.
        ln1_1 = block1.ln1(resid_post_0)
        attn_1 = block1.attn(ln1_1, ln1_1, ln1_1)
        resid_mid_1 = resid_post_0 + attn_1
        ln2_1 = block1.ln2(resid_mid_1)
        resid_post_1 = resid_mid_1 + block1.mlp(ln2_1)
        ln_final = model.ln_final(resid_post_1)
        logits = model.unembed(ln_final)
        logit_values = centered_logits(logits) if center_output_logits else logits

        for name, tensor in [
            ("ln2_0", ln2_0),
            ("resid_post_0", resid_post_0),
            ("ln1_1", ln1_1),
            ("resid_mid_1", resid_mid_1),
            ("ln2_1", ln2_1),
            ("resid_post_1", resid_post_1),
            ("ln_final", ln_final),
            ]:
            chunks[name].append(tensor[:, 0, :].cpu().numpy())
        chunks["logits"].append(logit_values[:, 0, :].cpu().numpy())
    return {k: np.concatenate(v, axis=0).astype(np.float64) for k, v in chunks.items()}


def draw_grid_stack(ax, coords: np.ndarray, grid_n: int, n_slices: int, cmap, norm, topdown: bool = False) -> None:
    coords4 = coords.reshape(grid_n, grid_n, n_slices, 3)
    for k in range(n_slices):
        color = cmap(norm(k))
        for i in range(0, grid_n, 2):
            line = coords4[i, :, k, :]
            ax.plot(line[:, 0], line[:, 1], line[:, 2], color=color, lw=0.58, alpha=0.76)
        for j in range(0, grid_n, 2):
            line = coords4[:, j, k, :]
            ax.plot(line[:, 0], line[:, 1], line[:, 2], color=color, lw=0.58, alpha=0.76)
        corners = coords4[[0, 0, -1, -1], [0, -1, 0, -1], k, :]
        ax.scatter(corners[:, 0], corners[:, 1], corners[:, 2], color=color, s=5.5, alpha=0.95)
    equalize_3d(ax, coords, half_scale=0.55)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_zlabel("")
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])
    ax.tick_params(length=0, pad=-5)
    ax.view_init(elev=84, azim=-90) if topdown else ax.view_init(elev=22, azim=-58)


def orient_pca_to_features(coords: np.ndarray, feature_coords: np.ndarray) -> np.ndarray:
    oriented = coords.copy()
    ref = feature_coords - feature_coords.mean(axis=0, keepdims=True)
    out = oriented - oriented.mean(axis=0, keepdims=True)
    # Keep the visually dominant cone direction consistent: PC1 increases
    # with the fitted log(t) coordinate whenever that correlation is defined.
    targets = [2, 0, 1]
    for axis, target in enumerate(targets):
        score = float(np.dot(out[:, axis], ref[:, target]))
        if score < 0:
            oriented[:, axis] *= -1.0
            out[:, axis] *= -1.0
    return oriented


def stage_coords(
    points: np.ndarray,
    explicit: np.ndarray | None = None,
    feature_coords: np.ndarray | None = None,
) -> np.ndarray:
    if explicit is not None:
        return explicit
    coords = pca_project(points)
    if feature_coords is not None:
        coords = orient_pca_to_features(coords, feature_coords)
    return coords


def ev_rows(group: str, label: str, stage_labels: list[str], stage_points: list[np.ndarray]) -> list[dict[str, object]]:
    rows = []
    for stage, points in zip(stage_labels, stage_points):
        ratios, cum3 = explained_variance(points)
        rows.append({
            "group": group,
            "label": label,
            "stage": stage,
            "pc1_ev": ratios[0],
            "pc2_ev": ratios[1],
            "pc3_ev": ratios[2],
            "cum3_ev": cum3,
        })
    return rows


def display_label(group: str, label: str) -> str:
    label = label.replace("V1", "Walker L")
    label = label.replace("V2", "Walker D")
    label = label.replace("V3 2L", "Walker O 2L")
    label = label.replace("V3-2L", "Walker O-2L")
    return label if label != group else GROUP_DISPLAY.get(group, group)


def infer_d_head(*texts: str) -> int | None:
    for text in texts:
        match = re.search(r"\bDH\s*(\d+)\b", text)
        if match:
            return int(match.group(1))
    return None


def prepare_run(
    sweep: str,
    run_name: str,
    group: str,
    label: str,
    n_log_slices: int,
    selected_runs_root: str,
    center_output_logits: bool,
) -> dict[str, object]:
    run_dir = resolve_run_dir(ROOT, selected_runs_root, sweep, run_name)
    model, run_config, ckpt = load_model_from_run(run_dir)
    S, F, _ids, state_meta = collect_resid_mid0_state_means(model, run_config, device="cpu")
    fit = joint_fit_basis(S, F)
    coords = (S - fit["intercept"]) @ fit["Q"].T
    ranges, _range_meta = coordinate_ranges(coords, n_log_slices)
    synthetic_mid, feature_coords = make_synthetic_grid(fit["intercept"], fit["Q"], ranges)

    if group in {"V1", "V2"}:
        transformed = transform_single_layer_readout(
            model,
            synthetic_mid,
            center_output_logits=center_output_logits,
        )
        stage_labels = [
            "resid_mid[0]",
            "LN2[0]",
            "resid_post[0]",
            "LN_final",
            "output logits",
        ]
        stage_points = [
            synthetic_mid,
            transformed["ln2_0"],
            transformed["resid_post_0"],
            transformed["ln_final"],
            transformed["logits"],
        ]
        explicit_coords = [feature_coords, None, None, None, None]
    elif group == "V3-2L":
        transformed = transform_two_layer_readout(
            model,
            synthetic_mid,
            center_output_logits=center_output_logits,
        )
        stage_labels = [
            "resid_mid[0]",
            "LN2[0]",
            "resid_post[0]",
            "LN1[1]",
            "resid_mid[1]",
            "LN2[1]",
            "resid_post[1]",
            "LN_final",
            "output logits",
        ]
        stage_points = [
            synthetic_mid,
            transformed["ln2_0"],
            transformed["resid_post_0"],
            transformed["ln1_1"],
            transformed["resid_mid_1"],
            transformed["ln2_1"],
            transformed["resid_post_1"],
            transformed["ln_final"],
            transformed["logits"],
        ]
        explicit_coords = [feature_coords] + [None] * (len(stage_labels) - 1)
    else:
        raise ValueError(group)

    row = {
        "group": group,
        "label": label,
        "d_head": infer_d_head(run_name, label),
        "run_dir": str(run_dir),
        "checkpoint": str(ckpt),
        "center_output_logits": bool(center_output_logits),
        "fit_r2": fit["r2"],
        "log_axis_plot_min": float(ranges[2].min()),
        "log_axis_plot_max": float(ranges[2].max()),
        **state_meta,
    }
    del model
    stage_ev = ev_rows(group, label, stage_labels, stage_points)
    return {
        "row": row,
        "grid_n": len(ranges[0]),
        "n_slices": len(ranges[2]),
        "stage_labels": stage_labels,
        "stage_points": stage_points,
        "stage_coords": [stage_coords(p, c, feature_coords) for p, c in zip(stage_points, explicit_coords)],
        "ev": stage_ev,
        "stage_ev3": [float(ev["cum3_ev"]) for ev in stage_ev],
    }


def plot_group(group: str, runs: list[dict[str, object]], out_dir: Path, topdown: bool = False) -> Path:
    n_rows = len(runs)
    stage_labels = runs[0]["stage_labels"]
    n_cols = len(stage_labels)
    fig_w = 2.05 * n_cols + 0.55
    fig_h = 2.35 * n_rows + 0.55
    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.subplots_adjust(left=0.055, right=0.995, top=0.88, bottom=0.14, wspace=0.01, hspace=0.08)
    cmap = plt.get_cmap("turbo")
    norm = plt.Normalize(0, runs[0]["n_slices"] - 1)

    for r, run in enumerate(runs):
        row = run["row"]
        row_label = "{}\nR2={:.3f}\nlog range={:.1f}..{:.1f}".format(
            display_label(row["group"], row["label"]),
            row["fit_r2"],
            row["log_axis_plot_min"],
            row["log_axis_plot_max"],
        )
        for c, (stage_label, coords) in enumerate(zip(run["stage_labels"], run["stage_coords"]), start=1):
            ax = fig.add_subplot(n_rows, n_cols, r * n_cols + c, projection="3d")
            draw_grid_stack(ax, coords, run["grid_n"], run["n_slices"], cmap, norm, topdown=topdown)
            if r == 0:
                ax.set_title(stage_label, pad=1.5, fontsize=7.6)
            if c == 1:
                ax.text2D(-0.18, 0.50, row_label, transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=7.0)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=fig.axes, location="bottom", shrink=0.34, pad=0.018, ticks=[0, (runs[0]["n_slices"] - 1) / 2, runs[0]["n_slices"] - 1])
    cbar.ax.set_xticklabels(["low", "mid", "high"])
    cbar.set_label("coordinate along fitted log(t) direction; numeric range is row-specific")
    view = "topdown" if topdown else "angled"
    title = f"{GROUP_DISPLAY.get(group, group)}: synthetic layer-0 feature-basis pipeline"
    if group == "V3-2L":
        title = "Walker O-2L: synthetic layer-0 feature-basis pipeline through layer 1"
    fig.suptitle(title, fontsize=10)
    out = out_dir / "{}_grouped_pipeline_{}.png".format(group.replace("-", "_"), view)
    fig.savefig(out, dpi=320, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return out


def camera_stage_label(stage_label: str, center_output_logits: bool) -> str:
    if stage_label == "output logits" and not center_output_logits:
        return "Output logits"
    return CAMERA_STAGE_LABELS.get(stage_label, stage_label)


def plot_camera_ready_ld(runs: list[dict[str, object]], out_dir: Path, filename: str) -> Path:
    if len(runs) != 2:
        raise ValueError(f"camera-ready Walker L/D plot expects exactly 2 runs, got {len(runs)}")
    stage_labels = runs[0]["stage_labels"]
    if any(run["stage_labels"] != stage_labels for run in runs):
        raise ValueError("camera-ready Walker L/D plot requires matching stage labels")

    n_rows = len(runs)
    n_cols = len(stage_labels)
    fig = plt.figure(figsize=(7.35, 3.35))
    fig.subplots_adjust(left=0.075, right=0.995, top=0.865, bottom=0.145, wspace=-0.06, hspace=-0.10)
    cmap = plt.get_cmap("turbo")
    norm = plt.Normalize(0, runs[0]["n_slices"] - 1)

    for r, run in enumerate(runs):
        row = run["row"]
        row_label = GROUP_DISPLAY.get(row["group"], display_label(row["group"], row["label"]))
        for c, (stage_label, coords, stage_ev3) in enumerate(
            zip(run["stage_labels"], run["stage_coords"], run["stage_ev3"]),
            start=1,
        ):
            ax = fig.add_subplot(n_rows, n_cols, r * n_cols + c, projection="3d")
            draw_grid_stack(ax, coords, run["grid_n"], run["n_slices"], cmap, norm, topdown=False)
            ax.text2D(
                0.035,
                0.94,
                "PCA EV$_3$={:.3f}".format(stage_ev3),
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=6.1,
                bbox={"facecolor": "white", "edgecolor": "0.86", "linewidth": 0.35, "alpha": 0.82, "pad": 1.5},
            )
            if r == 0:
                ax.set_title(
                    camera_stage_label(stage_label, bool(row.get("center_output_logits", True))),
                    pad=1.5,
                    fontsize=7.4,
                )
            if c == 1:
                ax.text2D(
                    -0.15,
                    0.50,
                    row_label,
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=7.2,
                )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(
        sm,
        ax=fig.axes,
        location="bottom",
        shrink=0.34,
        pad=0.02,
        ticks=[0, (runs[0]["n_slices"] - 1) / 2, runs[0]["n_slices"] - 1],
    )
    cbar.ax.set_xticklabels(["low", "mid", "high"])
    cbar.set_label("Fitted log-time coordinate")
    fig.suptitle("Layerwise Transformation of Fitted Feature Grids", fontsize=9.2)

    out = out_dir / f"{filename}.png"
    fig.savefig(out, dpi=360, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(OUT_DIR))
    p.add_argument("--run-preset", default="adamw-nowd", choices=["paper", "adamw-nowd"],
                   help="Named run selection. Use paper to reproduce the legacy pre-AdamW table.")
    p.add_argument("--camera-ready-ld", action="store_true",
                   help="Write one angled camera-ready figure with Walker L and Walker D rows at d_head=64.")
    p.add_argument("--camera-ready-name", default="fig_pipeline_angled",
                   help="Basename for --camera-ready-ld output.")
    p.add_argument("--skip-individual", action="store_true",
                   help="With --camera-ready-ld, skip the legacy per-group angled/topdown outputs.")
    p.add_argument("--raw-logits", action="store_false", dest="center_output_logits",
                   help="Use raw output logits instead of subtracting each logit vector's component mean.")
    p.set_defaults(center_output_logits=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    d_heads = [64] if args.camera_ready_ld else parse_d_heads("8,16,32,64,128")
    run_specs = specs_for_preset("layer0", args.run_preset, d_heads)
    if args.camera_ready_ld:
        run_specs = [
            spec for spec in run_specs
            if spec[2] in {"V1", "V2"} and infer_d_head(spec[1], spec[3]) == 64
        ]
    groups: dict[str, list[tuple[str, str, str, str]]] = {"V1": [], "V2": [], "V3-2L": []}
    for spec in run_specs:
        sweep, run_name, group, label = spec
        if group not in groups:
            raise ValueError(f"unsupported group {group!r} for grouped pipeline")
        groups[group].append(spec)
    if args.camera_ready_ld:
        selected_groups = {"V1", "V2"}
    else:
        selected_groups = set(groups)

    manifest = []
    ev_all = []
    prepared_by_group: dict[str, list[dict[str, object]]] = {}
    print(f"[selection] {len(run_specs)} runs from {args.run_preset}", flush=True)
    for group, specs in groups.items():
        if group not in selected_groups:
            continue
        if not specs:
            continue
        prepared = []
        for sweep, run_name, run_group, label in specs:
            print(f"Loading {label}", flush=True)
            run = prepare_run(
                sweep,
                run_name,
                run_group,
                label,
                7,
                "data/selected_runs",
                args.center_output_logits,
            )
            row = run["row"]
            print("  fit R2={:.4f}; log range=[{:.2f}, {:.2f}]".format(row["fit_r2"], row["log_axis_plot_min"], row["log_axis_plot_max"]), flush=True)
            prepared.append(run)
            ev_all.extend(run["ev"])
            manifest.append(row)
        prepared_by_group[group] = prepared
        if not (args.camera_ready_ld and args.skip_individual):
            angled = plot_group(group, prepared, out_dir, topdown=False)
            topdown = plot_group(group, prepared, out_dir, topdown=True)
            print(f"Wrote {angled}")
            print(f"Wrote {topdown}")

    if args.camera_ready_ld:
        camera_runs = []
        for group in ["V1", "V2"]:
            group_runs = prepared_by_group.get(group, [])
            if len(group_runs) != 1:
                raise ValueError(f"--camera-ready-ld expected exactly one d_head=64 run for {group}, got {len(group_runs)}")
            camera_runs.append(group_runs[0])
        camera = plot_camera_ready_ld(camera_runs, out_dir, args.camera_ready_name)
        print(f"Wrote {camera}")

    pd.DataFrame(manifest).to_csv(out_dir / "manifest.csv", index=False)
    pd.DataFrame(ev_all).to_csv(out_dir / "pipeline_explained_variance.csv", index=False)


if __name__ == "__main__":
    main()
