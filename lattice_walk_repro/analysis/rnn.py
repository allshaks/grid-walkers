"""RNN run loading + cross-validated decode R² for the RNN comparison analysis.

Rebuilds a recurrent model from a run config + checkpoint, caches its per-layer
hidden states and logits alongside the ground-truth target, and scores how
linearly a target decodes from activations (held-out cross-validated OLS). Used
by the RNN cache/figure scripts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml

from lattice_walk_repro.rnn_models import build_recurrent_model
from lattice_walk_repro.analysis.ground_truth import compute_ground_truth
from lattice_walk_repro.analysis.model_loading import find_final_checkpoint


def decode_cv_ols(A: torch.Tensor, Y: torch.Tensor, n_folds: int = 10, seed: int = 0) -> float:
    """Held-out state-class affine R² for decoding Y from activations A, via
    cross-validated ordinary least squares (no regularization). The per-fold
    intercept is fit on the training mean and applied to the held-out fold.
    """
    A = A.double()
    Y = Y.double()
    n = A.shape[0]
    n_folds = max(2, min(int(n_folds), n))
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), n_folds)
    ss_res = 0.0
    ss_tot = 0.0
    all_idx = np.arange(n)

    for test_np in folds:
        if len(test_np) == 0:
            continue
        test = torch.from_numpy(test_np.astype(np.int64))
        train_mask = np.ones(n, dtype=bool)
        train_mask[test_np] = False
        train = torch.from_numpy(all_idx[train_mask].astype(np.int64))

        A_train = A[train]
        Y_train = Y[train]
        A_test = A[test]
        Y_test = Y[test]

        A_mean = A_train.mean(dim=0, keepdim=True)
        Y_mean = Y_train.mean(dim=0, keepdim=True)
        A_train_c = A_train - A_mean
        A_test_c = A_test - A_mean
        Y_train_c = Y_train - Y_mean

        gram = A_train_c.T @ A_train_c
        beta = torch.linalg.solve(gram, A_train_c.T @ Y_train_c)
        pred = A_test_c @ beta + Y_mean

        ss_res += ((Y_test - pred) ** 2).sum().item()
        ss_tot += ((Y_test - Y_mean) ** 2).sum().item()

    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def load_rnn(run_dir: Path, device: str):
    with (run_dir / "run_config.yaml").open() as f:
        cfg = yaml.safe_load(f)
    ckpt = find_final_checkpoint(run_dir)
    if ckpt is None:
        raise FileNotFoundError(f"no checkpoint found in {run_dir}")
    model = build_recurrent_model(cfg, vocab_size=4, device=device)
    state = torch.load(ckpt, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return cfg, ckpt, model


@torch.no_grad()
def collect_run(run_dir: Path, device: str, gt_cache: dict):
    cfg, ckpt, model = load_rnn(run_dir, device)
    mc = cfg["model_config"]
    pcfg = cfg["process_config"]
    n_ctx = int(mc["n_ctx"])
    ctx_len = n_ctx - 1

    key = (
        int(pcfg["top"]),
        tuple(tuple(h) for h in (pcfg.get("holes", []) or [])),
        tuple(tuple(i) for i in (pcfg.get("intentions") or [(0, 0)])),
        n_ctx,
    )
    if key not in gt_cache:
        gt_cache[key] = compute_ground_truth(
            pcfg["top"],
            pcfg.get("holes", []) or [],
            pcfg.get("intentions", None),
            n_ctx,
            device,
        )
    nn_inputs, gt_proj, valid_mask, disp, n_support = gt_cache[key]

    logits, states = model.forward_with_layer_states(nn_inputs.int())
    layer_states = states["layer_states"]
    top_layer = layer_states[int(mc["num_layers"]) - 1]
    cache = {
        "rnn.layer_0.hook_hidden": layer_states[0].detach().cpu(),
        "rnn.hook_top_hidden": top_layer.detach().cpu(),
        "output_layer.hook_logits": logits.detach().cpu(),
    }
    if int(mc["num_layers"]) > 1:
        cache["rnn.layer_1.hook_hidden"] = layer_states[1].detach().cpu()

    del model, logits, states, layer_states
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "run_dir": run_dir,
        "label": f"L{mc['num_layers']}/H{mc['hidden_size']}",
        "num_layers": int(mc["num_layers"]),
        "hidden_size": int(mc["hidden_size"]),
        "checkpoint_tokens": int(ckpt.stem),
        "n_support": int(n_support),
        "n_ctx": n_ctx,
        "ctx_len": ctx_len,
        "nn_inputs": nn_inputs.detach().cpu(),
        "gt_proj": gt_proj.detach().cpu(),
        "valid_mask": valid_mask.detach().cpu(),
        "disp": disp.detach().cpu(),
        "cache": cache,
    }
