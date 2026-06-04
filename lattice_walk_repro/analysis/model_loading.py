"""Load a trained transformer run: checkpoint selection + ``HookedTransformer``.

Shared by the figure and cache scripts to label the process variant, find a
run's final checkpoint, and rebuild the model from its config + state dict.
"""

from __future__ import annotations

import re
from pathlib import Path

import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig


def variant_label(holes, intentions):
    if holes:
        return "V3"
    if intentions and len(intentions) > 1:
        return "V2"
    return "V1"


def ckpt_step(p: Path) -> int:
    m = re.match(r"^(\d+)\.pt$", p.name)
    return int(m.group(1)) if m else -1


def find_final_checkpoint(run_dir: Path):
    """Highest-numbered numeric checkpoint file."""
    numeric = [p for p in run_dir.glob("*.pt") if ckpt_step(p) >= 0]
    if not numeric:
        return None
    return max(numeric, key=ckpt_step)


def load_model(run_config: dict, ckpt_path: Path, device: str):
    mc = run_config["model_config"].copy()
    if "dtype" in mc and isinstance(mc["dtype"], str):
        mc["dtype"] = getattr(torch, mc["dtype"].split(".")[-1])
    elif "dtype" not in mc:
        mc["dtype"] = torch.float32
    mc["device"] = device
    if mc.get("d_vocab", -1) == -1:
        # Lattice walk has 4 emissions; infer from checkpoint as a last resort.
        pcfg = run_config.get("process_config", {})
        if "num_emissions" in pcfg:
            mc["d_vocab"] = pcfg["num_emissions"]
        else:
            sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
            sd = sd.get("model_state_dict", sd) if isinstance(sd, dict) else sd
            mc["d_vocab"] = sd["embed.W_E"].shape[0]
    model = HookedTransformer(HookedTransformerConfig(**mc))
    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    model.load_state_dict(sd)
    model.to(device)
    model.eval()
    return model
