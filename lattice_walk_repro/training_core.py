"""Clean training utilities for the public reproduction artifact."""

from __future__ import annotations

import argparse
import copy
import csv
from pathlib import Path
import random
from typing import Any

import torch
from torch.nn import functional as F
import yaml

from lattice_walk_repro.lattice_data import LatticeWalkConfig, LatticeWalkSampler
from lattice_walk_repro.rnn_models import build_recurrent_model


def torch_dtype(value: Any) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    if value is None:
        return torch.float32
    name = str(value).replace("torch.", "")
    try:
        dtype = getattr(torch, name)
    except AttributeError as exc:
        raise ValueError(f"Unsupported torch dtype {value!r}") from exc
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unsupported torch dtype {value!r}")
    return dtype


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def infer_model_type(config: dict[str, Any]) -> str:
    explicit = config.get("model_type")
    if explicit is not None:
        return str(explicit).lower()
    model_config = config.get("model_config", {})
    if "rnn_type" in model_config or "hidden_size" in model_config:
        return "rnn"
    return "transformer"


def build_model(config: dict[str, Any], *, device: str | torch.device) -> torch.nn.Module:
    model_type = infer_model_type(config)
    vocab_size = int(config.get("process_config", {}).get("num_emissions", 4))
    if model_type == "rnn":
        return build_recurrent_model(config, vocab_size, device)
    if model_type != "transformer":
        raise ValueError(f"Unsupported model_type={model_type!r}")

    from transformer_lens import HookedTransformer, HookedTransformerConfig

    model_config = copy.deepcopy(config["model_config"])
    model_config["device"] = str(device)
    model_config["d_vocab"] = vocab_size
    model_config["dtype"] = torch_dtype(model_config.get("dtype", torch.float32))
    return HookedTransformer(HookedTransformerConfig(**model_config)).to(device)


def build_optimizer(config: dict[str, Any], model: torch.nn.Module) -> torch.optim.Optimizer:
    train_config = config.get("train_config", {})
    lr = float(train_config.get("learning_rate", 1e-3))
    weight_decay = float(train_config.get("weight_decay", 0.0))
    name = str(train_config.get("optimizer", "adamw")).lower()
    if name == "adamw":
        betas = tuple(train_config.get("betas", (0.9, 0.95)))
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer={name!r}")


def build_scheduler(
    config: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    train_config = config.get("train_config", {})
    if train_config.get("lr_schedule") != "cosine_warmup":
        return None

    warmup_steps = max(1, int(float(train_config.get("warmup_frac", 0.03)) * total_steps))
    final_lr_frac = float(train_config.get("final_lr_frac", 0.1))

    def schedule(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, progress)
        cosine = 0.5 * (1.0 + torch.cos(torch.tensor(torch.pi * progress)).item())
        return final_lr_frac + (1.0 - final_lr_frac) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def planned_steps(config: dict[str, Any], max_steps: int | None) -> int:
    if max_steps is not None:
        return int(max_steps)
    train_config = config.get("train_config", {})
    return int(train_config.get("n_epochs", 1)) * int(train_config.get("batches_per_epoch", 1))


def sanitized_config(config: dict[str, Any], *, output_dir: Path, device: str | torch.device, max_steps: int) -> dict[str, Any]:
    clean = copy.deepcopy(config)
    clean.pop("config_path", None)
    clean.pop("experiment_dir", None)
    clean["model_type"] = infer_model_type(clean)
    clean["run_id"] = clean.get("run_id", output_dir.name)
    clean.setdefault("global_config", {})
    artifact_root = Path(__file__).resolve().parents[1]
    try:
        public_output_dir = str(output_dir.resolve().relative_to(artifact_root))
    except ValueError:
        public_output_dir = output_dir.name
    clean["global_config"] = {
        "device": str(device),
        "output_dir": public_output_dir,
    }
    clean.setdefault("train_config", {})
    clean["train_config"]["planned_steps"] = int(max_steps)
    return clean


def train_from_config(args: argparse.Namespace) -> None:
    config_path = args.config.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    config = yaml.safe_load(config_path.read_text())
    train_config = config.get("train_config", {})
    seed = int(args.seed if args.seed is not None else train_config.get("seed", config.get("global_config", {}).get("seed", 0)))
    set_seed(seed)

    device = torch.device(args.device)
    total_steps = planned_steps(config, args.max_steps)
    batch_size = int(train_config.get("batch_size", 256))
    n_ctx = int(config["model_config"]["n_ctx"])

    sampler = LatticeWalkSampler(LatticeWalkConfig.from_run_config(config), seed=seed)
    model = build_model(config, device=device)
    optimizer = build_optimizer(config, model)
    scheduler = build_scheduler(config, optimizer, total_steps=total_steps)
    max_grad_norm = train_config.get("max_grad_norm")

    run_config = sanitized_config(config, output_dir=output_dir, device=device, max_steps=total_steps)
    (output_dir / "run_config.yaml").write_text(yaml.safe_dump(run_config, sort_keys=False))

    with (output_dir / "loss.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "tokens_seen", "train_loss", "learning_rate"])
        writer.writeheader()
        for step in range(1, total_steps + 1):
            model.train()
            inputs, targets = sampler.sample_batch(batch_size, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            loss.backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(max_grad_norm))
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            row = {
                "step": step,
                "tokens_seen": step * batch_size * n_ctx,
                "train_loss": f"{float(loss.detach().cpu()):.8f}",
                "learning_rate": f"{optimizer.param_groups[0]['lr']:.12g}",
            }
            writer.writerow(row)
            if step == 1 or step == total_steps or step % int(args.log_every) == 0:
                f.flush()
                print(
                    f"step={step}/{total_steps} "
                    f"loss={row['train_loss']} "
                    f"lr={row['learning_rate']}"
                )

    torch.save(model.state_dict(), output_dir / "final.pt")
    print(f"Wrote {output_dir}")
