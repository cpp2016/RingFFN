from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F
import yaml

from .data import PackedTokenDataset
from .hf_model import RingFFNConfig, RingFFNForCausalLM
from .model import ModelConfig, RingFFNModel


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_model(config: dict) -> RingFFNModel:
    model_config = ModelConfig.from_dict(config["model"])
    return RingFFNModel(model_config)


def optimizer_groups(model: torch.nn.Module, weight_decay: float):
    decay = []
    no_decay = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim < 2 or "norm" in name:
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float):
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def device_sync(device: str) -> None:
    if device.startswith("mps"):
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def allocated_bytes(device: str) -> int:
    if device.startswith("mps"):
        return int(torch.mps.current_allocated_memory())
    if device.startswith("cuda"):
        return int(torch.cuda.memory_allocated())
    return int(psutil.Process().memory_info().rss)


@torch.no_grad()
def validate(
    model: RingFFNModel,
    dataset: PackedTokenDataset,
    config: dict,
    step: int,
    device: str,
    precision: str,
) -> float:
    model.eval()
    losses = []
    for index in range(config.get("val_batches", 8)):
        x, y = dataset.get_batch(
            config["micro_batch_size"], 10_000_000 + index, device
        )
        with torch.autocast(
            device_type="mps" if device.startswith("mps") else "cpu",
            dtype=torch.bfloat16,
            enabled=precision == "bf16",
        ):
            _, loss = model(x, y)
        losses.append(float(loss.detach()))
    model.train()
    return sum(losses) / len(losses)


def save_checkpoint(
    output_dir: Path,
    model: RingFFNModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    step: int,
    config: dict,
    best: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "best" if best else "last"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
            "config": config,
        },
        output_dir / f"{suffix}.pt",
    )
    hf_config = RingFFNConfig(**config["model"])
    wrapper = RingFFNForCausalLM(hf_config)
    wrapper.model.load_state_dict(model.state_dict())
    wrapper.save_pretrained(output_dir / f"hf_{suffix}")


def train(config_path: str | Path) -> None:
    config = load_config(config_path)
    seed = int(config.get("seed", 1234))
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(16, os.cpu_count() or 1))

    device = config.get("device", "mps")
    if device.startswith("mps") and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    precision = config.get("precision", "bf16")
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )

    train_dataset = PackedTokenDataset(
        config["train_bin"], config["seq_len"], seed=seed
    )
    val_dataset = PackedTokenDataset(
        config["val_bin"], config["seq_len"], seed=seed + 1
    )
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(
        optimizer_groups(model, float(config.get("weight_decay", 0.1))),
        lr=float(config["learning_rate"]),
        betas=tuple(config.get("betas", (0.9, 0.999))),
        eps=float(config.get("eps", 1e-8)),
    )
    total_steps = int(config["steps"])
    warmup_steps = int(config.get("warmup_steps", max(10, total_steps // 10)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: lr_multiplier(
            step,
            total_steps,
            warmup_steps,
            float(config.get("min_lr_ratio", 0.1)),
        ),
    )

    micro_batch = int(config["micro_batch_size"])
    grad_accum = int(config["grad_accum"])
    tokens_per_step = micro_batch * grad_accum * config["seq_len"]
    log_path = output_dir / "train.jsonl"
    best_val = float("inf")
    start_time = time.perf_counter()
    device_sync(device)

    with log_path.open("a", encoding="utf-8") as log_handle:
        for step in range(total_steps):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            micro_losses = []
            for micro_step in range(grad_accum):
                x, y = train_dataset.get_batch(
                    micro_batch, step * grad_accum + micro_step, device
                )
                with torch.autocast(
                    device_type="mps" if device.startswith("mps") else "cpu",
                    dtype=torch.bfloat16,
                    enabled=precision == "bf16",
                ):
                    _, loss = model(x, y)
                (loss / grad_accum).backward()
                micro_losses.append(float(loss.detach()))
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(config.get("grad_clip", 1.0))
            )
            optimizer.step()
            scheduler.step()
            device_sync(device)

            elapsed = time.perf_counter() - start_time
            record = {
                "step": step + 1,
                "tokens": (step + 1) * tokens_per_step,
                "loss": sum(micro_losses) / len(micro_losses),
                "grad_norm": float(grad_norm.detach()),
                "lr": optimizer.param_groups[0]["lr"],
                "tokens_per_second": (step + 1) * tokens_per_step / elapsed,
                "elapsed_seconds": elapsed,
                "allocated_bytes": allocated_bytes(device),
                "rss_bytes": psutil.Process().memory_info().rss,
            }
            if (step + 1) % int(config.get("log_every", 1)) == 0:
                log_handle.write(json.dumps(record) + "\n")
                log_handle.flush()
                print(json.dumps(record), flush=True)

            eval_every = int(config.get("eval_every", 0))
            if eval_every and ((step + 1) % eval_every == 0 or step + 1 == total_steps):
                val_loss = validate(
                    model, val_dataset, config, step + 1, device, precision
                )
                record["val_loss"] = val_loss
                log_handle.write(json.dumps(record) + "\n")
                log_handle.flush()
                print(json.dumps({"step": step + 1, "val_loss": val_loss}), flush=True)
                is_best = val_loss < best_val
                best_val = min(best_val, val_loss)
                save_checkpoint(
                    output_dir, model, optimizer, scheduler, step + 1, config, is_best
                )
                if not is_best:
                    save_checkpoint(
                        output_dir, model, optimizer, scheduler, step + 1, config, False
                    )
            elif step + 1 == total_steps:
                save_checkpoint(
                    output_dir, model, optimizer, scheduler, step + 1, config, True
                )

    summary = {
        "run_name": config.get("run_name", output_dir.name),
        "steps": total_steps,
        "tokens": total_steps * tokens_per_step,
        "best_val_loss": best_val,
        "elapsed_seconds": time.perf_counter() - start_time,
        "parameters": model.num_parameters(),
        "device": device,
        "precision": precision,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
