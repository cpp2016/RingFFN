from __future__ import annotations

import argparse
import json
import time

import torch

from src.ringffn.ffn import FFNSpec
from src.ringffn.model import ModelConfig, RingFFNModel


def benchmark(args) -> dict:
    torch.manual_seed(1234)
    config = ModelConfig(
        vocab_size=32_000,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        max_seq_len=args.seq_len,
        ffn=FFNSpec(
            kind=args.kind,
            d_ff=args.d_ff,
            window=args.window,
            step=args.step,
        ),
    )
    model = RingFFNModel(config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ids = torch.randint(0, 32_000, (args.batch_size, args.seq_len), device=args.device)
    times = []
    losses = []
    for step in range(args.warmup + args.steps):
        optimizer.zero_grad(set_to_none=True)
        start = time.perf_counter()
        with torch.autocast(
            device_type="mps" if args.device.startswith("mps") else "cpu",
            dtype=torch.bfloat16,
            enabled=args.precision == "bf16",
        ):
            _, loss = model(ids, ids)
        loss.backward()
        optimizer.step()
        if args.device.startswith("mps"):
            torch.mps.synchronize()
        elif args.device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if step >= args.warmup:
            times.append(elapsed)
            losses.append(float(loss.detach()))
    tokens = args.batch_size * args.seq_len
    mean_time = sum(times) / len(times)
    return {
        "kind": args.kind,
        "parameters": model.num_parameters(),
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "device": args.device,
        "precision": args.precision,
        "mean_step_seconds": mean_time,
        "tokens_per_second": tokens / mean_time,
        "times_seconds": times,
        "losses": losses,
        "mps_allocated_bytes": (
            torch.mps.current_allocated_memory() if args.device.startswith("mps") else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True)
    parser.add_argument("--d-model", type=int, default=768)
    parser.add_argument("--d-ff", type=int, default=3072)
    parser.add_argument("--window", type=int, default=384)
    parser.add_argument("--step", type=int, default=192)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--precision", default="bf16")
    args = parser.parse_args()
    result = benchmark(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
