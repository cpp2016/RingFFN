from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from transformers import PreTrainedTokenizerFast

from .hf_model import RingFFNForCausalLM


def evaluate(
    model_path: str | Path,
    tokenizer_path: str | Path,
    tasks: list[str],
    output_path: str | Path,
    device: str = "mps",
    batch_size: int = 4,
    limit: int | None = None,
    num_fewshot: int = 0,
    bootstrap_iters: int = 1000,
) -> dict:
    model = RingFFNForCausalLM.from_pretrained(model_path).to(device).eval()
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_path)
    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        device=device,
        dtype=torch.float32,
        batch_size=batch_size,
        max_length=int(model.config.max_seq_len),
    )
    results = simple_evaluate(
        model=lm,
        tasks=tasks,
        num_fewshot=num_fewshot,
        batch_size=batch_size,
        device=device,
        limit=limit,
        bootstrap_iters=bootstrap_iters,
        log_samples=True,
        random_seed=1234,
        numpy_random_seed=1234,
        torch_random_seed=1234,
        fewshot_random_seed=1234,
        confirm_run_unsafe_code=True,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-fewshot", type=int, default=0)
    parser.add_argument("--bootstrap-iters", type=int, default=1000)
    args = parser.parse_args()
    results = evaluate(
        args.model,
        args.tokenizer,
        args.tasks,
        args.output,
        args.device,
        args.batch_size,
        args.limit,
        args.num_fewshot,
        args.bootstrap_iters,
    )
    print(json.dumps(results.get("results", results), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
