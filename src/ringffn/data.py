from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm
import torch
from torch.utils.data import Dataset


CJK_SPACE = re.compile(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])")
CJK_PUNCT_LEFT = re.compile(r"\s+([，。！？；：、）》】”’])")
CJK_PUNCT_RIGHT = re.compile(r"([《（【“‘])\s+")
EN_PUNCT = re.compile(r"\s+([,.!?;:])")


def clean_text(text: str, source: str | None, max_chars: int = 100_000) -> str:
    text = html.unescape(text or "")
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    if source == "wmt":
        text = text.replace(" - - ", "——").replace(" @-@ ", "-")
        text = CJK_SPACE.sub("", text)
        text = CJK_PUNCT_LEFT.sub(r"\1", text)
        text = CJK_PUNCT_RIGHT.sub(r"\1", text)
        text = EN_PUNCT.sub(r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()
    return text[:max_chars]


def iter_parquet_texts(
    paths: Iterable[str | Path],
    max_documents: int | None = None,
    max_chars: int = 100_000,
) -> Iterator[dict]:
    seen = 0
    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=512):
            for row in batch.to_pylist():
                yield {
                    "uid": row.get("uid") or f"{Path(path).name}:{seen}",
                    "content": clean_text(row.get("content", ""), row.get("source"), max_chars),
                    "lang": row.get("lang"),
                    "source": row.get("source"),
                }
                seen += 1
                if max_documents is not None and seen >= max_documents:
                    return


def train_tokenizer(
    input_paths: list[str | Path],
    output_prefix: str | Path,
    vocab_size: int = 32_000,
    sample_chars: int = 50_000_000,
    max_document_chars: int = 20_000,
) -> dict:
    output_prefix = Path(output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    sample_path = output_prefix.with_suffix(".sample.txt")
    chars = 0
    documents = 0
    with sample_path.open("w", encoding="utf-8") as handle:
        for row in iter_parquet_texts(input_paths, max_chars=max_document_chars):
            text = row["content"]
            if not text:
                continue
            handle.write(text.replace("\n", " "))
            handle.write("\n")
            chars += len(text)
            documents += 1
            if chars >= sample_chars:
                break
    spm.SentencePieceTrainer.train(
        input=str(sample_path),
        model_prefix=str(output_prefix),
        vocab_size=vocab_size,
        model_type="unigram",
        character_coverage=0.9995,
        num_threads=min(16, os.cpu_count() or 1),
        shuffle_input_sentence=True,
        input_sentence_size=0,
        bos_id=1,
        eos_id=2,
        unk_id=0,
        pad_id=3,
        hard_vocab_limit=True,
        minloglevel=2,
    )
    sample_path.unlink(missing_ok=True)
    return {
        "vocab_size": vocab_size,
        "sample_chars": chars,
        "sample_documents": documents,
        "model_prefix": str(output_prefix),
    }


@dataclass
class TokenShardInfo:
    train_tokens: int
    val_tokens: int
    seq_len: int
    vocab_size: int
    source_counts: dict[str, int]


def _is_validation(uid: str, val_fraction: float) -> bool:
    if val_fraction <= 0:
        return False
    digest = hashlib.sha256(uid.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") / 2**32 < val_fraction


def build_token_shards(
    input_paths: list[str | Path],
    tokenizer_prefix: str | Path,
    output_dir: str | Path,
    seq_len: int = 1024,
    val_fraction: float = 0.05,
    max_train_tokens: int | None = None,
    max_val_tokens: int | None = None,
    max_chars: int = 100_000,
) -> TokenShardInfo:
    tokenizer_prefix = Path(tokenizer_prefix)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_prefix) + ".model")
    train_path = output_dir / "train.bin"
    val_path = output_dir / "val.bin"
    dtype = np.uint16 if tokenizer.vocab_size() <= 65_536 else np.uint32

    train_count = 0
    val_count = 0
    source_counts: dict[str, int] = {}
    train_buffer: list[int] = []
    val_buffer: list[int] = []

    def flush(handle, buffer: list[int]) -> int:
        if not buffer:
            return 0
        usable = len(buffer) // seq_len * seq_len
        if usable:
            arr = np.asarray(buffer[:usable], dtype=dtype)
            handle.write(arr.tobytes())
            del buffer[:usable]
        return usable

    with train_path.open("wb") as train_handle, val_path.open("wb") as val_handle:
        for row in iter_parquet_texts(input_paths, max_chars=max_chars):
            text = row["content"]
            if not text:
                continue
            is_val = _is_validation(row["uid"], val_fraction)
            if is_val and max_val_tokens is not None and val_count >= max_val_tokens:
                continue
            if not is_val and max_train_tokens is not None and train_count >= max_train_tokens:
                continue
            ids = tokenizer.encode(text, out_type=int)
            ids.append(tokenizer.eos_id())
            source = row["source"] or "unknown"
            source_counts[source] = source_counts.get(source, 0) + len(ids)
            if is_val:
                val_buffer.extend(ids)
                val_count += flush(val_handle, val_buffer)
            else:
                train_buffer.extend(ids)
                train_count += flush(train_handle, train_buffer)
            if (
                max_train_tokens is not None
                and max_val_tokens is not None
                and train_count >= max_train_tokens
                and val_count >= max_val_tokens
            ):
                break
        train_count += flush(train_handle, train_buffer)
        val_count += flush(val_handle, val_buffer)

    info = TokenShardInfo(
        train_tokens=train_count,
        val_tokens=val_count,
        seq_len=seq_len,
        vocab_size=tokenizer.vocab_size(),
        source_counts=source_counts,
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(info.__dict__, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return info


class PackedTokenDataset(Dataset):
    def __init__(self, path: str | Path, seq_len: int, seed: int = 1234):
        self.path = str(path)
        self.seq_len = seq_len
        self.seed = seed
        file_size = os.path.getsize(path)
        if file_size % (seq_len * 2) != 0:
            raise ValueError(f"token file size {file_size} is not divisible by sequence bytes")
        self.num_sequences = file_size // (seq_len * 2)
        self._data: np.memmap | None = None

    @property
    def data(self) -> np.memmap:
        if self._data is None:
            self._data = np.memmap(
                self.path, dtype=np.uint16, mode="r", shape=(self.num_sequences, self.seq_len)
            )
        return self._data

    def __len__(self) -> int:
        return self.num_sequences

    def get_batch(
        self, batch_size: int, step: int, device: str | torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.num_sequences == 0:
            raise ValueError("empty token dataset")
        rng = np.random.default_rng(self.seed + step)
        indices = rng.integers(0, self.num_sequences, size=batch_size)
        batch = np.asarray(self.data[indices], dtype=np.int64)
        tokens = torch.from_numpy(batch).to(device)
        return tokens[:, :-1], tokens[:, 1:]


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    tokenizer = subparsers.add_parser("train-tokenizer")
    tokenizer.add_argument("--inputs", nargs="+", required=True)
    tokenizer.add_argument("--output-prefix", required=True)
    tokenizer.add_argument("--vocab-size", type=int, default=32_000)
    tokenizer.add_argument("--sample-chars", type=int, default=50_000_000)

    build = subparsers.add_parser("build")
    build.add_argument("--inputs", nargs="+", required=True)
    build.add_argument("--tokenizer-prefix", required=True)
    build.add_argument("--output-dir", required=True)
    build.add_argument("--seq-len", type=int, default=1024)
    build.add_argument("--max-train-tokens", type=int)
    build.add_argument("--max-val-tokens", type=int)

    args = parser.parse_args()
    if args.command == "train-tokenizer":
        result = train_tokenizer(
            args.inputs, args.output_prefix, args.vocab_size, args.sample_chars
        )
    else:
        result = build_token_shards(
            args.inputs,
            args.tokenizer_prefix,
            args.output_dir,
            args.seq_len,
            max_train_tokens=args.max_train_tokens,
            max_val_tokens=args.max_val_tokens,
        )
        result = result.__dict__
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
