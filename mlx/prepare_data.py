"""阶段 3：流式下载 + llama 分词 + uint16 memmap 落盘。

产出：
  data/train.bin  —— 前 2.25B tokens（训练）
  data/val.bin    —— 随后 0.05B tokens（验证）
  data/prepare_status.json —— 进度与统计（早期管线，供 lab-notebook 引用）
支持断点续传：已有 .bin 时从已写入 token 数继续。
"""

import argparse
import json
import os
import sys
import time

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

TARGET_TOTAL = 2_300_000_000  # 2.25B train + 0.05B val
TRAIN_TOKENS = 2_250_000_000
COUNT_EVERY = 200_000

_here = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_here)
OUT_DIR = os.path.join(ROOT, "data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb")
    ap.add_argument("--config", default="sample-10BT")
    ap.add_argument("--text-field", default="text")
    args = ap.parse_args()
    if args.config in ("", "none", "None"):
        args.config = None

    os.makedirs(OUT_DIR, exist_ok=True)
    tok = Tokenizer.from_pretrained("hf-internal-testing/llama-tokenizer")
    # llama 词表的 eos；用于文档间分隔
    eot_id = tok.token_to_id("<|endoftext|>")
    if eot_id is None:
        eot_id = tok.token_to_id("</s>")
    assert eot_id is not None, "找不到文档分隔符 id"
    sep = np.array([eot_id], dtype=np.uint16)

    train_path = os.path.join(OUT_DIR, "train.bin")
    val_path = os.path.join(OUT_DIR, "val.bin")
    f_train = open(train_path, "ab")
    f_val = open(val_path, "ab")

    n_train = os.path.getsize(train_path) // 2 if os.path.exists(train_path) else 0
    n_val = os.path.getsize(val_path) // 2 if os.path.exists(val_path) else 0
    n_done = n_train + n_val
    print(f"续传起点: train={n_train:,} val={n_val:,}", flush=True)

    ds = load_dataset(args.dataset, args.config, split="train", streaming=True)
    t0 = time.time()
    n_docs = 0
    n_tokens_since = 0
    doc_buf = []

    def flush(buf_tokens):
        """buf: uint16 array；按 train/val 边界拆分写入，返回 (new_train, new_val)。"""
        nonlocal n_train, n_val, n_done
        pos = 0
        new_tr = new_va = 0
        while pos < len(buf_tokens) and n_done < TARGET_TOTAL:
            if n_train < TRAIN_TOKENS:
                take = min(len(buf_tokens) - pos, TRAIN_TOKENS - n_train)
                f_train.write(buf_tokens[pos:pos + take].tobytes())
                n_train += take
                new_tr = take
            else:
                take = min(len(buf_tokens) - pos, TARGET_TOTAL - n_done)
                f_val.write(buf_tokens[pos:pos + take].tobytes())
                n_val += take
                new_va = take
            n_done += take
            pos += take
        return new_tr, new_va

    for row in ds:
        if n_done >= TARGET_TOTAL:
            break
        text = row[args.text_field]
        if not text or len(text) < 20:
            continue
        ids = np.array(tok.encode(text).ids, dtype=np.uint16)
        if len(ids) == 0:
            continue
        doc_buf.append(ids)
        doc_buf.append(sep)
        n_tokens_since += len(ids) + 1
        n_docs += 1
        if n_tokens_since >= COUNT_EVERY:
            big = np.concatenate(doc_buf) if doc_buf else np.array([], dtype=np.uint16)
            doc_buf = []
            flush(big)
            rate = n_done / (time.time() - t0) if time.time() > t0 else 0
            status = {
                "dataset": args.dataset,
                "config": args.config,
                "n_docs": n_docs,
                "n_train": n_train,
                "n_val": n_val,
                "n_total": n_done,
                "target": TARGET_TOTAL,
                "tokens_per_s": int(rate),
                "eta_hours": round((TARGET_TOTAL - n_done) / max(rate, 1) / 3600, 2),
                "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            with open(os.path.join(OUT_DIR, "prepare_status.json"), "w") as f:
                json.dump(status, f, ensure_ascii=False, indent=1)
            print(json.dumps(status, ensure_ascii=False), flush=True)
            n_tokens_since = 0

    big = np.concatenate(doc_buf) if doc_buf else np.array([], dtype=np.uint16)
    flush(big)
    f_train.close()
    f_val.close()
    print(f"完成: train={n_train:,} val={n_val:,} docs={n_docs:,}", flush=True)


if __name__ == "__main__":
    main()
