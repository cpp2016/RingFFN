"""阶段 3（v2）：本地 parquet 分片 → llama 分词 → uint16 memmap。

用法：.venv/bin/python tokenize_parquet.py data/raw/shard1.parquet [shard2.parquet ...]
顺序处理分片与文档（确定性），文档间插 eos；train 满 2.25B 后写入 val，至 2.3B 停止。
断点续传：按现有 .bin 字节数续接。
"""

import json
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "data")
TRAIN_TOKENS = 2_250_000_000
TARGET_TOTAL = 2_300_000_000
STATUS_EVERY = 100_000_000


def main():
    paths = sys.argv[1:]
    tok = Tokenizer.from_pretrained("hf-internal-testing/llama-tokenizer")
    eot_id = tok.token_to_id("<|endoftext|>") or tok.token_to_id("</s>")
    sep = np.array([eot_id], dtype=np.uint16)

    f_train = open(os.path.join(OUT, "train.bin"), "ab")
    f_val = open(os.path.join(OUT, "val.bin"), "ab")
    n_train = os.path.getsize(os.path.join(OUT, "train.bin")) // 2
    n_val = os.path.getsize(os.path.join(OUT, "val.bin")) // 2
    n_done = n_train + n_val
    print(f"续传起点 train={n_train:,} val={n_val:,}", flush=True)

    t0 = time.time()
    n_docs = 0
    since_status = 0

    def write(arr):
        """按 train/val 边界写入，返回实际写入数。"""
        nonlocal n_train, n_val, n_done
        pos, wrote = 0, 0
        while pos < len(arr) and n_done < TARGET_TOTAL:
            if n_train < TRAIN_TOKENS:
                take = min(len(arr) - pos, TRAIN_TOKENS - n_train)
                f_train.write(arr[pos:pos + take].tobytes())
                n_train += take
            else:
                take = min(len(arr) - pos, TARGET_TOTAL - n_done)
                f_val.write(arr[pos:pos + take].tobytes())
                n_val += take
            n_done += take
            pos += take
            wrote += take
        return wrote

    for path in paths:
        if n_done >= TARGET_TOTAL:
            break
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2048, columns=["content"]):
            texts = batch.column("content").to_pylist()
            enc = tok.encode_batch(texts)
            arrs = []
            for e in enc:
                ids = np.array(e.ids, dtype=np.uint16)
                if len(ids):
                    arrs.append(ids)
                    arrs.append(sep)
                    n_docs += 1
            if not arrs:
                continue
            big = np.concatenate(arrs)
            since_status += write(big)
            if n_done >= TARGET_TOTAL:
                break
            if since_status >= STATUS_EVERY:
                rate = (n_done - n_train - n_val + since_status) and since_status / (time.time() - t0)
                status = {"n_docs": n_docs, "n_train": n_train, "n_val": n_val,
                          "n_total": n_done, "tokens_per_s": int(rate),
                          "eta_hours": round((TARGET_TOTAL - n_done) / max(rate, 1) / 3600, 2),
                          "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
                with open(os.path.join(OUT, "prepare_status.json"), "w") as f:
                    json.dump(status, f, ensure_ascii=False, indent=1)
                print(json.dumps(status, ensure_ascii=False), flush=True)
                since_status = 0

    f_train.close()
    f_val.close()
    print(f"完成: train={n_train:,} val={n_val:,} docs={n_docs:,}", flush=True)


if __name__ == "__main__":
    main()
