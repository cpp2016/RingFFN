"""Re-check the ring-organization claim with distance bins that actually cover
the window (the original audit only looked at channel distances 1..6).

Captures the layer-6 FFN input for A, R4 (block-aligned) and R4S (sliding), then
reports mean |corr| for distance ranges [1-4], [5-16], [17-64], [65-192],
[193-384].  A local prior should show a clear decline across these bins.

Usage:
    cd mlx && ../.venv/bin/python ../analysis/ring_distance_audit.py
"""

import os
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "mlx"))

from audit_corr import channel_corr  # noqa: E402
from audit_scale import load_model  # noqa: E402
from model import BF, D0, mm16  # noqa: E402

HEADS, HD = 12, D0 // 12
from model_s import R4SLM, pick_R  # noqa: E402
from ring_kernel import ring_matmul  # noqa: E402
from slide_proj import TiledPlan  # noqa: E402
from train import _rebuild, unflatten  # noqa: E402

BINS = [4, 16, 64, 192, 384]


def binned(C):
    n = C.shape[0]
    idx = np.arange(n)
    dist = np.abs(idx[:, None] - idx[None, :])
    dist = np.minimum(dist, n - dist)
    off = ~np.eye(n, dtype=bool)
    out, lo = [], 1
    for hi in BINS:
        hi = min(hi, n // 2)
        if hi < lo:
            continue
        m = off & (dist >= lo) & (dist <= hi)
        out.append((f"{lo}-{hi}", float(np.abs(C[m]).mean())))
        lo = hi + 1
    if lo <= n // 2:
        m = off & (dist >= lo)
        out.append((f"{lo}+", float(np.abs(C[m]).mean())))
    return out


def capture_dense(kind, tag):
    """A / R4 (block-aligned) layer-6 FFN input."""
    model = load_model(kind, tag)
    val = np.memmap(os.path.join(ROOT, "data", "val.bin"), dtype=np.uint16, mode="r")
    chunk = np.array(val[: 4 * 1024 + 1], dtype=np.int32)
    x = mx.array(chunk[:-1].reshape(4, 1024))
    h = model.embed[x]
    B, T, _ = h.shape
    for i, b in enumerate(model.blocks):
        h1 = b.ln1(h)
        qkv = mm16(h1, b.wqkv.weight.T)
        q, k, v = [t.reshape(B, T, HEADS, HD).transpose(0, 2, 1, 3).astype(BF)
                   for t in mx.split(qkv, 3, axis=-1)]
        q = mx.fast.rope(q, HD, traditional=False, base=10000.0, scale=1.0, offset=0)
        k = mx.fast.rope(k, HD, traditional=False, base=10000.0, scale=1.0, offset=0)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / np.sqrt(HD), mask="causal")
        o = o.astype(mx.float32).transpose(0, 2, 1, 3).reshape(B, T, D0)
        h = h + mm16(o, b.wo.weight.T)
        ffn_in = b.ln2(h)
        if kind == "A":
            hid = nn.silu(mm16(ffn_in, b.ffn_w["wg"].T)) * mm16(ffn_in, b.ffn_w["wu"].T)
            h = h + mm16(hid, b.ffn_w["wd"].T)
        else:
            hid = nn.silu(ring_matmul(ffn_in, b.ffn_w["wg"], b.ffn_w["wg"].shape[1])) * \
                ring_matmul(ffn_in, b.ffn_w["wu"], b.ffn_w["wu"].shape[1])
            h = h + ring_matmul(hid, b.ffn_w["wd"], b.ffn_w["wd"].shape[1])
        if i == 6:
            return np.array(ffn_in.reshape(-1, D0))


def capture_sliding(tag):
    """R4S layer-6 FFN input (dense attention + sliding ring FFN)."""
    model = R4SLM(seed=0)
    z = np.load(os.path.join(ROOT, "runs", tag, "params.npz"), allow_pickle=True)
    model.update(unflatten({k: _rebuild(v) for k, v in z.items()}))
    val = np.memmap(os.path.join(ROOT, "data", "val.bin"), dtype=np.uint16, mode="r")
    chunk = np.array(val[: 4 * 1024 + 1], dtype=np.int32)
    x = mx.array(chunk[:-1].reshape(4, 1024))
    h = model.embed[x]
    B, T, _ = h.shape
    for i, b in enumerate(model.blocks):
        h1 = b.ln1(h)
        qkv = mm16(h1, b.wqkv.weight.T)
        q, k, v = [t.reshape(B, T, HEADS, HD).transpose(0, 2, 1, 3).astype(BF)
                   for t in mx.split(qkv, 3, axis=-1)]
        q = mx.fast.rope(q, HD, traditional=False, base=10000.0, scale=1.0, offset=0)
        k = mx.fast.rope(k, HD, traditional=False, base=10000.0, scale=1.0, offset=0)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / np.sqrt(HD), mask="causal")
        o = o.astype(mx.float32).transpose(0, 2, 1, 3).reshape(B, T, D0)
        h = h + mm16(o, b.wo.weight.T)
        ffn_in = b.ln2(h)
        wg, wu, wd = b.ffn_w["wg"], b.ffn_w["wu"], b.ffn_w["wd"]
        pu = TiledPlan(D0, wg.shape[0], wg.shape[1], pick_R(wg.shape[0], wg.shape[1], D0))
        pd = TiledPlan(wg.shape[0], D0, wd.shape[1], pick_R(D0, wd.shape[1], wg.shape[0]))
        hb = ffn_in.astype(BF)
        hid = nn.silu(pu(hb, wg.astype(BF))) * pu(hb, wu.astype(BF))
        h = h + pd(hid.astype(BF), wd.astype(BF)).astype(mx.float32)
        if i == 6:
            return np.array(ffn_in.reshape(-1, D0))


def main():
    cases = [
        ("A", lambda: capture_dense("A", "pilot_A_s0")),
        ("R4 (block)", lambda: capture_dense("R4", "01_pilot_R4_s0")),
        ("R4S (sliding)", lambda: capture_sliding("pilot_R4S_s0")),
    ]
    print("mean |corr| of layer-6 FFN inputs, binned by cyclic channel distance")
    print(f"{'arm':<15}" + "".join(f"{f'{lo}-{hi}':>10}" for lo, hi in
                                    [(1, 4), (5, 16), (17, 64), (65, 192), (193, 384)]))
    for name, fn in cases:
        X = fn()
        C = channel_corr(X)
        vals = dict(binned(C))
        row = "".join(f"{vals.get(f'{lo}-{hi}', float('nan')):>10.3f}"
                      for lo, hi in [(1, 4), (5, 16), (17, 64), (65, 192), (193, 384)])
        print(f"{name:<15}{row}")


if __name__ == "__main__":
    main()
