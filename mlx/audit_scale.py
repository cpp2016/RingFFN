"""拆解第一层：训练动力学审计。

对比已训练的 A 与 R4 检查点：
  1) 逐层激活 RMS（嵌入 → 每块的 attn 残差贡献 / FFN 残差贡献 / FFN 隐藏 h）
  2) 各 FFN 权重矩阵的 逐参数范数 与 梯度范数/参数范数 比（一个微批的反传）
失配出现的层 = 嫌疑所在。
"""

import json
import os
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import RingLM, D0, LAYERS, BF, mm16

D = D0
HEADS = 12
HD = D // HEADS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_model(kind, tag):
    z = np.load(f"{ROOT}/runs/{tag}/params.npz", allow_pickle=True)
    model = RingLM(kind, seed=0)  # 结构占位，权重全部覆盖
    model.embed = mx.array(z["embed"])
    blocks = z["blocks"]
    for i, b in enumerate(model.blocks):
        bd = blocks[i]
        b.ln1.weight = mx.array(bd["ln1"]["weight"])
        b.ln2.weight = mx.array(bd["ln2"]["weight"])
        b.wqkv.weight = mx.array(bd["wqkv"]["weight"])
        b.wo.weight = mx.array(bd["wo"]["weight"])
        for k, v in bd["ffn_w"].items():
            b.ffn_w[k] = mx.array(v)
    model.lnf.weight = mx.array(z["lnf.weight"])
    return model


def rms(x):
    return float(mx.sqrt(mx.mean(x * x)))


def forward_instrumented(model, x_ids):
    """返回 (logits, per-layer 记录)。"""
    rec = []
    x = model.embed[x_ids]
    rec.append(("embed", rms(x)))
    B, T, _ = x.shape
    for i, b in enumerate(model.blocks):
        h = b.ln1(x)
        qkv = mm16(h, b.wqkv.weight.T)
        q, k, v = [t.reshape(B, T, HEADS, HD).transpose(0, 2, 1, 3).astype(BF)
                   for t in mx.split(qkv, 3, axis=-1)]
        q = mx.fast.rope(q, HD, traditional=False, base=10000.0, scale=1.0, offset=0)
        k = mx.fast.rope(k, HD, traditional=False, base=10000.0, scale=1.0, offset=0)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / np.sqrt(HD), mask="causal")
        o = o.astype(mx.float32).transpose(0, 2, 1, 3).reshape(B, T, D)
        attn_out = mm16(o, b.wo.weight.T)
        x2 = x + attn_out
        h2 = b.ln2(x2)
        # FFN 内部
        if hasattr(b, "ffn_w") and "wg" in b.ffn_w and b.ffn_w["wg"].ndim == 2:
            hid = nn.silu(mm16(h2, b.ffn_w["wg"].T)) * mm16(h2, b.ffn_w["wu"].T)
            ffn_out = mm16(hid, b.ffn_w["wd"].T)
        else:
            from ring_kernel import ring_matmul
            Wg, Wu, Wd = b.ffn_w["wg"], b.ffn_w["wu"], b.ffn_w["wd"]
            K_up = Wg.shape[1]
            K_dn = Wd.shape[1]
            hid = nn.silu(ring_matmul(h2, Wg, K_up)) * ring_matmul(h2, Wu, K_up)
            ffn_out = ring_matmul(hid, Wd, K_dn)
        x3 = x2 + ffn_out
        rec.append((f"L{i}.attn_out", rms(attn_out)))
        rec.append((f"L{i}.ffn_out", rms(ffn_out)))
        rec.append((f"L{i}.ffn_h", rms(hid)))
        x = x3
    x = model.lnf(x)
    logits = mm16(x, model.embed.T)
    return logits, rec


def main():
    val = np.memmap(f"{ROOT}/data/val.bin", dtype=np.uint16, mode="r")
    chunk = np.array(val[: 4 * 1024 + 1], dtype=np.int32)
    x = mx.array(chunk[:-1].reshape(4, 1024))
    y = mx.array(chunk[1:].reshape(4, 1024))

    for kind, tag in [("A", "pilot_A_s0"), ("R4", "pilot_R4_s0")]:
        model = load_model(kind, tag)
        logits, rec = forward_instrumented(model, x)
        ce = float(mx.mean(nn.losses.cross_entropy(logits, y)))
        # 梯度范数比（一个微批）
        def loss_fn(params):
            model.update(params)
            return mx.mean(nn.losses.cross_entropy(model(x), y))
        grads = mx.grad(loss_fn)(model.parameters())
        grad_stats = []
        b0 = grads["blocks"][0]
        for name in ["wqkv", "wo"]:
            g = b0[name]["weight"]
            p = model.blocks[0].__dict__.get(name).weight if False else None
        for key in ["wg", "wu", "wd"]:
            g = b0["ffn_w"][key]
            grad_stats.append((f"L0.ffn.{key}", rms(g) / rms(model.blocks[0].ffn_w[key])))
        g = b0["wqkv"]["weight"]
        grad_stats.insert(0, ("L0.attn.wqkv", rms(g) / rms(model.blocks[0].wqkv.weight)))
        print(f"\n===== {kind}（{tag}）val loss {ce:.4f} =====")
        print("逐层 RMS：")
        for name, r in rec:
            print(f"  {name:<12} {r:9.4f}")
        print("梯度范数/参数范数（L0）：")
        for name, r in grad_stats:
            print(f"  {name:<14} {r:.4f}")


if __name__ == "__main__":
    main()
