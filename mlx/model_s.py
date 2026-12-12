"""滑动环形模型（自相似族，b=a），两个配置：
  S4  : a=1/4，d1=1536，h1=4096，注意力窗 384，Gate/Up 窗 384，Down 窗 1024
  S16 : a=1/16，d1=3072，h1=8192，注意力窗 192，Gate/Up 窗 192，Down 窗 512
每层参数恒为 12d² = 7,077,888（注意力 4·d1·N，FFN 2·h1·N1 + d1·N2）。
投影语义统一为滑动连接（slide_proj.TiledPlan）：锚点 floor(i·d_in/d_out)，窗口居中。
边界（嵌入后、输出前）为稠密投影 768↔d1，与 D0 同口径之外的唯一额外参数，已如实记录。
"""

import numpy as np
import mlx.core as mx
import mlx.nn as nn

from model import VOCAB, D0, LAYERS, BF, mm16, flatten_params, Block
from slide_proj import TiledPlan

H0 = 2048  # 原始 h = 8d/3 对应 d=768 时的 2048


def pick_R(d_out, N, d_in=None):
    """效率参数（语义无关）：整除 d_out 的最大 R，使段长 L ≤ 2N（浪费不超过 2 倍）。"""
    from slide_proj import anchors
    if d_in is None:
        divs = [r for r in range(1, d_out + 1) if d_out % r == 0]
        return min(divs, key=lambda r: (abs(r - N), -r))
    a = anchors(d_in, d_out, N)
    best = 1
    for R in range(1, d_out + 1):
        if d_out % R:
            continue
        starts = a[::R]
        span = max(int(((a[g * R:(g + 1) * R] - starts[g]) % d_in).max()) for g in range(d_out // R))
        if span + N <= 2 * N:
            best = max(best, R)
    return best


def config(kind):
    a = {"S4": 0.25, "S4H12": 0.25, "S16": 1 / 16}[kind]
    d1 = round(D0 / np.sqrt(a))          # 1536 / 3072
    h1 = round(H0 / np.sqrt(a))          # 4096 / 8192
    N = round(a * d1)                    # 384 / 192（注意力与 Gate/Up 窗）
    N2 = round(a * h1)                   # 1024 / 512（Down 窗）
    # 头划分：默认等 head 维度 64（与 D0 一致，RoPE/score 统计不变）；
    # S4H12 为等 head 数（12，与 D0 相同），hd = d1/12 = 128。参数量与 FLOPs 完全相同。
    heads = 12 if kind == "S4H12" else d1 // 64
    return dict(d1=d1, h1=h1, N=N, N2=N2, heads=heads, hd=d1 // heads)


class SBlock(nn.Module):
    def __init__(self, cfg, seed):
        super().__init__()
        d1, h1, N, N2 = cfg["d1"], cfg["h1"], cfg["N"], cfg["N2"]
        self.d1, self.heads, self.hd = d1, cfg["heads"], cfg["hd"]
        rng = np.random.default_rng(seed)
        self.ln1 = nn.RMSNorm(d1)
        self.ln2 = nn.RMSNorm(d1)
        # 注意力：d1→d1 方形，锚点 i，窗口 N（滑动，无块）
        self.plan_attn = TiledPlan(d1, d1, N, pick_R(d1, N, d1))
        self.attn_w = [mx.array(rng.normal(0, 1 / np.sqrt(N), size=(d1, N)).astype(np.float32))
                       for _ in range(4)]
        # FFN：Gate/Up d1→h1（窗 N），Down h1→d1（窗 N2）
        self.plan_up = TiledPlan(d1, h1, N, pick_R(h1, N, d1))
        self.plan_dn = TiledPlan(h1, d1, N2, pick_R(d1, N2, h1))
        self.ffn_w = {
            "wg": mx.array(rng.normal(0, 1 / np.sqrt(N), size=(h1, N)).astype(np.float32)),
            "wu": mx.array(rng.normal(0, 1 / np.sqrt(N), size=(h1, N)).astype(np.float32)),
            "wd": mx.array(rng.normal(0, 1 / np.sqrt(N2), size=(d1, N2)).astype(np.float32)),
        }

    def __call__(self, x):
        B, T, _ = x.shape
        h = self.ln1(x).astype(BF)
        Wq, Wk, Wv, Wo = [w.astype(BF) for w in self.attn_w]
        q = self.plan_attn(h, Wq)
        k = self.plan_attn(h, Wk)
        v = self.plan_attn(h, Wv)
        q, k, v = [t.reshape(B, T, self.heads, self.hd).transpose(0, 2, 1, 3) for t in (q, k, v)]
        q = mx.fast.rope(q, self.hd, traditional=False, base=10000.0, scale=1.0, offset=0)
        k = mx.fast.rope(k, self.hd, traditional=False, base=10000.0, scale=1.0, offset=0)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / np.sqrt(self.hd), mask="causal")
        o = o.transpose(0, 2, 1, 3).reshape(B, T, self.d1)
        x = x + self.plan_attn(o, Wo).astype(mx.float32)

        h2 = self.ln2(x).astype(BF)
        wg, wu, wd = [self.ffn_w[k_].astype(BF) for k_ in ("wg", "wu", "wd")]
        hh = nn.silu(self.plan_up(h2, wg)) * self.plan_up(h2, wu)
        x = x + self.plan_dn(hh, wd).astype(mx.float32)
        return x


def _ckpt_block(block, x):
    """梯度检查点：反向时重算本 block，不保存其中间激活（SDPA 的 B·H·T² 中间量不再跨层驻留）。"""
    def f(xx, p):
        block.update(p)
        return block(xx)
    return mx.checkpoint(f)(x, block.parameters())


class SlideLM(nn.Module):
    def __init__(self, kind, seed=0):
        super().__init__()
        cfg = config(kind)
        self.cfg = cfg
        rng = np.random.default_rng(seed + 999)
        self.embed = mx.array(rng.normal(0, 0.02, size=(VOCAB, D0)).astype(np.float32))
        self.boundary = {
            "proj_in": mx.array(rng.normal(0, 1 / np.sqrt(D0), size=(cfg["d1"], D0)).astype(np.float32)),
            "proj_out": mx.array(rng.normal(0, 1 / np.sqrt(D0), size=(D0, cfg["d1"])).astype(np.float32)),
        }
        self.blocks = [SBlock(cfg, seed * 100 + i) for i in range(LAYERS)]
        self.lnf = nn.RMSNorm(cfg["d1"])

    def __call__(self, idx):
        x = mm16(self.embed[idx], self.boundary["proj_in"].T)
        for b in self.blocks:
            x = _ckpt_block(b, x)
        x = mm16(self.lnf(x), self.boundary["proj_out"].T)
        return mm16(x, self.embed.T)

    def n_params_ffn(self):
        return sum(int(np.prod(v.shape)) for b in self.blocks for v in b.ffn_w.values())


def make_slide_ffn(m, N_up, N_dn, ds=D0, seed=0):
    """真滑动环形 FFN：Gate/Up ds→m 窗 N_up，Down m→ds 窗 N_dn。"""
    rng = np.random.default_rng(seed)
    plan_up = TiledPlan(ds, m, N_up, pick_R(m, N_up, ds))
    plan_dn = TiledPlan(m, ds, N_dn, pick_R(ds, N_dn, m))
    w = {
        "wg": mx.array(rng.normal(0, 1 / np.sqrt(N_up), size=(m, N_up)).astype(np.float32)),
        "wu": mx.array(rng.normal(0, 1 / np.sqrt(N_up), size=(m, N_up)).astype(np.float32)),
        "wd": mx.array(rng.normal(0, 1 / np.sqrt(N_dn), size=(ds, N_dn)).astype(np.float32)),
    }

    def ffn(h, w):
        hb = h.astype(BF)
        hh = nn.silu(plan_up(hb, w["wg"].astype(BF))) * plan_up(hb, w["wu"].astype(BF))
        return plan_dn(hh.astype(BF), w["wd"].astype(BF)).astype(mx.float32)

    return ffn, w


class R4SLM(nn.Module):
    """把 R4 做对（真滑动环形）：稠密注意力 d=768（12 头 × 64）+ 环形 FFN（h=6144, N_up=192, N_dn=384）。

    与 A 的唯一差别是 FFN 连接图：A 是稠密 h=1152，本臂是环形 h=6144。
    每层 FFN 同为 2,654,208 参数、同乘加数，注意力完全一致。
    """

    def __init__(self, seed=0, h=6144, N_up=192, N_dn=384):
        super().__init__()
        self.d1, self.a = D0, 1.0
        self.h, self.N_up, self.N_dn = h, N_up, N_dn
        rng = np.random.default_rng(seed + 999)
        self.embed = mx.array(rng.normal(0, 0.02, size=(VOCAB, D0)).astype(np.float32))
        self.blocks = []
        for i in range(LAYERS):
            fn, w = make_slide_ffn(h, N_up, N_dn, D0, seed * 100 + i)
            self.blocks.append(Block(D0, 12, fn, w))
        self.lnf = nn.RMSNorm(D0)

    def __call__(self, idx):
        x = self.embed[idx]
        for b in self.blocks:
            x = _ckpt_block(b, x)
        return mm16(self.lnf(x), self.embed.T)

    def n_params_ffn(self):
        return sum(int(np.prod(v.shape)) for b in self.blocks for v in b.ffn_w.values())
