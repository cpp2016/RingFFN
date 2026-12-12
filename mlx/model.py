"""RingLM v2：支持两个家族。
  旧族（骨架 d=768 冻结）: A / R4 / R8 / R16 / Q4 / R4Q4
  新族（自相似族，b=a²，单旋钮 a）: D0 (a=1 稠密对照) / W2 (a=1/2) / W4 (a=1/4)

自相似族几何（d=768, h=2048=8d/3，每层恒 12d²）：
  流宽 d1 = d/a；中间宽 h1 = h/a；头数 = d1/64
  注意力窗 N = a·d（S=64 头对齐）；Gate/Up 窗 N1 = a·d；Down 窗 N2 = a·h
  所有投影相对局部性 = a²
  边界：嵌入查表 V×d + 稠密投影 d→d1；输出 lnf(d1) + 稠密投影 d1→d + 绑定头
  边界投影为一次性稠密（2×d·d1），模型级参数 +2·d·d1，如实报告
"""

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ring_kernel import pack_windows, ring_matmul

VOCAB = 32000
D0 = 768
LAYERS = 12
BF = mx.bfloat16


def mm16(a, b):
    return (a.astype(BF) @ b.astype(BF)).astype(mx.float32)


def make_dense_ffn(m, ds=D0, seed=0):
    rng = np.random.default_rng(seed)
    w = {
        "wg": mx.array(rng.normal(0, 1 / np.sqrt(ds), size=(m, ds)).astype(np.float32)),
        "wu": mx.array(rng.normal(0, 1 / np.sqrt(ds), size=(m, ds)).astype(np.float32)),
        "wd": mx.array(rng.normal(0, 1 / np.sqrt(m), size=(ds, m)).astype(np.float32)),
    }

    def ffn(x, p):
        return mm16(nn.silu(mm16(x, p["wg"].T)) * mm16(x, p["wu"].T), p["wd"].T)

    return ffn, w


def make_ring_ffn(m, S_up, N_up, S_dn, N_dn, ds=D0, seed=0, merged=True):
    G_up, rpg_up, K_up, _ = pack_windows(ds, m, N_up, S_up)
    G_dn, rpg_dn, K_dn, _ = pack_windows(m, ds, N_dn, S_dn)
    rng = np.random.default_rng(seed)
    w = {
        "wg": mx.array(rng.normal(0, 1 / np.sqrt(N_up), size=(G_up, K_up, rpg_up, S_up)).astype(np.float32)),
        "wu": mx.array(rng.normal(0, 1 / np.sqrt(N_up), size=(G_up, K_up, rpg_up, S_up)).astype(np.float32)),
        "wd": mx.array(rng.normal(0, 1 / np.sqrt(N_dn), size=(G_dn, K_dn, rpg_dn, S_dn)).astype(np.float32)),
    }
    Ks = {"up": K_up, "dn": K_dn}

    def ffn(x, p):
        # FFN 内路全程 bf16（fp32 中间量的搬运是 W 族反向的主要开销，实测 bwd −39%）
        hh = nn.silu(ring_matmul(x, p["wg"], Ks["up"], merged).astype(BF)) * \
             ring_matmul(x, p["wu"], Ks["up"], merged).astype(BF)
        return ring_matmul(hh, p["wd"], Ks["dn"], merged)

    return ffn, w, Ks


def make_ring_attn(ds, N, S=64, seed=0):
    """Q/K/V/O 各 ds→ds 环形，S=64 头对齐。"""
    G, rpg, K, _ = pack_windows(ds, ds, N, S)
    rng = np.random.default_rng(seed)
    w = [mx.array(rng.normal(0, 1 / np.sqrt(N), size=(G, K, rpg, S)).astype(np.float32)) for _ in range(4)]
    return w, K


class Block(nn.Module):
    def __init__(self, ds, heads, ffn_fn, ffn_w, ffn_ks=None, attn_w=None, attn_k=None):
        super().__init__()
        self.ds, self.heads, self.hd = ds, heads, ds // heads
        self.ln1 = nn.RMSNorm(ds)
        self.ln2 = nn.RMSNorm(ds)
        self.wqkv = nn.Linear(ds, 3 * ds, bias=False)
        self.wo = nn.Linear(ds, ds, bias=False)
        self.ffn_fn = ffn_fn
        self.ffn_w = ffn_w
        self.ffn_ks = ffn_ks
        self.attn_w = attn_w
        self.attn_k = attn_k

    def __call__(self, x):
        B, T, _ = x.shape
        h = self.ln1(x)
        if self.attn_w is not None:
            Wq, Wk, Wv, Wo = self.attn_w
            K = self.attn_k
            q, k, v = (ring_matmul(h, W, K) for W in (Wq, Wk, Wv))
        else:
            qkv = mm16(h, self.wqkv.weight.T)
            q, k, v = mx.split(qkv, 3, axis=-1)
        q, k, v = [t.reshape(B, T, self.heads, self.hd).transpose(0, 2, 1, 3).astype(BF)
                   for t in (q, k, v)]
        q = mx.fast.rope(q, self.hd, traditional=False, base=10000.0, scale=1.0, offset=0)
        k = mx.fast.rope(k, self.hd, traditional=False, base=10000.0, scale=1.0, offset=0)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / np.sqrt(self.hd), mask="causal")
        o = o.astype(mx.float32).transpose(0, 2, 1, 3).reshape(B, T, self.ds)
        if self.attn_w is not None:
            x = x + ring_matmul(o, Wo, self.attn_k)
        else:
            x = x + mm16(o, self.wo.weight.T)
        x = x + self.ffn_fn(self.ln2(x), self.ffn_w)
        return x


def build_w(kind, seed=0):
    """自相似族：D0(a=1) / W2(a=1/2) / W4(a=1/4)。返回 (blocks, boundary, dims)。"""
    a = {"D0": 1.0, "W2": 0.5, "W4": 0.25}[kind]
    d, h = D0, 2048
    d1 = round(d / a)          # 1536 / 3072 / 768
    h1 = round(h / a)          # 4096 / 8192 / 2048
    heads = d1 // 64
    N = round(a * d)           # 384 / 192 / 768（注意力与 Gate/Up 共用）
    N2 = round(a * h)          # 1024 / 512 / 2048
    mk, attn_cfg = [], (None, None)
    for i in range(LAYERS):
        if a == 1.0:
            ffn_fn, ffn_w = make_dense_ffn(h1, d1, seed * 100 + i)
            ffn_ks = None
            attn_w, attn_k = None, None
        else:
            # Gate/Up：D 环，窗口 N；Down：h1 环，窗口 N2
            ffn_fn, ffn_w, ffn_ks = make_ring_ffn(h1, _pick_S(d1, h1, N), N, _pick_S(h1, d1, N2), N2, ds=d1, seed=seed * 100 + i)
            attn_w, attn_k = make_ring_attn(d1, N, S=64, seed=seed * 100 + i)
        mk.append(Block(d1, heads, ffn_fn, ffn_w, ffn_ks, attn_w, attn_k))
    boundary = None  # a=1 无边界投影
    if a != 1.0:
        rng = np.random.default_rng(seed + 5)
        LeCun_in = 1 / np.sqrt(d)
        boundary = {"proj_in": mx.array((rng.normal(0, LeCun_in, size=(d1, d))).astype(np.float32)),
                    "proj_out": mx.array((rng.normal(0, LeCun_in, size=(d, d1))).astype(np.float32))}
    return {"blocks": mk, "boundary": boundary, "d1": d1, "heads": heads, "a": a}


def _pick_S(d_in, d_out, N):
    """在 S | d_in、rpg=S·d_out/d_in 整数、K=N/S∈{1..6} 内选最大对齐 S。"""
    best = None
    for S in range(d_in, 0, -1):
        if d_in % S:
            continue
        if N % S == 0 and (S * d_out) % d_in == 0 and 1 <= N // S <= 6:
            return S
    raise ValueError(f"无对齐切法: d_in={d_in} d_out={d_out} N={N}")


class RingLM(nn.Module):
    def __init__(self, kind, seed=0):
        super().__init__()
        rng = np.random.default_rng(seed + 999)
        self.embed = mx.array(rng.normal(0, 0.02, size=(VOCAB, D0)).astype(np.float32))
        self.kind = kind
        if kind in ("D0", "W2", "W4"):
            w = build_w(kind, seed)
            self.blocks = w["blocks"]
            self.boundary = w["boundary"]
            self.d1 = w["d1"]
            self.a = w["a"]
        else:
            self.d1 = D0
            self.a = 1.0
            self.boundary = None
            mk = []
            for i in range(LAYERS):
                if kind == "A":
                    ffn_fn, ffn_w = make_dense_ffn(1152, D0, seed * 100 + i)
                    mk.append(Block(D0, 12, ffn_fn, ffn_w))
                elif kind in ("R4", "R8", "R16"):
                    cfg = {"R4": (6144, 96, 192, 384, 384), "R8": (12288, 48, 96, 384, 384),
                           "R16": (24576, 24, 48, 384, 384)}[kind]
                    ffn_fn, ffn_w, _ = make_ring_ffn(*cfg, seed=seed * 100 + i)
                    mk.append(Block(D0, 12, ffn_fn, ffn_w))
                elif kind in ("Q4", "R4Q4"):
                    base = "A" if kind == "Q4" else "R4"
                    if base == "A":
                        ffn_fn, ffn_w = make_dense_ffn(1152, D0, seed * 100 + i)
                    else:
                        ffn_fn, ffn_w, _ = make_ring_ffn(6144, 96, 192, 384, 384, seed=seed * 100 + i)
                    aw, ak = make_ring_attn(D0, 192, S=64, seed=seed * 100 + i)
                    mk.append(Block(D0, 12, ffn_fn, ffn_w, None, aw, ak))
                else:
                    raise ValueError(kind)
            self.blocks = mk
        self.lnf = nn.RMSNorm(self.d1)

    def __call__(self, idx):
        x = self.embed[idx]
        if self.boundary is not None:
            x = mm16(x, self.boundary["proj_in"].T)
        for b in self.blocks:
            x = b(x)
        x = self.lnf(x)
        if self.boundary is not None:
            x = mm16(x, self.boundary["proj_out"].T)
        return mm16(x, self.embed.T)  # 绑定头（d 维）

    def n_params_ffn(self):
        def n(p):
            return int(np.prod(p.shape)) if isinstance(p, mx.array) else sum(n(v) for v in p.values())
        return sum(n(b.ffn_w) for b in self.blocks)


def flatten_params(tree, prefix=""):
    out = {}
    for k, v in tree.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten_params(v, key))
        else:
            out[key] = v
    return out
