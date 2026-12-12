"""拆解第二层：通道相关性的环形衰减检验。

核心假设：训练能形成"适合局部组合"的表示 ⟺ 训练后 FFN 输入通道的相关性
随环上距离衰减。若 R4/R8 训练后的相关性是平坦的（与 A 一样与距离无关），
说明环形组织没有形成——质量差距是"结构未被利用"，而非"结构被利用但有噪声"。

输出每层：环上距离 d=1..6 桶的平均 |corr|，对比随机距离基线。
"""

import os
import sys

import mlx.core as mx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_scale import load_model, forward_instrumented

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def channel_corr(X):
    """X [T, C] → 相关矩阵 [C, C]。"""
    Z = (X - X.mean(0)) / (X.std(0) + 1e-6)
    return (Z.T @ Z) / X.shape[0]


def ring_decay_profile(C, n_bins=6):
    """按环上循环距离分桶平均 |corr|（对角除外）。"""
    Cn = C.shape[0]
    dist = np.abs(np.arange(Cn)[:, None] - np.arange(Cn)[None, :])
    dist = np.minimum(dist, Cn - dist)          # 环上循环距离，最大 Cn/2
    off = ~np.eye(Cn, dtype=bool)
    prof = []
    n_bins = min(n_bins, Cn // 2)
    for b in range(1, n_bins + 1):
        m = off & (dist == b)                    # 每桶=精确距离 b
        if m.sum() == 0:
            continue
        prof.append(float(np.abs(C)[m].mean()))
    return prof


def main():
    val = np.memmap(f"{ROOT}/data/val.bin", dtype=np.uint16, mode="r")
    chunk = np.array(val[: 8 * 1024 + 1], dtype=np.int32)
    x = mx.array(chunk[:-1].reshape(8, 1024))

    for kind, tag in [("A", "pilot_A_s0"), ("R4", "pilot_R4_s0"), ("R8", "pilot_R8_s0")]:
        path = f"{ROOT}/runs/{tag}/params.npz"
        if not os.path.exists(path):
            print(f"{tag}: 无检查点，跳过")
            continue
        model = load_model(kind, tag)
        # 只取 L6 的 FFN 输入（ln2 之后）与 Down 输入（hid）
        logits, _ = forward_instrumented(model, x)  # 热缓存
        # 手动走到 L6
        h = model.embed[x]
        B, T, _ = h.shape
        from model import D0 as D, BF, mm16
        HEADS, HD = 12, D // 12
        from ring_kernel import ring_matmul
        import mlx.nn as nn
        for i, b in enumerate(model.blocks):
            h1 = b.ln1(h)
            qkv = mm16(h1, b.wqkv.weight.T)
            q, k, v = [t.reshape(B, T, HEADS, HD).transpose(0, 2, 1, 3).astype(BF)
                       for t in mx.split(qkv, 3, axis=-1)]
            q = mx.fast.rope(q, HD, traditional=False, base=10000.0, scale=1.0, offset=0)
            k = mx.fast.rope(k, HD, traditional=False, base=10000.0, scale=1.0, offset=0)
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / np.sqrt(HD), mask="causal")
            o = o.astype(mx.float32).transpose(0, 2, 1, 3).reshape(B, T, D)
            h = h + mm16(o, b.wo.weight.T)
            ffn_in = b.ln2(h)
            if kind == "A":
                hid = nn.silu(mm16(ffn_in, b.ffn_w["wg"].T)) * mm16(ffn_in, b.ffn_w["wu"].T)
                h = h + mm16(hid, b.ffn_w["wd"].T)
            else:
                K_up = b.ffn_w["wg"].shape[1]
                K_dn = b.ffn_w["wd"].shape[1]
                hid = nn.silu(ring_matmul(ffn_in, b.ffn_w["wg"], K_up)) * ring_matmul(ffn_in, b.ffn_w["wu"], K_up)
                h = h + ring_matmul(hid, b.ffn_w["wd"], K_dn)
            if i == 6:
                X_in = np.array(ffn_in.reshape(-1, D))
                X_hid = np.array(hid.astype(mx.float32).reshape(-1, hid.shape[-1]))
                break

        C_in = channel_corr(X_in)
        C_hid = channel_corr(X_hid)
        prof_in = ring_decay_profile(C_in)     # 环 768（Gate/Up 输入）
        prof_hid = ring_decay_profile(C_hid)   # 环 m（Down 输入）
        flat_in = float(np.abs(C_in - np.eye(D))[np.triu_indices(D, 1)].mean())
        flat_hid = float(np.abs(C_hid - np.eye(X_hid.shape[1]))[np.triu_indices(X_hid.shape[1], 1)].mean())
        print(f"\n===== {tag}（L6）=====")
        print(f"  FFN输入(768环) 距离桶 |corr|: " + " ".join(f"{v:.3f}" for v in prof_in) + f"   全均值 {flat_in:.3f}")
        print(f"  hid({X_hid.shape[1]}环) 距离桶 |corr|:  " + " ".join(f"{v:.3f}" for v in prof_hid) + f"   全均值 {flat_hid:.3f}")


if __name__ == "__main__":
    main()


def audit_sliding(tag):
    """R4S（稠密注意力 + 逐行滑动环形 FFN）的 L6 环距相关性。

    与 audit_corr.main 的块对齐路径分开，因为 R4S 的 FFN 走 TiledPlan 而非 ring_matmul。
    """
    import mlx.nn as nn

    from model_s import R4SLM, pick_R
    from slide_proj import TiledPlan
    from train import _rebuild, unflatten

    path = f"{ROOT}/runs/{tag}/params.npz"
    if not os.path.exists(path):
        print(f"{tag}: 无检查点，跳过")
        return
    model = R4SLM(seed=0)
    z = np.load(path, allow_pickle=True)
    model.update(unflatten({k: _rebuild(v) for k, v in z.items()}))

    val = np.memmap(f"{ROOT}/data/val.bin", dtype=np.uint16, mode="r")
    chunk = np.array(val[: 4 * 1024 + 1], dtype=np.int32)
    x = mx.array(chunk[:-1].reshape(4, 1024))

    from model import BF, D0 as D, mm16
    HEADS, HD = 12, D // 12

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
        o = o.astype(mx.float32).transpose(0, 2, 1, 3).reshape(B, T, D)
        h = h + mm16(o, b.wo.weight.T)

        ffn_in = b.ln2(h)
        wg, wu, wd = b.ffn_w["wg"], b.ffn_w["wu"], b.ffn_w["wd"]
        plan_up = TiledPlan(D, wg.shape[0], wg.shape[1], pick_R(wg.shape[0], wg.shape[1], D))
        plan_dn = TiledPlan(wg.shape[0], D, wd.shape[1], pick_R(D, wd.shape[1], wg.shape[0]))
        hb = ffn_in.astype(BF)
        hid = nn.silu(plan_up(hb, wg.astype(BF))) * plan_up(hb, wu.astype(BF))
        h = h + plan_dn(hid.astype(BF), wd.astype(BF)).astype(mx.float32)
        if i == 6:
            break

    X_in = np.array(ffn_in.reshape(-1, D))
    X_hid = np.array(hid.astype(mx.float32).reshape(-1, hid.shape[-1]))
    for name, X in [("FFN输入(768环)", X_in), ("hid(6144环)", X_hid)]:
        C = channel_corr(X)
        prof = ring_decay_profile(C)
        flat = float(np.abs(C - np.eye(C.shape[0]))[np.triu_indices(C.shape[0], 1)].mean())
        print(f"  {name} 距离桶 |corr|: " + " ".join(f"{v:.3f}" for v in prof) +
              f"   全均值 {flat:.3f}")
