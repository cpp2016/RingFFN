"""RingFFN 块对齐环形投影：MLX kernel + NumPy 语义对拍。

连接图语义（docs/design-note.zh.md 第 2 节，C 分块版）：
    y_i = sum_{k<N} w[i,k] * x[(a_i + k) mod d_in],
    p_i = floor(i * d_in / d_out),  a_i = S * floor(p_i / S),  N = K * S

本文件证明并实测：在约束
    (1) d_in % S == 0            （输入可整切块）
    (2) rpg = S * d_out / d_in 为整数（每组输出行数一致）
    (3) N = K * S
下，"窗口起点落在块边界"的逐行定义恒等于分组视图：
    输出第 g 组（行 g*rpg .. (g+1)*rpg-1）读输入块 (g .. g+K-1) mod G，
    其中 G = d_in / S，且输出组数 == 输入块数 == G。
因此整个投影 = K 次批量 GEMM（循环 roll 一次），无 gather。
"""

import numpy as np
import mlx.core as mx

BF = mx.bfloat16

# ---------------------------------------------------------------- 语义基准（NumPy）


def window_indices(d_in, d_out, n, S):
    """逐行定义：返回 idx[i] = [(a_i + k) mod d_in for k in range(n)]。"""
    p = np.arange(d_out) * d_in // d_out
    a = (p // S) * S
    return (a[:, None] + np.arange(n)) % d_in


def reference_forward(x, W_rowwise, idx):
    """逐行 gather + einsum，语义基准。x [T, d_in]，W_rowwise [d_out, N]。"""
    return np.einsum("ton,on->to", x[:, idx], W_rowwise)


# ---------------------------------------------------------------- MLX kernel


def ring_matmul(x, W, K, merged=False, bf16=True):
    """块对齐环形投影。

    x: [T, d_in]
    W: [G, K, rpg, S]，G = d_in/S == d_out/rpg
    merged=True：把 K 拍合并成单次 bmm（权重视为 [G, rpg, K*S]），
    更少 launch、更长内积维度，代价是 K 份激活副本。
    返回 [T, d_out]
    """
    T = int(np.prod(x.shape[:-1])) if x.ndim > 2 else x.shape[0]
    lead = x.shape[:-1]
    G, K_, rpg, S = W.shape
    assert K_ == K
    # 混合精度：fp32 进出、bf16 计算（与 mm16 语义一致；fp32 瘦 bmm 在 Metal 上极慢）
    out_dtype = x.dtype
    if bf16 and x.dtype != BF:
        x = x.astype(BF)
    if bf16 and W.dtype != BF:
        W = W.astype(BF)
    xb = mx.reshape(x, (T, G, S))  # 输入块视图
    if merged and K > 1:
        xs = mx.stack([mx.roll(xb, -j, axis=1) for j in range(K)], axis=2)  # [T, G, K, S]
        xs = xs.reshape(T, G, K * S).transpose(1, 2, 0)                     # [G, K*S, T]
        Wm = W.transpose(0, 2, 1, 3).reshape(G, rpg, K * S)  # [G, rpg, K*S]
        y = mx.matmul(Wm, xs)                                # [G, rpg, T]
    else:
        outs = []
        for j in range(K):
            xs_j = xb if j == 0 else mx.roll(xb, -j, axis=1)  # xs_j[:, g] = xb[:, (g+j)%G]
            # [G, rpg, S] @ [G, S, T] -> [G, rpg, T]
            outs.append(mx.matmul(W[:, j], xs_j.transpose(1, 2, 0)))
        y = outs[0]
        for o in outs[1:]:
            y = y + o
    # [G, rpg, T] -> [T, G, rpg] -> [..., d_out]
    y = y.transpose(2, 0, 1).reshape(*lead, G * rpg)
    return y.astype(out_dtype)


def pack_windows(d_in, d_out, N, S):
    """校验对齐约束并返回 (G, rpg, K)；同时返回逐行窗口 idx 供对拍。"""
    assert d_in % S == 0, f"d_in={d_in} 不能被 S={S} 整块"
    rpg_num = S * d_out
    assert rpg_num % d_in == 0, f"每组行数 S*d_out/d_in = {rpg_num}/{d_in} 不是整数"
    rpg = rpg_num // d_in
    assert N % S == 0, f"N={N} 不是 S={S} 的整数倍"
    K = N // S
    G = d_in // S
    assert d_out % rpg == 0 and d_out // rpg == G, "输出组数 != 输入块数"
    idx = window_indices(d_in, d_out, N, S)
    # 验证分组视图 == 逐行定义：组 g 的行窗口起点都是 g*S
    starts = idx[:, 0]
    expect = (np.arange(d_out) // rpg) * S
    assert (starts == expect).all(), "分组视图与逐行定义不一致"
    return G, rpg, K, idx


def scatter_to_dense(W_packed, d_in, d_out, N, S):
    """把 [G, K, rpg, S] 打包权重摊回稠密掩码矩阵 [d_out, d_in]（对拍/参考用）。"""
    G, rpg, K, idx = pack_windows(d_in, d_out, N, S)
    Wd = np.zeros((d_out, d_in), dtype=W_packed.dtype)
    for g in range(G):
        for r in range(rpg):
            i = g * rpg + r
            Wd[i, idx[i]] = W_packed[g, :, r, :].reshape(N)
    return Wd


# ---------------------------------------------------------------- 对拍


def run_checks():
    rng = np.random.default_rng(7)

    # 1) 文档小例子：d=8, N=4, S=2，窗口须等于文档断言
    idx = window_indices(8, 8, 4, 2)
    assert idx[0].tolist() == [0, 1, 2, 3]
    assert idx[-1].tolist() == [6, 7, 0, 1], "文档断言：分块版最后两行读 [6,7,0,1]"
    idx_b = window_indices(8, 8, 4, 1)
    assert idx_b[-1].tolist() == [7, 0, 1, 2], "文档断言：逐行版最后一行读 [7,0,1,2]"
    print("PASS  文档小例子窗口（含跨环尾）")

    # 2) 主实验配置 + 任意满足约束的矩形配置：前向对拍（fp32, 严格）
    configs = [
        # (d_in, d_out, N_up/window, S)   说明
        (768, 6144, 192, 96),   # R4 Gate/Up
        (6144, 768, 384, 192),  # R4 Down
        (768, 12288, 96, 48),   # R8 Gate/Up
        (12288, 768, 384, 192), # R8 Down
        (768, 24576, 48, 24),   # R16 Gate/Up
        (24576, 768, 384, 192), # R16 Down
        (768, 768, 192, 64),    # QKVO 环形（S=64 对齐 head）
        (12, 30, 4, 2),         # 任意矩形 K=2
        (12, 30, 6, 2),         # 任意矩形 K=3
        (8, 8, 4, 2),           # 方形小例
    ]
    for (di, do, N, S) in configs:
        G, rpg, K, idx = pack_windows(di, do, N, S)
        T = 5
        x = rng.normal(size=(T, di)).astype(np.float32)
        Wp = rng.normal(size=(G, K, rpg, S)).astype(np.float32)

        # MLX kernel 前向
        y_mlx = ring_matmul(mx.array(x), mx.array(Wp), K, bf16=False)
        y_mlx = np.array(y_mlx)

        # 语义基准：逐行 gather + einsum
        W_row = Wp.transpose(0, 2, 1, 3).reshape(G * rpg, K * S)  # [G,rpg,K,S] -> [d_out, N]
        y_ref = reference_forward(x, W_row, idx)
        err = np.abs(y_mlx - y_ref).max()
        assert err < 1e-4, f"前向不一致: {di}->{do} err={err}"
        print(f"PASS  前向 {di:>5}->{do:<5} N={N:<3} S={S:<3} K={K}  max_err={err:.2e}")

    # 3) 梯度对拍：MLX autograd vs 稠密掩码 autograd
    for (di, do, N, S) in [(768, 6144, 192, 96), (6144, 768, 384, 192), (12, 30, 6, 2)]:
        G, rpg, K, idx = pack_windows(di, do, N, S)
        T = 4
        x0 = rng.normal(size=(T, di)).astype(np.float32)
        Wp0 = (0.05 * rng.normal(size=(G, K, rpg, S))).astype(np.float32)
        R = rng.normal(size=(T, do)).astype(np.float32)

        x_mx = mx.array(x0)
        W_mx = mx.array(Wp0)

        def loss_ring(x, W):
            return (ring_matmul(x, W, K, bf16=False) * mx.array(R)).sum()

        gx, gW = mx.grad(loss_ring), mx.grad(loss_ring, argnums=1)
        dx_ring = np.array(gx(x_mx, W_mx))
        dW_ring = np.array(gW(x_mx, W_mx))

        # 稠密掩码参考
        Wd = scatter_to_dense(Wp0, di, do, N, S)

        def loss_dense(x, Wd_mx):
            return ((x @ Wd_mx.T) * mx.array(R)).sum()

        dx_ref = np.array(mx.grad(loss_dense)(mx.array(x0), mx.array(Wd)))
        dW_ref = np.array(mx.grad(loss_dense, argnums=1)(mx.array(x0), mx.array(Wd)))
        # 打包权重梯度摊回稠密位置
        dW_ring_dense = scatter_to_dense(dW_ring, di, do, N, S)

        ex = np.abs(dx_ring - dx_ref).max()
        # 权重梯度只在窗口支撑集内可比（稠密代理在窗口外的梯度对环形图无意义）
        support = np.zeros((do, di), dtype=bool)
        for i in range(do):
            support[i, idx[i]] = True
        ew = np.abs(dW_ring_dense[support] - dW_ref[support]).max()
        outside = np.abs(dW_ring_dense[~support]).max()
        assert ex < 1e-4 and ew < 1e-4, f"梯度不一致: {di}->{do} ex={ex} ew={ew}"
        assert outside == 0.0, f"支撑集外权重梯度应为 0: {outside}"
        print(f"PASS  梯度 {di:>5}->{do:<5} 输入梯度 err={ex:.2e}  支撑内权重梯度 err={ew:.2e}  支撑外=0 ✓")

    # 4) bf16 稳定性 sanity
    di, do, N, S = 768, 6144, 192, 96
    G, rpg, K, idx = pack_windows(di, do, N, S)
    x = rng.normal(size=(3, di))
    Wp = (0.05 * rng.normal(size=(G, K, rpg, S)))
    y32 = np.array(ring_matmul(mx.array(x.astype(np.float32)), mx.array(Wp.astype(np.float32)), K))
    y16 = np.array(ring_matmul(mx.array(x).astype(mx.bfloat16), mx.array(Wp).astype(mx.bfloat16), K).astype(mx.float32))
    rel = np.abs(y32 - y16).max() / np.abs(y32).max()
    assert rel < 0.05, f"bf16 相对误差过大: {rel}"
    print(f"PASS  bf16 sanity  rel_err={rel:.2e}")

    # 5) 预算表
    print("\n预算核算（P/层 = 2*m*N_up + d*N_down）")
    d = 768
    rows = [
        ("A   稠密 m=1152", 3 * d * 1152, None),
        ("R4  m=6144  N_up=192  N_dn=384", 2 * 6144 * 192 + d * 384, 2 * 6144 + d),
        ("R8  m=12288 N_up=96   N_dn=384", 2 * 12288 * 96 + d * 384, 2 * 12288 + d),
        ("R16 m=24576 N_up=48   N_dn=384", 2 * 24576 * 48 + d * 384, 2 * 24576 + d),
    ]
    for name, P, macs in rows:
        print(f"  {name:<36} P/层 = {P:,}" + (f"   前向MACs/层 = {macs:,}" if macs else ""))
    assert rows[1][1] == rows[0][1] == rows[2][1] == rows[3][1], "预算不等！"
    print("PASS  四组预算严格相等")

    print("\n=== 全部对拍通过 ===")


if __name__ == "__main__":
    run_checks()
