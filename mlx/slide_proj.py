"""滑动环形投影（MLX），语义定义：

  输出行 i（隐藏向量第 i 个元素）的锚点   i_m = floor(i * d_in / d_out)
  窗口位置                              [i_m - N/2 + 1, ..., i_m + N/2]（环上取模 d_in）
  y_i = sum_k W[i,k] * x[(i_m - N/2 + 1 + k) mod d_in]

方形（d_in = d_out）时每行锚点唯一、无块；非方形时整数锚点相同的相邻行共享窗口。
工程实现：每 R 个相邻输出行共用一段连续输入，段内做一次带状小矩阵 GEMM。
R 只是效率参数，不改变语义。
"""

import numpy as np
import mlx.core as mx


def anchors(d_in, d_out, N):
    """每个输出行的窗口起点（环上取模）。"""
    im = np.arange(d_out) * d_in // d_out
    return (im - (N // 2 - 1)) % d_in


def reference(x, W, d_in):
    """逐行 gather：语义基准。x [..., d_in]，W [d_out, N]。"""
    d_out, N = W.shape
    a = anchors(d_in, d_out, N)
    idx = mx.array((a[:, None] + np.arange(N)) % d_in)
    return mx.sum(x[..., idx] * W, axis=-1)


class TiledPlan:
    """预计算带状分块的索引（与权重无关，只依赖形状）。"""

    def __init__(self, d_in, d_out, N, R):
        assert d_out % R == 0, "R 必须整除 d_out"
        self.d_in, self.d_out, self.N, self.R = d_in, d_out, N, R
        G = d_out // R
        a = anchors(d_in, d_out, N)
        seg_start = a[::R]                                  # 每块段的起点 [G]
        offs = (a - np.repeat(seg_start, R)) % d_in         # 行内相对偏移 [d_out]
        L = int(offs.max()) + N                             # 段长（统一）
        self.L = L
        self.seg_idx = mx.array((seg_start[:, None] + np.arange(L)) % d_in)  # [G, L]
        # src[g, r, q] = 第 k 个权重落在段内位置 q 时取 k；无元素处取 N（指向零列）
        src = np.full((G, R, L), N, dtype=np.int32)
        for g in range(G):
            for r in range(R):
                i = g * R + r
                src[g, r, offs[i] + np.arange(N)] = np.arange(N)
        self.src = mx.array(src)

    def band(self, W):
        """W [d_out, N] → 带状小矩阵 [G, R, L]（零填充）。"""
        G = self.d_out // self.R
        Wp = mx.concatenate([W, mx.zeros((self.d_out, 1), dtype=W.dtype)], axis=1)
        Wp = Wp.reshape(G, self.R, self.N + 1)
        return mx.take_along_axis(Wp, self.src, axis=2)

    def __call__(self, x, W):
        """x [..., d_in] → [..., d_out]。"""
        lead = x.shape[:-1]
        T = int(np.prod(lead)) if lead else 1
        xt = x.reshape(T, self.d_in)
        seg = xt[:, self.seg_idx]                           # [T, G, L] 段复制
        seg = seg.transpose(1, 0, 2)                        # [G, T, L]
        M = self.band(W)                                    # [G, R, L]
        y = mx.matmul(seg, M.transpose(0, 2, 1))            # [G, T, R]
        y = y.transpose(1, 0, 2).reshape(*lead, self.d_out)
        return y


def _reference(x, W, d_in):
    """逐行语义基准：a_i = floor(i·d_in/d_out) - (N/2-1)，环上取模。"""
    d_out, N = W.shape
    a = anchors(d_in, d_out, N)
    idx = mx.array((a[:, None] + np.arange(N)) % d_in)
    return mx.sum(x[..., idx] * W, axis=-1)


if __name__ == "__main__":
    import numpy as np

    def _pick_R(d_in, d_out, N):
        """整除 d_out 的最大 R，使段长不超过 2N（与 model_s.pick_R 同义）。"""
        best = 1
        for r in range(1, d_out + 1):
            if d_out % r:
                continue
            a = anchors(d_in, d_out, N)
            starts = a[::r]
            span = max(int(((a[g * r:(g + 1) * r] - starts[g]) % d_in).max())
                       for g in range(d_out // r))
            if span + N <= 2 * N:
                best = max(best, r)
        return best

    rng = np.random.default_rng(0)
    cases = [
        (12, 30, 4),      # 升维，跨环尾
        (12, 30, 6),
        (8, 8, 4),        # 方形
        (1536, 4096, 384),  # S4 Gate/Up
        (4096, 1536, 1024), # S4 Down
    ]
    for d_in, d_out, N in cases:
        R = _pick_R(d_in, d_out, N)
        plan = TiledPlan(d_in, d_out, N, R)
        x = mx.array(rng.normal(size=(3, d_in)).astype(np.float32))
        W = mx.array((0.05 * rng.normal(size=(d_out, N))).astype(np.float32))
        y = plan(x, W)
        ref = _reference(x, W, d_in)
        fwd = float(mx.max(mx.abs(y - ref)))

        G = mx.array(rng.normal(size=y.shape).astype(np.float32))
        gx, gW = mx.grad(lambda a, b: mx.sum(plan(a, b) * G), argnums=(0, 1))(x, W)
        rgx, rgW = mx.grad(lambda a, b: mx.sum(_reference(a, b, d_in) * G),
                           argnums=(0, 1))(x, W)
        dx = float(mx.max(mx.abs(gx - rgx)))
        dW = float(mx.max(mx.abs(gW - rgW)))
        ok = fwd < 1e-4 and dx < 1e-4 and dW < 1e-4
        print(f"{'PASS' if ok else 'FAIL'}  {d_in}->{d_out} N={N} R={R} "
              f"fwd={fwd:.2e} dx={dx:.2e} dW={dW:.2e}")
        assert ok

    print("=== slide_proj 全部对拍通过 ===")
