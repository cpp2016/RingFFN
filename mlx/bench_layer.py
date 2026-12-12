"""阶段 2：单层 SwiGLU 吞吐基准（MLX, bf16, M4 Max）。

对比 A（窄稠密）与 R4/R8/R16（块对齐环形，split / merged 两种 kernel）：
  - 每层前向耗时（decode T=1 / prefill 与微批 T=128, 8192, 16384）
  - fwd+bwd 耗时 → 推算每次 2.2B-token 训练墙钟
"""

import time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from ring_kernel import ring_matmul, pack_windows

D = 768
REPS = 24
WARM = 5


def make_dense_swiglu(m, seed=0):
    rng = np.random.default_rng(seed)
    p = [mx.array((0.02 * rng.normal(size=(m, D))).astype(np.float32)).astype(mx.bfloat16)
         for _ in range(2)]
    p.append(mx.array((0.02 * rng.normal(size=(D, m))).astype(np.float32)).astype(mx.bfloat16))

    def fwd(x, p):
        Wg, Wu, Wd = p
        h = nn.silu(x @ Wg.T) * (x @ Wu.T)
        return h @ Wd.T

    return fwd, p


def make_ring_swiglu(m, S_up, N_up, S_dn, N_dn, seed=0, merged=False, compiled=False):
    G_up, rpg_up, K_up, _ = pack_windows(D, m, N_up, S_up)
    G_dn, rpg_dn, K_dn, _ = pack_windows(m, D, N_dn, S_dn)
    rng = np.random.default_rng(seed)
    p = [mx.array((0.02 * rng.normal(size=(G_up, K_up, rpg_up, S_up))).astype(np.float32)).astype(mx.bfloat16),
         mx.array((0.02 * rng.normal(size=(G_up, K_up, rpg_up, S_up))).astype(np.float32)).astype(mx.bfloat16),
         mx.array((0.02 * rng.normal(size=(G_dn, K_dn, rpg_dn, S_dn))).astype(np.float32)).astype(mx.bfloat16)]

    def fwd(x, p):
        Wg, Wu, Wd = p
        h = nn.silu(ring_matmul(x, Wg, K_up, merged)) * ring_matmul(x, Wu, K_up, merged)
        return ring_matmul(h, Wd, K_dn, merged)

    if compiled:
        fwd = mx.compile(fwd)
    return fwd, p


def timeit(step, reps=REPS):
    for _ in range(WARM):
        mx.eval(step())
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        mx.eval(step())
        ts.append(time.perf_counter() - t0)
    return np.median(ts), np.percentile(ts, 95)


def bench_config(name, fwd, params, T):
    x = mx.random.normal((T, D)).astype(mx.bfloat16)
    R = mx.random.normal((T, D)).astype(mx.bfloat16)
    med_f, p95_f = timeit(lambda: fwd(x, params))

    def fwd_bwd():
        (fwd(x, params) * R).sum()
        mx.eval(mx.grad(lambda p: (fwd(x, p) * R).sum())(params))

    med_b, p95_b = timeit(fwd_bwd)
    print(f"  {name:<22} T={T:<6} fwd {med_f*1e3:8.2f} ms   fwd+bwd {med_b*1e3:8.2f} ms (p95 {p95_b*1e3:8.2f})")
    return med_f, med_b


if __name__ == "__main__":
    # merged kernel 正确性快检
    rng = np.random.default_rng(3)
    di, do, N, S = 12, 30, 4, 2
    G, rpg, K, idx = pack_windows(di, do, N, S)
    x = rng.normal(size=(5, di)).astype(np.float32)
    Wp = rng.normal(size=(G, K, rpg, S)).astype(np.float32)
    y0 = np.array(ring_matmul(mx.array(x), mx.array(Wp), K, False))
    y1 = np.array(ring_matmul(mx.array(x), mx.array(Wp), K, True))
    assert np.allclose(y0, y1, atol=1e-5), "merged kernel 与 split 不一致"
    print("merged kernel 正确性 ✓\n")

    configs = [
        ("A   dense m=1152", make_dense_swiglu(1152)),
        ("R4  Kdn=2 m=6144", make_ring_swiglu(6144, 96, 192, 192, 384, merged=True)),
        ("R4  Kdn=1 m=6144", make_ring_swiglu(6144, 96, 192, 384, 384, merged=True)),
        ("R8  Kdn=1 m=12288", make_ring_swiglu(12288, 48, 96, 384, 384, merged=True)),
        ("R16 Kdn=1 m=24576", make_ring_swiglu(24576, 24, 48, 384, 384, merged=True)),
        ("R4  Kdn=1 +compile", make_ring_swiglu(6144, 96, 192, 384, 384, merged=True, compiled=True)),
    ]
    print(f"单层 SwiGLU 基准，bf16，{REPS} 次中位数\n")
    results = {}
    for name, (fwd, params) in configs:
        for T in [1, 128, 8192, 16384]:
            results[(name, T)] = bench_config(name, fwd, params, T)

    print("\n训练墙钟推算：微批 16384 tokens，32 微批/步，4200 步（2.2B tokens），12 层，×1.5 注意力等开销")
    for name, _ in configs:
        if (name, 16384) not in results:
            continue
        med_b = results[(name, 16384)][1]
        per_step = med_b * 12 * 32 * 1.5
        hours = per_step * 4200 / 3600
        print(f"  {name:<22} 每步 ≈ {per_step:6.2f} s → 2.2B tokens ≈ {hours:6.1f} h/次")
