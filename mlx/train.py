"""阶段 4/5/6：训练循环。微批累积、AdamW、warmup+cosine、梯度裁剪、检查点。

用法：
  .venv/bin/python train.py --kind A    --seed 0 --steps 4200 --tag A_s0
  .venv/bin/python train.py --kind R16  --seed 0 --steps 4200 --tag R16_s0
数据：data/train.bin（uint16 memmap）；验证：data/val.bin。
"""

import argparse
import json
import os
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt_mod
import numpy as np

from model import RingLM, VOCAB
from model_s import SlideLM, R4SLM

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

MICRO_SEQS = 16  # 可由 --micro-seqs 覆盖；每步总量恒为 512 条序列
SEQ = 1024
MICRO_TOKENS = MICRO_SEQS * SEQ
MICRO_PER_STEP = 512 // MICRO_SEQS
LR_PEAK = 6e-4
LR_MIN_RATIO = 0.1
WARMUP_FRAC = 0.1
WEIGHT_DECAY = 0.1
CLIP = 1.0


def lr_at(step, total):
    warm = int(total * WARMUP_FRAC)
    if step < warm:
        return LR_PEAK * (step + 1) / warm
    t = (step - warm) / max(1, total - warm)
    return LR_PEAK * (LR_MIN_RATIO + (1 - LR_MIN_RATIO) * 0.5 * (1 + np.cos(np.pi * t)))


def micro_batches(mm, start_tok, n_micro, rng):
    """从 memmap 顺序取 n_micro 个微批；到流末尾则回到起点（并前进一个随机偏移）。"""
    total = len(mm)
    need = MICRO_TOKENS + 1
    out = []
    pos = start_tok % total
    for _ in range(n_micro):
        if pos + need > total:
            pos = rng.integers(0, 1024)  # 换代偏移，保持顺序确定
        chunk = np.array(mm[pos:pos + need], dtype=np.int32)
        pos += MICRO_TOKENS
        x = mx.array(chunk[:-1].reshape(MICRO_SEQS, SEQ))
        y = mx.array(chunk[1:].reshape(MICRO_SEQS, SEQ))
        out.append((x, y))
    return out, pos


VAL_SEQS = 32   # 验证切法固定，与 --micro-seqs 无关（见 2026-12-03 的记录）
VAL_MICRO = 8   # 8×32×1024 = 262,144 tokens，从 val.bin 起点开始


def val_loss(model, val_mm, n_micro=VAL_MICRO):
    """固定验证切片。

    2026-12-03：原先用 MICRO_TOKENS 切验证集，导致微批 16 的 run 只覆盖 131,072
    tokens、微批 32 的 run 覆盖 262,144 tokens。验证集后半段系统性低约 0.07 nats，
    于是不同微批的 run 不可直接比较。改为固定 VAL_SEQS，所有 run 用同一批 token。
    对 --micro-seqs 32 的 run，数值与改动前完全一致。
    """
    losses = []
    pos = 0
    need = VAL_SEQS * SEQ + 1
    for _ in range(n_micro):
        pos_end = min(pos + need, len(val_mm))
        chunk = np.array(val_mm[pos:pos_end], dtype=np.int32)
        if len(chunk) < need:
            break
        x = mx.array(chunk[:-1].reshape(VAL_SEQS, SEQ))
        y = mx.array(chunk[1:].reshape(VAL_SEQS, SEQ))
        logits = model(x)
        losses.append(float(mx.mean(nn.losses.cross_entropy(logits, y))))
        pos = pos_end
    return float(np.mean(losses))


def loss_and_grad(model, x, y):
    def loss_fn(params):
        model.update(params)
        logits = model(x)
        return mx.mean(nn.losses.cross_entropy(logits, y))

    loss, grads = mx.value_and_grad(loss_fn)(model.parameters())
    return loss, grads


def tree_add(a, b, scale=1.0):
    """两棵参数树逐元素相加（b 先缩放），返回新树。"""
    if isinstance(a, dict):
        return {k: tree_add(a[k], b[k], scale) for k in a}
    if isinstance(a, list):
        return [tree_add(x, y, scale) for x, y in zip(a, b)]
    return a + b * scale


def tree_scale(t, s):
    if isinstance(t, dict):
        return {k: tree_scale(v, s) for k, v in t.items()}
    if isinstance(t, list):
        return [tree_scale(v, s) for v in t]
    return t * s


def unflatten(flat):
    """扁平键（blocks.0.ffn_w.wg）还原嵌套树；纯数字段的字典转列表。"""
    tree = {}
    for k, v in flat.items():
        parts = k.split(".")
        cur = tree
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = v

    def listsify(d):
        if isinstance(d, dict):
            d = {k: listsify(v) for k, v in d.items()}
            if d and all(k.isdigit() for k in d):
                return [d[str(i)] for i in range(len(d))]
            return d
        return d
    return listsify(tree)


def _rebuild(v):
    """np.load 的对象数组/嵌套结构 → MLX 树叶（list of dicts / mx.array）。"""
    if isinstance(v, np.ndarray) and v.dtype == object:
        return [_rebuild(x) for x in v]
    if isinstance(v, np.ndarray):
        return mx.array(v)
    if isinstance(v, dict):
        return {k: _rebuild(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_rebuild(x) for x in v]
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True,
                    choices=["A", "R4", "R8", "R16", "Q4", "R4Q4", "D0", "W2", "W4", "S4", "S16", "S4H12", "R4S"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4200)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--micro-seqs", type=int, default=16)
    args = ap.parse_args()
    global MICRO_SEQS, MICRO_TOKENS, MICRO_PER_STEP
    MICRO_SEQS = args.micro_seqs
    MICRO_TOKENS = MICRO_SEQS * SEQ
    MICRO_PER_STEP = 512 // MICRO_SEQS
    tag = args.tag or f"{args.kind}_s{args.seed}"

    out_dir = os.path.join(ROOT, "runs", tag)
    os.makedirs(out_dir, exist_ok=True)
    from tensorboardX import SummaryWriter
    tb = SummaryWriter(os.path.join(out_dir, "tb"))
    train_mm = np.memmap(os.path.join(ROOT, "data", "train.bin"), dtype=np.uint16, mode="r")
    val_path = os.path.join(ROOT, "data", "val.bin")
    if os.path.exists(val_path) and os.path.getsize(val_path) > 0:
        val_mm = np.memmap(val_path, dtype=np.uint16, mode="r")
    else:
        print("val.bin 为空，冒烟用 train 末尾 2% 充当验证", flush=True)
        val_mm = train_mm[-max(MICRO_TOKENS * 40, len(train_mm) // 50):]

    mx.random.seed(args.seed)
    np.random.seed(args.seed)
    if args.kind in ("S4", "S16", "S4H12"):
        model = SlideLM(args.kind, seed=args.seed)
    elif args.kind == "R4S":
        model = R4SLM(seed=args.seed)
    else:
        model = RingLM(args.kind, seed=args.seed)
    n_ffn = model.n_params_ffn()
    if model.blocks[0].attn_w is not None:
        w = model.blocks[0].attn_w[0]
        n_attn = 4 * int(np.prod(w.shape))
    else:
        b0 = model.blocks[0]
        n_attn = int(np.prod(b0.wqkv.weight.shape)) + int(np.prod(b0.wo.weight.shape))

    opt = opt_mod.AdamW(learning_rate=LR_PEAK, betas=(0.9, 0.999),
                              weight_decay=WEIGHT_DECAY, bias_correction=True)
    # 注：当前版本 wd 施加于全部参数（含 norm/嵌入）；偏差已记入 docs/lab-notebook.zh.md，正式跑前决定是否细化

    rng = np.random.default_rng(args.seed)
    pos = 0
    log = []
    t0 = time.time()
    tok_done = 0
    print(f"[{tag}] FFN 参数(全部层) = {n_ffn:,} | 注意力 = {n_attn:,}/层 | 微批 {MICRO_SEQS}×{SEQ}", flush=True)

    # 断点续训：检查点含 params + opt state + step；存在则恢复
    resume_step = 0
    rj = f"{out_dir}/resume.json"
    if os.path.exists(rj):
        meta = json.load(open(rj))
        resume_step = meta["step"] + 1
        model.update(unflatten({k: _rebuild(v) for k, v in np.load(f"{out_dir}/params.npz", allow_pickle=True).items()}))
        opt.state = unflatten({k: _rebuild(v) for k, v in np.load(f"{out_dir}/opt.npz", allow_pickle=True).items()})
        if os.path.exists(f"{out_dir}/log.json"):
            log = json.load(open(f"{out_dir}/log.json"))
        pos = resume_step * MICRO_PER_STEP * MICRO_TOKENS
        tok_done = pos
        print(f"[{tag}] 从 step {resume_step} 恢复（params+opt 已加载，数据位置同步）", flush=True)

    for step in range(resume_step, args.steps):
        lr = lr_at(step, args.steps)
        opt.learning_rate = lr
        accum = None
        n_micro_done = 0
        micros, pos = micro_batches(train_mm, pos, MICRO_PER_STEP, rng)
        for (x, y) in micros:
            loss, grads = loss_and_grad(model, x, y)
            mx.eval(loss, grads)  # 懒执行必须逐微批强制求值，否则 32 份图撑爆内存
            clipped = opt_mod.clip_grad_norm(grads, CLIP)
            grads = clipped[0] if isinstance(clipped, tuple) else clipped
            mx.eval(grads)
            accum = grads if accum is None else tree_add(accum, grads)
            n_micro_done += 1
        accum = tree_scale(accum, 1.0 / n_micro_done)
        mx.eval(accum)
        opt.update(model, accum)
        mx.eval(model.parameters())
        tok_done += MICRO_PER_STEP * MICRO_TOKENS

        if step % args.log_every == 0 or step == args.steps - 1:
            el = time.time() - t0
            msg = {"step": step, "loss": float(loss), "ppl": round(float(np.exp(loss)), 3), "lr": lr,
                   "tok_s": int(tok_done / el), "elapsed_min": round(el / 60, 1),
                   "mem_gb": round(mx.metal.get_peak_memory() / 1e9, 2)}
            mx.metal.reset_peak_memory()
            print(json.dumps(msg), flush=True)
            log.append(msg)
            tb.add_scalar("train/loss", float(loss), step)
            tb.add_scalar("train/ppl", float(np.exp(loss)), step)
            tb.add_scalar("train/lr", lr, step)
        if (step + 1) % args.eval_every == 0:
            vl = val_loss(model, val_mm)
            msg = {"step": step, "val_loss": vl, "val_ppl": round(float(np.exp(vl)), 3),
                   "val_tokens": (step + 1) * MICRO_PER_STEP * MICRO_TOKENS}
            print(json.dumps(msg), flush=True)
            log.append(msg)
            tb.add_scalar("val/loss", vl, step)
            tb.add_scalar("val/ppl", float(np.exp(vl)), step)
        if (step + 1) % args.save_every == 0 or step == args.steps - 1:
            from model import flatten_params
            flat = {k: np.array(v) for k, v in flatten_params(model.parameters()).items()}
            np.savez(f"{out_dir}/params.npz", **flat)
            oflat = {k: np.array(v) for k, v in flatten_params(opt.state).items()}
            np.savez(f"{out_dir}/opt.npz", **oflat)
            with open(f"{out_dir}/resume.json", "w") as f:
                json.dump({"step": step}, f)
            with open(f"{out_dir}/log.json", "w") as f:
                json.dump(log, f)

    print(f"[{tag}] 完成，共 {args.steps} 步", flush=True)
    with open(f"{out_dir}/DONE", "w") as f:
        f.write("ok")
    tb.close()


if __name__ == "__main__":
    main()
