# Main experiments (MLX)

This directory holds the implementation that produced the results in
[`docs/technical-report.en.md`](../docs/technical-report.en.md). It is a flat
script layout: run everything from inside `mlx/`, and data/checkpoints resolve
to the repository root.

## Files

| File | Purpose |
|---|---|
| `ring_kernel.py` | block-aligned ring projection (`a_i = S·floor(p_i/S)`), NumPy reference + MLX kernels + self-test |
| `slide_proj.py` | row-wise sliding projection (`a_i = p_i - N/2 + 1`), tiled banded GEMM + self-test |
| `model.py` | `RingLM`: dense A, block-aligned R4/R8/R16, ring attention Q4/R4Q4, self-similar D0/W2/W4 |
| `model_s.py` | `SlideLM` (S4/S16/S4H12) and `R4SLM` (R4S: dense attention + sliding ring FFN) |
| `train.py` | training loop: micro-batch accumulation, AdamW, warmup+cosine, clipping, checkpoint/resume, fixed-slice validation |
| `bench_layer.py` | per-layer forward / forward+backward throughput |
| `audit_scale.py` | per-layer activation RMS, weight/gradient norms |
| `audit_corr.py` | channel correlation vs cyclic ring distance |
| `tokenize_parquet.py` | RefinedWeb parquet shards → uint16 memmap |
| `prepare_data.py` | early streaming pipeline (superseded, kept for provenance) |

`ring_kernel.py` and `slide_proj.py` run their own numerical checks when
executed directly.

## Environment

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r mlx/requirements.txt
```

Reference: MLX 0.32.5 on macOS, Mac Studio M4 Max, 64 GB unified memory.

## Train

```bash
cd mlx
python train.py --kind R4S --seed 0 --steps 954 --tag pilot_R4S_s0 --micro-seqs 32
```

`--kind` accepts `A R4 R8 R16 Q4 R4Q4 D0 W2 W4 S4 S16 S4H12 R4S`.
`--steps 954` is 0.5B tokens at the global batch of 524,288 tokens/step.

Validation is always the first 262,144 tokens of `data/val.bin`, independent of
`--micro-seqs` (this was a bug in early runs; see report §3.4).

## Data

`train.bin` (2.25B tokens) and `val.bin` (50M tokens) are uint16 memmaps under
`data/` at the repository root. They are not distributed. See report §13.3 for
the pipeline and the shard-list caveat.

## Throughput reference

0.5B tokens on an M4 Max: A 8.5 h, R4S 17.7 h, D0 9.5 h, S4 27.2 h,
S4H12 26.7 h. The ring arms are slower because their projections become many
thin GEMMs/bmms; parameters and MACs are equal by construction.
