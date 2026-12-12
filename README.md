# RingFFN

**A negative result on local-connectivity priors for feed-forward networks.**

SilicMind (硅心实验室) · December 2026

[中文技术报告](docs/technical-report.zh.md) · [English report](docs/technical-report.en.md) · [Design note](docs/design-note.zh.md) · [Lab notebook](docs/lab-notebook.zh.md)

---

## What this is

RingFFN asks whether a feed-forward network can spend a fixed weight budget better by using many more intermediate neurons, each reading only a contiguous window of the hidden-channel ring, instead of a narrower fully-connected layer. Parameters and multiply-accumulates stay equal by construction.

We trained five paired arms at 85M–112M parameters, 12 layers, `d=768`, 1024 context, 0.5B tokens each, on identical data and protocol:

| Arm | Structure | Params | Val loss (fixed 262k slice) | 0.5B wall clock |
|---|---|---:|---:|---:|
| **A** | narrow dense `h=1152` | 84.76M | **4.0369** | 8.5 h |
| **R4S** | dense attention + row-wise sliding ring FFN `h=6144` | 84.76M | **4.1709** | 17.7 h |
| **D0** | dense `12d²` control `h=2048` | 109.53M | **3.9507** | 9.5 h |
| **S4** | self-similar `a=1/4`, all projections localized | 111.91M | **4.1008** | 27.2 h |
| **S4H12** | S4 with 12 heads × 128 | 111.91M | **4.0590** | 26.7 h |

**Result: falsified at this scale.**

- **R4S vs A** is the clean isolated comparison: same attention, same FFN parameters and MACs, only the graph differs. The ring is **+0.1340 nats worse (ppl +14.3%)** and **2.1× slower**.
- **S4 vs D0** at equal total budget is **+0.1501 nats worse**; fixing the head partition (S4H12) still leaves **+0.1083 nats**.
- The ring prior **is partially learned** — channel correlation decays with ring distance, while dense stays flat — but the effect is far too weak to pay for the lost receptive field.
- Equal parameters imply equal MACs, so there is no FLOP saving; decode is a tie and training is 2–3× slower. Dense dominates on both quality and cost.

Read the reports for the full setup, audits, failure analysis, limitations, and reproduction steps.

![quality vs cost](docs/figures/fig1_quality_cost.png)

## Repository layout

```
mlx/                  main experiments (MLX): kernels, models, training, audits
src/ringffn/          independent PyTorch/MPS implementation + HF export
tests/                parameter accounting, window, gradient tests
configs/              TinyCorpus smoke-test configs
analysis/             regenerates results/summary.csv and the report figures
results/              summary table, benchmarks, per-step logs
docs/                 bilingual technical reports, design note, lab notebook
```

## Quick start

### MLX (main experiments)

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install "mlx>=0.32" numpy tokenizers pyarrow tensorboardX

cd mlx
python ring_kernel.py        # block-aligned kernel self-test
python slide_proj.py         # sliding-window kernel self-test

python train.py --kind R4S --seed 0 --steps 954 --tag repro_R4S --micro-seqs 32
```

Expected on a Mac Studio M4 Max (64 GB): ~17.7 h, fixed-slice validation loss 4.171 ± 0.01.

### PyTorch/MPS (reference implementation)

```bash
uv sync
python -m unittest discover -s tests -v
python -m src.ringffn.train configs/smoke_tiny_ring_b.yaml
```

## Data

The experiments use `tiiuae/falcon-refinedweb`: 2.25B training tokens and 50M validation tokens, tokenized with the llama 32k tokenizer into uint16 memmaps. The corpus turned out to be **English-only** (0.0149% Han characters), so no Chinese/English claim is made.

Tokenized data and checkpoints are not distributed. The pipeline is in `mlx/tokenize_parquet.py`; see §13 of the report for the reproducibility caveat (the original shard list was not persisted).

## Results and logs

- `results/summary.csv` — the table above, machine-readable.
- `results/logs/<run>/log.json` — per-step loss, validation, throughput, memory.
- `results/benchmarks/` — MPS throughput benchmarks and the lm-eval smoke output.
- `python analysis/build_report_assets.py` — regenerates the summary and figures from the logs.

## Citation

```bibtex
@techreport{silicmind2026ringffn,
  title  = {RingFFN: A Falsified Local-Connectivity Prior for Feed-Forward Networks},
  author = {{SilicMind (硅心实验室)}},
  year   = {2026},
  month  = {12},
  url    = {https://github.com/cpp2016/RingFFN}
}
```

## License

Code: Apache License 2.0 (see `LICENSE` and `NOTICE`).

The two technical reports are released under the same license; reuse with
attribution to SilicMind (硅心实验室) is welcome.
