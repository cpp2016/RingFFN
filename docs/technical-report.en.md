# RingFFN: A Falsified Local-Connectivity Prior for Feed-Forward Networks

**Technical report · 0.5B-token paired experiments (A / R4S / D0 / S4 / S4H12)**

**Authors: SilicMind (硅心实验室)**
**Date: December 2026**
**Version: v1.0 (negative result)**

**Code repository:** https://github.com/SilicMind/RingFFN
<!-- TODO: replace with the final GitHub URL before publication -->

---

## Abstract

RingFFN asks a narrow question: given a **fixed FFN weight budget**, can we get a lower validation loss by using many more intermediate neurons, each reading only a contiguous window of the hidden-channel ring, without increasing parameters or multiply-accumulates and without slowing single-token decoding?

We trained five paired arms on the same 12-layer, `d=768`, 1024-context backbone, with identical data, tokenizer, and training protocol, 0.5B tokens each, at 85M–112M parameters:

| Arm | Structure | FFN params / layer | Validation loss (fixed slice) | Wall clock |
|---|---|---:|---:|---:|
| **A** | narrow dense, `h=1152` | 2,654,208 | **4.0369** | 8.5 h |
| **R4S** | dense attention + **row-wise sliding ring FFN**, `h=6144` | 2,654,208 | **4.1709** | 17.7 h |
| **D0** | dense `12d²` control, `h=2048` | 4,718,592 | **3.9507** | 9.5 h |
| **S4** | self-similar `a=1/4`, attention and FFN both localized | 4,718,592 | **4.1008** | 27.2 h |
| **S4H12** | S4 with equal head count (12 × 128) | 4,718,592 | **4.0590** | 26.7 h |

**Conclusion: at the scale and data covered by this study, the ring-FFN hypothesis is falsified.**

- The cleanest isolated comparison, **R4S vs A**, differs only in the FFN graph by design; parameters, MACs, and attention structure are identical. The ring arm is worse by **+0.1340 nats (ppl +14.3%)** and trains **2.1× slower**.
- The equal-total-budget comparison, **S4 vs D0**, is worse by **+0.1501 nats (ppl +16.2%)** and **3.2× slower**. Fixing the head partition (S4H12) still leaves **+0.1083 nats** and **3.1× slower**.
- A structural audit shows the ring prior **is partially learned** (channel correlation decays with ring distance), but the effect is weak and buys no validation loss. Structure forming is not the same as structure being useful.
- Equal parameters imply equal MACs; the ring is slower to train and only ties dense at decode. Even at equal quality it would have no deployment advantage. On this quality–cost plane, dense arms **dominate every ring arm**.

We publish the negative result, the full code, per-step logs, and the failure analysis so that others can reuse or refute it.

---

## 1. Question and hypothesis

### 1.1 Starting point

Every neuron in a standard SwiGLU FFN can combine all input channels. Given an FFN budget `P = 3dh` (no bias), there are two ways to spend it:

1. shrink the intermediate width `h` and keep dense connectivity (narrow dense, arm A);
2. keep `h` wide but let each output read a contiguous window of the hidden-channel ring (RingFFN).

The parameter accounting for the second option is

```
P_ring = N · (2h + d)
```

where `N` is a fixed window length per projection. Gate and Up share the same window positions but have independent weights; Down takes windows on a second ring formed by the intermediate width. The ring wraps around the **hidden-channel** dimension, independent of sequence length or attention windows, and windows are taken modulo the ring.

If `h ∝ d`, a fixed `N` turns FFN parameters from `O(d²)` into `O(d)`. That is the long-term selling point. This study tests only the first step: **at an equal parameter budget, does the ring graph produce lower validation loss than dense connectivity, without increasing inference latency?**

### 1.2 Falsifiable predictions

Before training, we split the hypothesis into four independently testable predictions:

| ID | Prediction | Test |
|---|---|---|
| **H1** | At equal FFN budget, the ring FFN has lower validation loss than narrow dense | R4S vs A |
| **H2** | At equal total budget (`12d²`/layer), the fully localized self-similar family is no worse than dense | S4 / S4H12 vs D0 |
| **H3** | The ring does not sacrifice single-token decode speed | single-layer T=1 benchmark |
| **H4** | Training organizes representations into ring-local structure | channel correlation vs ring distance |

H1 and H2 are falsified. H3 holds only in the weak sense of "not slower" and shows no speedup. H4 holds partially but does not compensate for the quality gap.

---

## 2. Experimental design

### 2.1 Paired arms

All arms share: 12 layers, `d=768`, 12 heads (24 for S4, 12 for S4H12), head dim 64, context 1024, pre-norm RMSNorm, RoPE, causal SDPA, tied input/output embeddings, no biases, 32k vocabulary.

| Arm | Attention | FFN | FFN params / layer | Total params | Role |
|---|---|---|---:|---:|---|
| **A** | dense `d=768` | dense `h=1152` | 2,654,208 | 84.76M | narrow dense baseline |
| **R4S** | dense `d=768` | **sliding ring** `h=6144, N_up=192, N_dn=384` | 2,654,208 | 84.76M | **clean isolated FFN control** |
| **D0** | dense `d=768` | dense `h=2048` | 4,718,592 | 109.53M | dense control at the `12d²` budget |
| **S4** | ring `d1=1536, N=384` | ring `h1=4096, N1=384, N2=1024` | 4,718,592 | 111.91M | self-similar `a=1/4` |
| **S4H12** | S4 with 12 heads × 128 | same as S4 | 4,718,592 | 111.91M | removes the head-partition confound |

There is also a legacy **R4** arm: dense attention + block-shared ring FFN, validation 4.1724. It is not row-wise sliding, so its quality result is invalidated and kept only as an implementation control (§5.3).

**Why three controls.** A and R4S have exactly the same FFN budget and structurally identical attention (same shapes and initialization scheme, independent random seeds), so R4S−A mainly isolates the effect of the FFN graph. D0 and S4/S4H12 have the same per-layer budget (`12d² = 7,077,888`), so S4−D0 measures the net effect of spending that budget on localization. The old A has only 56% of D0's FFN budget and cannot be compared with S4 directly.

### 2.2 Parameter accounting

Per-layer FFN:

```
A     : 3 · 768 · 1152                         = 2,654,208
R4S   : 2 · 6144 · 192 + 768 · 384             = 2,654,208
D0    : 3 · 768 · 2048                         = 4,718,592
S4    : 2 · 4096 · 384 + 1536 · 1024           = 4,718,592
```

Per-layer total:

```
A / R4S : attention 2,359,296 + FFN 2,654,208  = 5,013,504
D0 / S4 : attention 2,359,296 + FFN 4,718,592  = 7,077,888 = 12d²
```

S4's attention is `4 · 1536 · 384 = 2,359,296`, exactly equal to dense `4 · 768 · 768`; its FFN is `2 · 4096 · 384 + 1536 · 1024 = 4,718,592`. S4 and D0 are therefore exactly budget-matched per layer.

Total parameters (tied head, 24.58M embedding): A/R4S 84,757,248; D0 109.53M; S4/S4H12 111.91M (the extra ~2.36M is two dense boundary projections 768↔1536).

**Equal parameters imply equal MACs.** For a bias-free linear layer, per-token MACs equal parameter count. The ring therefore has no FLOP advantage over dense; it tests a **connectivity prior**, not a compute saving.

### 2.3 Window definition

The final implementation uses centered sliding windows. For output row `i`:

```
p_i = floor(i · d_in / d_out)
a_i = (p_i - (N/2 - 1)) mod d_in
y_i = Σ_{k=0}^{N-1} W[i,k] · x[(a_i + k) mod d_in]
```

For square projections (`d_in = d_out`) every row has a unique anchor. For up/down projections, adjacent rows with the same integer anchor share the window position but **not the weights**. R4S's up-projection has 768 distinct windows over 6144 rows (8 rows per window); the down-projection has 768 independent rows.

The earlier R4 arm used a block-aligned variant, `a_i = S · floor(p_i / S)`, where adjacent rows share the window start exactly. Both give nearly the same result at 0.5B (4.1724 vs 4.1709), so the failure is not an artifact of window granularity.

---

## 3. Data

### 3.1 Corpus

- Source: `tiiuae/falcon-refinedweb` (English-filtered CommonCrawl).
- Size: **2.25B** training tokens, **50M** validation tokens, uint16 little-endian memmap, ~4.6 GB.
- Documents: 3,269,633 training (mean 688 tokens), 64,023 validation (mean 781).
- Split: sequential, no shuffle and no pooling: the first 2.25B tokens are train, the next 50M are validation. The boundary is strictly continuous (a single sentence is cut in half).
- Document boundaries: each document starts with `<s>` (id 1) and is followed by `</s>` (id 2). The 1024-token window does not reset at document boundaries; cross-document targets are about 0.15%.

### 3.2 Tokenizer

`hf-internal-testing/llama-tokenizer`, 32,000 entries (llama syntax), maximum observed token id 31,997.

### 3.3 A deviation that must be stated: the data is English-only

The original plan called for a Chinese–English mix. Measurement refutes that:

| Metric | train.bin | val.bin |
|---|---:|---:|
| non-ASCII characters | 0.345% | 0.296% |
| Han characters | **0.0149%** | 0.0144% |
| documents containing Han (100k sample) | 0.34% | — |
| genuinely Chinese documents (Han >20%) | **0.006%** | — |

RefinedWeb is an English-filtered corpus. Residual Han characters come from navigation and glossary strings on bilingual sites, not from trainable Chinese text. At the vocabulary level, only 700 of 32k tokens contain Han characters (2.19%), and the measured cost is 1.68 tokens per Han character. **Every conclusion here applies to English web text only and does not transfer to Chinese.**

### 3.4 Validation protocol

We always evaluate the first **262,144 tokens** of `val.bin` (`8 × 32 × 1024`), identically for every arm.

Early runs sliced validation by `MICRO_TOKENS`, so micro-batch-16 runs saw 131,072 tokens while micro-batch-32 runs saw 262,144. The second half of the validation stream is systematically about **0.07 nats** lower, making runs with different micro-batches incomparable. The bug was fixed to a micro-batch-independent fixed slice, and final checkpoints of early runs were recomputed on it.

**Contamination.** The fixed slice sits next to the end of training data: 5.03% of its 8-grams also occur in the last 5M training tokens, and 1.56% fall in contiguous repeats of ≥8 grams (≥15 tokens). A clean slice (`val[20M:20M+262k]`) has only 0.15%. Contamination makes absolute loss optimistic by about 0.01–0.02 nats, **equally for all arms**, while between-arm gaps are 0.11–0.15 nats. Relative conclusions are unaffected.

---

## 4. Training protocol

| Item | Value |
|---|---|
| Tokens per arm | 500,170,752 (954 steps × 524,288) |
| Global batch | 512 sequences × 1024 = 524,288 tokens/step |
| Micro-batch | 32 × 1024 = 32,768 tokens, 16 accumulation steps |
| Optimizer | AdamW, β=(0.9, 0.999) |
| Peak learning rate | 6e-4 |
| Schedule | 10% linear warmup (95 steps), cosine decay to 6e-5 |
| Weight decay | 0.1 (applied to all parameters; see limitations) |
| Gradient clipping | global norm 1.0 |
| Precision | fp32 parameters, bf16 at matmul boundaries (`mm16`), fp32 loss |
| Hardware | Mac Studio M4 Max, 16 CPU / 40 GPU / 64 GB unified memory |
| Framework | MLX 0.32.5 + `mx.compile` (partial graphs) |

All arms use the same data order, the same step count, and the same schedule, with seed 0 as the main seed. A was also run with seed 1 to estimate seed noise (0.007 nats at the 131k slice).

---

## 5. Implementation and correctness

### 5.1 Two independent implementations

1. **MLX (main experiments)**, `mlx/`: tiled banded GEMM for sliding windows, with `mx.compile` and gradient checkpointing.
2. **PyTorch/MPS (independent replication)**, `src/ringffn/`: compact weights with COO sparse / grouped bmm, used for TinyCorpus smoke tests and HuggingFace export.

The two use different window conventions (the PyTorch version starts the window at the anchor; the MLX version centers it), so numbers are not comparable across implementations. Each was gradient-checked internally.

### 5.2 Numerical verification

- **Semantic reference**: the per-row gather definition from the design note's NumPy appendix is the only ground truth.
- **Forward**: up-projection `768→6144`, down-projection `6144→768`, square `768→768`, ring wrap-around, and non-divisible shapes; maximum error ≤ 6.5e-5 (bf16 compute checked against fp32).
- **Backward**: input-gradient error ≤ 5.3e-6; weight gradients inside the support match the dense-mask reference; **weight gradients outside the support are exactly zero** — a necessary condition for sparse connectivity that a plain dense comparison cannot catch.
- **Budget**: A/R4/R8/R16 all have exactly 2,654,208 FFN parameters per layer.
- **Black-box probes** (no reading of the implementation; unit vectors recover the actual graph):
  - attention `1536→1536`: 2,359,296 elements, **zero** difference from an independently written mask;
  - Gate/Up `1536→4096`: 6,291,456 elements, **zero** difference;
  - Down `4096→1536`: **zero** difference;
  - weight–position pairing: 15,105,024 elements, **zero** errors;
  - adjacent rows sharing a window with independent weights: pass.
- **Parameters are actually trained**: checkpoint vs same-seed initialization shows relative changes of embed 1.06, attn 0.71, ffn 0.73, boundary 0.28/0.31; no frozen group.

### 5.3 Two reworks

- **Block-aligned → row-wise sliding.** The early R4 used `S=N/2` block-shared semantics (the FFN was effectively block-diagonal). After discovery, R4's quality result was invalidated, the sliding projection was rewritten (`slide_proj.py`), and the clean control was rerun as R4S.
- **Validation-slice bug.** See §3.4. After the fix, all final numbers were recomputed on the 262k slice.

Both reworks are documented in the raw lab notebook (`docs/lab-notebook.zh.md`), including affected runs and corrected values.

---

## 6. Results

### 6.1 Main result

Fixed 262k validation slice, cross-entropy in nats/token, lower is better:

| Arm | Params | Validation loss | ppl | Wall clock | Throughput | vs control |
|---|---:|---:|---:|---:|---:|---|
| **A** (narrow dense) | 84.76M | **4.0369** | 56.6 | 8.5 h | 16.3k tok/s | — |
| **R4S** (ring FFN) | 84.76M | **4.1709** | 64.8 | 17.7 h | 7.8k tok/s | **+0.1340 vs A** |
| **D0** (dense `12d²`) | 109.53M | **3.9507** | 52.0 | 9.5 h | 13.7k tok/s | — |
| **S4** (fully localized) | 111.91M | **4.1008** | 60.4 | 27.2 h | 5.1k tok/s | **+0.1501 vs D0** |
| **S4H12** (equal heads) | 111.91M | **4.0590** | 57.9 | 26.7 h | 5.2k tok/s | **+0.1083 vs D0** |

![quality vs cost](figures/fig1_quality_cost.png)

*Figure 1. Left: final validation loss on the fixed slice. Right: quality–wall-clock plane. Dense arms (blue) dominate ring arms (red) at every comparable point.*

### 6.2 Three readings

1. **R4S is the cleanest falsification.** It has structurally identical attention to A and the same FFN parameters and MACs; the only design variable between the two arms is the FFN graph. The ring is still 0.134 nats worse, with ppl 14.3% higher. Width, attention, or budget cannot explain this.
2. **Equal total budget also loses.** S4 is 0.150 worse than D0. Even with the same 12-head partition as D0 (S4H12), the gap is 0.108. The head partition explains only ~0.042 nats (28%); most of the gap comes from localization itself.
3. **S4H12 approaches A, but A is smaller and faster.** S4H12 (111.9M) is only 0.022 nats worse than A (84.8M), but has 32% more parameters and is 3.1× slower. Sorted by cost at equal quality, A still wins.

### 6.3 Curves

![validation curves](figures/fig2_curves.png)

*Figure 2. The three ring arms on the same 262k slice; dotted lines are the final fixed-slice values of the dense arms. Every ring arm stays above the dense references for the whole run; there is no crossover.*

At very early steps (<0.15B tokens) the arms are close; the ring arms then fall behind and plateau. Note that A/D0 curves were logged on the 131k slice (systematically ~0.07 nats higher), so their curves cannot be compared point-by-point with the ring arms. The only reliable comparison is the final fixed-slice value. This also means the early "close/leading" shape is largely an evaluation artifact: **the ring never actually led during training.**

### 6.4 Seed noise

A's two seeds differ by **0.007 nats** on the same 131k basis (4.0978 / 4.1048). The ring arms were run with one seed each, but assuming comparable seed variance, the 0.134 gap is about **19×** the seed noise. This is not a substitute for multiple seeds, but it rules out random fluctuation.

---

## 7. Structural audit: the ring organized, but it did not help

This is the most informative part of the study.

### 7.1 Activations and gradients

- Per-layer activation RMS: A and R4 are in the same range (0.3–1.4), with no explosion or collapse.
- Late-layer FFN residual contribution in R4 is about 0.7× that of A.
- R4's relative Gate/Up gradient (`‖g‖/‖w‖`) is about 1/4 of A's. This is the mathematical consequence of fan-in-calibrated initialization (∝ `N/d`); Adam's per-parameter normalization largely cancels it, so it is not a training bug.

### 7.2 Channel correlation decays with ring distance

On layer-6 FFN inputs, mean `|corr|` binned by cyclic ring distance. The bins span the whole 768-channel ring (maximum distance 384), not just the nearest channels:

| Arm | 1–4 | 5–16 | 17–64 | 65–192 | 193–384 | Shape |
|---|---:|---:|---:|---:|---:|---|
| A (dense) | 0.070 | 0.070 | 0.070 | 0.070 | 0.070 | **flat** |
| R4 (block-aligned ring) | 0.087 | 0.084 | 0.081 | 0.079 | 0.075 | monotone decline |
| R4S (row-wise sliding, clean control) | 0.086 | 0.086 | 0.085 | 0.079 | 0.075 | monotone decline |

(The early log only used exact buckets at distances 1–6, which are very noisy and were once read as a "strong decay". The table above re-bins at the scale of the window; re-check script: `analysis/ring_distance_audit.py`.)

**Interpretation.**

1. The control works: dense channel correlation is completely independent of ring distance, so the metric is not an artifact.
2. The ring prior **is partially used by the optimizer**: both ring arms decline monotonically from about 0.086 at near distance to 0.075 at far distance, while the dense arm stays flat. Block-aligned and row-wise sliding show the same shape, so it is not an implementation artifact.
3. But the effect is small: about **0.011** absolute (~15% relative), while the quality gap is 0.13–0.15 nats. **Structure forming did not turn into structure being useful.** This directly contradicts the core assumption that learning local representations would compensate for the reduced receptive field.

A plausible explanation: the model does learn to exploit local structure, but the local structure simply does not carry enough information to make up for the 75% (Gate/Up) and 93.75% (Down) of input channels each neuron loses. The preceding layers are shared and cannot tailor an input subspace to each of the 6144 neurons.

---

## 8. Cost: equal parameters is not equal time

### 8.1 Training throughput

| Arm | tok/s | 0.5B wall clock | Extrapolated 2.2B | Relative |
|---|---:|---:|---:|---:|
| A | 16,307 | 8.5 h | 37.5 h | 1.0× |
| R4S | 7,833 | 17.7 h | 78.0 h | **2.1×** |
| D0 | 13,700 | 9.5 h | 44.6 h | 1.0× |
| S4 | 5,120 | 27.2 h | 119.4 h | **3.2×** |
| S4H12 | 5,196 | 26.7 h | 117.6 h | **3.1×** |

The cause is not FLOPs but GEMM shapes:

- a dense layer is one large GEMM that saturates Metal;
- a ring layer is split into many thin GEMMs/bmms: `M=12–48` for Down, `K=192` for Gate/Up, plus index reshuffling;
- effective throughput drops from ~2.0–2.3 TFLOPS (dense) to 0.55–1.5 TFLOPS.

### 8.2 Decoding

Single-layer T=1 forward is 0.21–0.35 ms across arms, a tie within noise. This is expected: decoding is weight-bandwidth-bound, and equal parameters means the same bytes must be read per token. The ring does not reduce total weights; it changes the access pattern. **H3 holds (not slower), but there is no speedup.**

### 8.3 What this means

Even at equal quality, the ring would be a "slower to train, same to decode" proposition. To be worth deploying, at least one of these would have to hold:

- a measurable quality advantage;
- compact weights producing real bandwidth/cache savings (needs a custom kernel to demonstrate);
- the linear-in-width parameter scaling paying off at much larger `d`.

This study found none of them.

---

## 9. Failure analysis

Ordered by strength of evidence.

### 9.1 Direct cause: the local receptive field shrinks each neuron's input set (established)

R4S's Gate/Up neurons read only 192/768 = **25%** of input channels; Down reads 384/6144 = **6.25%**. An FFN mixes channels; restricting the input set is a fixed sparse mask per gate that does not depend on the token. The model can only route useful information into that 25% window through earlier layers, but earlier representations are shared by all neurons and cannot be customized per neuron.

### 9.2 "More neurons" did not compensate for "fewer connections" (established)

With a fixed budget, larger `h` means smaller `N`. A dense `h=1152` neuron has a 768-dimensional learnable selector; a ring `h=6144` neuron has only 192. There are 5.3× more neurons, but each is 4× less expressive. At 0.5B tokens (~5.9 tokens/parameter), each ring neuron receives limited gradient signal and cannot learn a sufficiently useful local combination.

### 9.3 Structure forming ≠ quality gain (established)

See §7. This is the most counter-intuitive and most important finding: the ring prior is not "unlearned"; it is "only slightly learned, and not worth enough". Correlation falls by only about 0.011 from near to far distance, far too small to offset a 0.13-nat gap.

### 9.4 Channel order has no intrinsic semantics (strong suspicion, not directly tested)

The ring assumes adjacent channels are easier to combine. But Transformer channel order is symmetric at initialization, with no spatial prior as in image pixels; the model must learn that nearby channels are related, and this competes with the benefit of local connectivity. Random sparsity (D) or low rank (F) do not depend on channel ordering and may be the more sensible structural direction.

### 9.5 Scale and training volume are insufficient (partially true, but not the whole story)

0.5B tokens at 85–112M parameters is undertrained (4.5–5.9 tokens/parameter). Structured methods often only pay off at larger scale. But the curves show no narrowing on the fixed slice: after 0.2B tokens the gap is stable at 0.11–0.15 nats. "Four more epochs and it would flip" is therefore unsupported; testing it needs an independent 1B+ parameter, 20B+ token run.

### 9.6 Semantics are not the cause (ruled out)

Block-shared R4 (4.1724) and row-wise sliding R4S (4.1709) are nearly identical; window granularity, anchors, and tiling parameters do not change the conclusion. Black-box probes also confirm the graph matches the definition element by element.

---

## 10. Conclusion

### 10.1 Falsified

| Prediction | Result | Evidence |
|---|---|---|
| H1: ring wins at equal FFN budget | **falsified** | R4S +0.134 nats vs A, 2.1× slower |
| H2: full localization is no worse at equal total budget | **falsified** | S4 +0.150, S4H12 +0.108 vs D0 |
| Ring does not increase training cost | **falsified** | 2.1–3.2× slower |
| Ring brings a deployment benefit | **not observed** | decode ties, prefill slower |

### 10.2 Partially true but insufficient

| Prediction | Result |
|---|---|
| H3: no single-token decode penalty | holds (0.21–0.35 ms tie), no speedup |
| H4: training forms ring-local structure | weakly holds (0.086 → 0.075, dense flat), but weak and no quality return |

### 10.3 One sentence

> **At 85–112M parameters and 0.5B tokens of English web text, a ring FFN buys a worse validation loss at 2–3× the training cost; local structure does form, but nowhere near enough to compensate for the input receptive field each neuron gives up.**

This is not explained away by "the implementation was wrong" or "it was not trained long enough"; it is better read as a falsification of the channel-adjacency prior itself.

---

## 11. Limitations

Read these with the conclusion:

1. **One scale only.** 12 layers, `d=768`, 85–112M parameters; no 1B+ parameter or 20B+ token data point.
2. **Only 0.5B tokens.** The planned 2.2B formal budget was not run; five arms × three seeds would take about 50 days on this machine. Stopping was a **decision** based on a stable negative result and no narrowing trend, not a **proof**.
3. **One seed per ring arm.** A's seed noise is 0.007 nats; ring-arm seed variance was not measured.
4. **English-only corpus.** The planned Chinese–English mix was not realized; there are no Chinese conclusions.
5. **Validation has boundary near-duplicate contamination** (8-gram 5.03%, long spans 1.56%). Absolute loss is optimistic by 0.01–0.02 nats, equally for all arms.
6. **The hardware is MPS, not NVIDIA.** Throughput conclusions hold for this machine and MLX; CUDA kernel efficiency may differ, though the thin-GEMM shape problem remains.
7. **No custom kernels.** The 2–3× training slowdown is a measured property of the current MLX implementation, not a theoretical lower bound; a dedicated kernel might reduce it to ~1.5×, but would not change the quality conclusion.
8. **S4/S4H12 are not single-variable experiments** (width, attention, and FFN all change); R4S is. R4S's negative result is sufficient to reject the FFN hypothesis, but S4's number cannot be attributed to the FFN alone.
9. **Weight decay is applied to all parameters** (including norms/embedding), a deviation from common practice; it is consistent across arms.
10. **No standard benchmarks.** At 85–112M parameters and 0.5B tokens, models are near chance on HellaSwag and similar tasks; benchmark numbers would have no explanatory power. The dependent variable here is validation loss.

---

## 12. If we continue: next experiments by priority

Ordered by information per unit cost:

| Priority | Experiment | Purpose | Estimate |
|---|---|---|---|
| P0 | **Uniform-sparsity point**: `N_up=144, N_dn=1152` (18.75% locality instead of R4S's 25%/6.25%) | rule out over-sparse Down as the confound | 0.5B, ~18 h |
| P1 | **Random graph D** (degree-preserving) | separate "locality" from "sparsity" | 0.5B, ~18 h |
| P1 | **Low-rank F** (rank 232) | non-local structural control at the same parameter cut | 0.5B, ~10 h |
| P2 | **LR / init sweep** for ring arms | rule out optimization shortfall | 3 × 0.5B, ~2 days |
| P2 | **Partial-layer ring** (replace 1/4/8 layers) | test whether it is all-or-nothing | 3 × 0.5B, ~2 days |
| P3 | **1B params / 20B tokens** | test the scaling hypothesis | multi-GPU NVIDIA |
| P3 | **Custom Metal/CUDA kernel** | measure the true cost lower bound | 2–4 days of engineering |

Until these are done, we do not recommend using a ring FFN as an "equal-parameter but better" architecture.

---

## 13. Reproduction

### 13.1 Environment

```bash
# main experiments (MLX)
uv venv --python 3.12
source .venv/bin/activate
uv pip install "mlx>=0.32" numpy tokenizers pyarrow tensorboardX

# independent PyTorch/MPS implementation
uv sync
```

Reference hardware: Mac Studio M4 Max, 64 GB unified memory, macOS 15+.

### 13.2 Verify the kernels first

```bash
cd mlx
python ring_kernel.py      # block-aligned kernel: forward/gradient/budget self-test
python slide_proj.py       # sliding window: check against the per-row reference
```

Expected: all PASS, forward error ≤ 1e-4 (bf16), gradient error ≤ 1e-5.

### 13.3 Data

RefinedWeb shards must be re-downloaded from HuggingFace (`HF_ENDPOINT=https://hf-mirror.com`). Pipeline:

```bash
# ~300 MB / 125M tokens per shard; list the shard paths in order
SHARDS=shards.txt bash mlx/run_data.sh
# or process shards manually:
python mlx/tokenize_parquet.py data/raw/shard1.parquet data/raw/shard2.parquet ...
```

This produces `data/train.bin` (2.25B tokens) and `data/val.bin` (50M tokens) as uint16.

**Reproducibility hazard, stated plainly:** the list of the original 19.06 shards was never written to disk and only shard1–3 remain in the project; `train.bin` cannot be rebuilt byte-for-byte from the surviving files. Strict reproduction requires re-downloading the shards in the same order and accepting small content differences. This is an engineering defect of the study.

### 13.4 Train one arm

```bash
cd mlx
python train.py --kind R4S   --seed 0 --steps 954 --tag repro_R4S   --micro-seqs 32
python train.py --kind A     --seed 0 --steps 954 --tag repro_A     --micro-seqs 32
python train.py --kind D0    --seed 0 --steps 954 --tag repro_D0    --micro-seqs 32
python train.py --kind S4    --seed 0 --steps 954 --tag repro_S4    --micro-seqs 32
python train.py --kind S4H12 --seed 0 --steps 954 --tag repro_S4H12 --micro-seqs 32
```

Expected results (fixed slice):

| Arm | val loss | Wall clock (M4 Max) |
|---|---:|---:|
| A | 4.037 ± 0.01 | 8.5 h |
| R4S | 4.171 ± 0.01 | 17.7 h |
| D0 | 3.951 ± 0.01 | 9.5 h |
| S4 | 4.101 ± 0.01 | 27.2 h |
| S4H12 | 4.059 ± 0.01 | 26.7 h |

### 13.5 Audits

```bash
python mlx/audit_scale.py --kind R4 --tag pilot_R4S_s0   # activations / gradients
python mlx/audit_corr.py  --kind R4 --tag pilot_R4S_s0   # ring-distance correlation
```

### 13.6 Independent PyTorch implementation (smoke test and HF export)

```bash
python -m unittest discover -s tests -v
python -m src.ringffn.train configs/smoke_tiny_ring_b.yaml
```

That implementation uses a 20M-token TinyCorpus subset and a 4-layer `d=256` model; it validates the pipeline and export only, not the scientific claim.

---

## 14. Engineering lessons

For those who follow, ordered by cost of learning the hard way:

| # | Lesson | Consequence |
|---|---|---|
| 1 | **Decouple the validation slice from micro-batch size** | Different micro-batches differed by 0.07 nats, biased toward sparse arms |
| 2 | **"Block-shared" and "row-wise sliding" are different semantics** | An entire R4 conclusion batch was invalidated; ~10 GPU-hours lost |
| 3 | **A dense mask validates numerics, not speed** | Benchmark with compact weights and real sparse/grouped kernels |
| 4 | **Equal parameters ≠ equal time** | Thin GEMMs reach only 1/3–1/2 of dense effective throughput |
| 5 | **Never run training jobs concurrently** | R8 was killed by macOS jetsam; ~10 hours lost |
| 6 | **Background jobs must survive server restarts** | `nohup` does not protect against process-group cleanup |
| 7 | **Checkpoints need data position and optimizer state** | Otherwise resume repeats or skips samples |
| 8 | **Run bf16 checks separately in fp32** | 1e-2 bf16 noise hides real bugs |
| 9 | **Audit the parameter accounting projection by projection** | `P=N(2h+d)` and `3mN` are different graphs |
| 10 | **Do not substitute public-model numbers for a retrained baseline** | Tokenizer, data, and protocol all differ |
| 11 | **Benchmarks are uninformative at small scale** | 85M/0.5B is near chance on HellaSwag |
| 12 | **Write negative results down early** | Otherwise "one more tuning run" burns weeks |

---

## 15. Repository and artifacts

```
RingFFN/
├── mlx/                     # main experiments (MLX)
│   ├── ring_kernel.py       # block-aligned ring projection + self-test
│   ├── slide_proj.py        # sliding-window tiled projection + self-test
│   ├── model.py             # RingLM: A/R4/R8/R16/Q4/D0/W2/W4
│   ├── model_s.py           # SlideLM: S4/S16/S4H12 + R4S
│   ├── train.py             # training / resume / fixed-slice validation
│   ├── bench_layer.py       # per-layer throughput
│   ├── audit_scale.py       # activation and gradient audit
│   ├── audit_corr.py        # ring-distance correlation audit
│   ├── tokenize_parquet.py  # data pipeline
│   └── queues/              # launchd queue scripts
├── src/ringffn/             # independent PyTorch/MPS implementation + HF export
├── tests/                   # parameter accounting, windows, gradients
├── configs/                 # smoke-test configs
├── analysis/                # report tables and figures
├── results/
│   ├── summary.csv          # main result table
│   ├── benchmarks/          # MPS benchmarks and lm-eval smoke output
│   └── logs/                # per-step logs (D0 left TensorBoard only; see Appendix B)
├── docs/
│   ├── technical-report.zh.md
│   ├── technical-report.en.md
│   ├── design-note.zh.md    # original design document
│   ├── lab-notebook.zh.md   # raw lab notebook (including reworks)
│   └── figures/
└── README.md
```

**Data and checkpoints are not distributed** (4.6 GB token stream plus hundreds of MB of checkpoints). Per-step logs, summary tables, and benchmark JSON are included, which is enough to check the numbers in this report. The one exception is D0, which left only TensorBoard event files; its fixed-slice value is recorded in Appendix B and `results/summary.csv`.

Code repository: https://github.com/SilicMind/RingFFN
<!-- TODO: replace with the final URL before publication; add LICENSE and contact -->

---

## 16. Citation

```bibtex
@techreport{silicmind2026ringffn,
  title  = {RingFFN: A Falsified Local-Connectivity Prior for Feed-Forward Networks},
  author = {{SilicMind (硅心实验室)}},
  year   = {2026},
  month  = {12},
  note   = {Negative result report; 0.5B-token paired experiments at 85--112M parameters},
  url    = {https://github.com/SilicMind/RingFFN}
}
```

---

## Appendix A: Full parameter accounting

| Component | A / R4S | D0 | S4 / S4H12 |
|---|---:|---:|---:|
| Embedding (32k × 768, tied) | 24,576,000 | 24,576,000 | 24,576,000 |
| 12 attention layers | 28,311,552 | 28,311,552 | 28,311,552 |
| 12 FFN layers | 31,850,496 | 56,623,104 | 56,623,104 |
| Norms | 19,200 | 19,200 | 19,200 |
| Boundary 768↔1536 | — | — | 2,359,296 |
| **Total** | **84,757,248** | **109,529,856** | **111,889,152** |

(S4 includes additional norms such as `lnf`; measured total is ~111.91M.)

The three projections per FFN layer:

| Arm | Gate | Up | Down | Total |
|---|---:|---:|---:|---:|
| A | 884,736 | 884,736 | 884,736 | 2,654,208 |
| R4S | 1,179,648 | 1,179,648 | 294,912 | 2,654,208 |
| D0 | 1,572,864 | 1,572,864 | 1,572,864 | 4,718,592 |
| S4 | 1,572,864 | 1,572,864 | 1,572,864 | 4,718,592 |

## Appendix B: Run manifest

| run | arm | seed | steps | tokens | val (logged basis) | fixed slice | wall clock | note |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `pilot_A_s0` | A | 0 | 954 | 500M | 4.0978 (131k) | — | 8.5 h | |
| `02_pilot_A_s1` | A | 1 | 954 | 500M | 4.1048 (131k) | **4.0369** | 8.5 h | primary baseline |
| `01_pilot_R4_s0` | R4 | 0 | 954 | 500M | 4.2479 (131k) | 4.1724 | 11.6 h | block-shared, invalid semantics |
| `pilot_D0_s0` | D0 | 0 | 954 | 500M | 4.0173 (131k) | **3.9507** | 9.5 h | TensorBoard log only |
| `pilot_S4_s0` | S4 | 0 | 954 | 500M | **4.1008** (262k) | 4.1008 | 27.2 h | |
| `pilot_S4H12_s0` | S4H12 | 0 | 954 | 500M | **4.0590** (262k) | 4.0590 | 26.7 h | |
| `pilot_R4S_s0` | R4S | 0 | 954 | 500M | **4.1709** (262k) | 4.1709 | 17.7 h | clean control |

## Appendix C: Independent PyTorch/MPS replication

A second implementation (compact weights + COO sparse) on TinyCorpus, 4 layers, `d=256`, `m=1024`, `N=128`, `S=64`, seq 256, 20M tokens:

| Arm | Best val | Throughput |
|---|---:|---:|
| dense | 7.7117 | 64.0k tok/s |
| block ring (C) | 7.8066 | 39.0k tok/s |
| row ring (B) | 7.8245 | 12.9k tok/s |

Target configuration (12 layers, 84.76M, batch 1, seq 1024, MPS BF16), per-step throughput:

| Arm | tok/s | per step | memory |
|---|---:|---:|---:|
| dense | 9,385.7 | 0.109 s | 1.44 GB |
| block ring | 5,884.1 | 0.174 s | 1.59 GB |
| row ring (COO sparse) | 2,323.3 | 0.441 s | 1.59 GB |

Both implementations give the same ordering: the ring is slower, and row sparsity is especially bad on MPS. The same implementation exports a HuggingFace model and runs lm-eval (HellaSwag `limit=5`, 4-layer model, acc 0.4; pipeline validation only).

## Appendix D: Timeline and incidents

| Date | Event |
|---|---|
| 2026-11-27 | environment, kernel checks, per-layer benchmark |
| 2026-11-28 | 2.25B + 50M token data ready; training scaffold smoke test |
| 2026-11-29 | A s0/s1 complete (4.098 / 4.105) |
| 2026-11-30 | R4 complete (block-shared, +0.15); semantics problem found |
| 2026-12-01 | D0 complete (4.017); W2 complete but invalidated |
| 2026-12-02 | switch to row-wise sliding semantics (S4/S16) |
| 2026-12-03 | validation-slice bug found; S4 mid-run reassessment |
| 2026-12-04 | S4 complete (4.1008); R4S and S4H12 launched |
| 2026-12-05 | R4S complete (4.1709, negative result) |
| 2026-12-06 | S4H12 complete (4.0590) |
| 2026-12-12 | consolidation, reproduction checks, this report |

---

*Every number in this report can be checked against the per-step logs in `results/logs/` and `results/summary.csv`.*
