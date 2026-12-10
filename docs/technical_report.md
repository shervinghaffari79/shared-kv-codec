# One compressed prefix cache for several models: a closed-form study

*Technical report, December 2026. Code, raw results and tables: this repository.*

## Abstract

When several models of one family serve the same long prompt (model switching, cascades, multi-model
agents), each normally prefills it from scratch. We study a training-free alternative: one model
prefills the prompt once, its keys and values are compressed into one stored cache, and every model of
the family reads that cache through its own closed-form linear decoder, optionally recomputing a
fraction of the positions itself. On Qwen3 (0.6B, 1.7B) and Llama-3.2 (1B, 3B), WikiText-2 continuation
perplexity and CNN/DailyMail summary likelihood, we find:

1. The source model reads its own 16× cache at a modest cost: +0.4 perplexity (2–3%) in Qwen and
   +0.45 to +1.1 in Llama; +0.00 to +0.04 summary NLL in Qwen and +0.13 to +0.22 in Llama. Sharing
   the basis with receivers adds little to that cost (at most +0.06 ppl / +0.09 NLL at 16×).
2. A basis fitted jointly for all readers (reduced-rank regression) looks much better for the receiving
   models than the reader's own PCA basis when the receiver uses a simple decoder, but **most of that
   advantage disappears with a strong decoder** (ridge from the top-8 source layers).
3. **The strongest uncompressed map (full-width ridge from the top-8 source layers) beats every
   compressed cache** in all four directions, by 0.4–0.7 perplexity and 0.05–0.5 summary NLL at 16×.
4. With **selective recompute**, the gap to the uncompressed map shrinks: it closes by ρ ≈ 0.3–0.5 in
   Qwen and narrows in Llama. Because the compressed cache's decoder is 4–8× cheaper than the
   full-width map, **the 16× cache gives better quality per unit of receiver latency than the best
   uncompressed transfer when the full-width map is costly relative to the receiver** (both Qwen
   directions, measured on a T4 at batch sizes 1–8), and not when it is cheap (both Llama directions).
5. RaReCache's rank-disagreement selection does not reliably beat random selection on these tasks.

The setup (one stored compressed cache decoded training-free by different models) was not found in the
literature we checked; the components are standard. Several of our own early conclusions were overturned
by stronger baselines, and we report them as such.

## 1. Question

A source model A prefills a prefix of T tokens. Other models B₁, …, Bₙ of the same family (same
tokenizer, different sizes) later need the same prefix. Can one compressed copy of A's cache serve all
of them, without training, at useful quality and lower cost than each model prefilling itself?

Three things must hold for this to be worthwhile: A must read its own compressed cache well (it is
also a compressed prefix cache for A); each B must read it nearly as well as an uncompressed transfer
would allow; and the receiver's cost (decoding plus any recompute) must be below its own prefill.

## 2. Setup

- **Models:** Qwen3-0.6B ↔ Qwen3-1.7B (28 layers each, 8 KV heads × 128) and Llama-3.2-1B ↔ 3B
  (16 vs 28 layers; KV width 512 vs 1024), all four directions. Qwen in fp32 and Llama in fp16 on a
  T4 for quality; timing in fp16. A three-model run adds Qwen3-4B (bf16, L4).
- **Data:** calibration on 48 × 1024 tokens of WikiText-2 train. Evaluation: WikiText-2 test
  continuation perplexity (24 sequences, 1024-token prefix, 256 scored tokens) and CNN/DailyMail 3.0.0
  test summary NLL per token (100 articles truncated to 1000 tokens, gold highlights scored after a
  fixed prompt). HotpotQA was tried and found too noisy at this scale.
- **Compression ratio** is relative to the source model's fp16 cache. The first 4 (sink) tokens are
  computed exactly by each model.
- **Compute:** Google Colab T4 (L4 for bf16 runs), driven by the Colab CLI.

## 3. Method

**Codec (per source layer s, separately for K before RoPE and for V).** The input X_s concatenates
A's layers s−1, s, s+1. The encoder is Z_s = (X_s − μ) E_s with 256 columns. E_s is the closed-form
reduced-rank regression of the weighted target [A_s/σ_A, √w · B_l/σ_B, …] on X_s:
w = 0 gives the reader's own PCA basis (per-layer transform coding, as in KVTC); w > 0 gives a basis
shared between reader and receivers. Coefficients are quantized with fixed Gaussian-optimal uniform
steps from calibration statistics (no per-token metadata), with bits allocated by reverse
water-filling under the same weighted objective. Every model decodes with its own least-squares map
and reapplies its own RoPE.

**Receiver decoders and maps.**
- *3-neighbour:* target layer l is decoded from the codes of source layer m(l) = round(l(L_A−1)/(L_B−1)).
- *Top-8 code decoder:* ridge from the codes of the 8 source layers with the best single-layer fit
  to target layer l (selection as in Heo et al.).
- *Uncompressed baselines:* the 3-neighbour ridge map, a CacheBridge-style per-head map (target head
  h reads source head h of the top-8 layers), and the **full-width top-8 ridge map** (every target
  head reads every source head of the top-8 layers; the Heo et al. / RaReCache map).

**Selective recompute.** The receiver recomputes a fraction ρ of the prefix positions through all its
layers, attending to the transferred cache at the other positions (CacheBlend-style); positions are
chosen by RaReCache's rank disagreement (r = 128), at random, or as the suffix. Alternatives: the
receiver computes its first ρL layers exactly (DroidSpeak adapted, as in RaReCache), or prefills only
the first 4 and the last ρ of the positions with no transfer. Checks: recomputing every position from a
transferred cache reproduces the receiver's exact cache (relative error 1e-5 in fp32), and masked
suffix recompute equals a plain forward pass.

## 4. Results

### 4.1 Background: low-rank alone loses to quantization

On Qwen2.5-0.5B and 1.5B, per-group quantization beats per-page SVD, shared-basis SVD and low-rank +
2-bit hybrids at equal bytes. This motivated transform coding with bit allocation.

### 4.2 Shared basis with a simple decoder

With the 3-neighbour decoder, the shared basis is much better for the receiver than the reader's own
basis, at little cost to the reader. CNN/DailyMail summary NLL at 16× (receiver; lower is better):

| Direction | Own basis (w=0) | Shared (w=1) | Reader cost of sharing |
|---|---|---|---|
| Qwen 0.6B → 1.7B | 3.530 | 3.143 | +0.001 |
| Qwen 1.7B → 0.6B | 3.278 | 2.789 | −0.009 |
| Llama 1B → 3B | 3.097 | 3.009 | +0.090 |
| Llama 3B → 1B | 3.170 | 2.679 | +0.026 |

The reader's own cost at 16× (against its exact cache) is +0.4 ppl in Qwen and +0.45–1.1 in Llama,
almost the same with either basis. One stored cache also served three models at once (Qwen3-0.6B reads; 1.7B and 4B receive) with the
same pattern. These were the results that motivated the project; the next two sections qualify them.

### 4.3 A strong decoder erases most of the shared-basis gain

Giving the receiver the top-8 code decoder (same stored codes) shrinks the shared-basis gain at 16×:

| Direction | Gain of w=1 over w=0, 3-neighbour decoder | Gain with top-8 decoder |
|---|---|---|
| Qwen 0.6B → 1.7B | −1.71 ppl / −0.39 NLL | −0.44 / −0.10 |
| Qwen 1.7B → 0.6B | −2.56 / −0.49 | −0.62 / −0.03 |
| Llama 1B → 3B | −1.04 / −0.09 | −0.10 / **+0.015** |
| Llama 3B → 1B | −2.03 / −0.49 | −0.15 / −0.02 |

Most of the earlier advantage came from compensating for a weak decoder.

### 4.4 The strongest uncompressed map beats every compressed cache

| Receiver | 3-nbr | Per-head top-8 | **Full-width top-8** | Best 16× (top-8 decoder) |
|---|---|---|---|---|
| Qwen 0.6B → 1.7B, ppl / NLL | 18.27 / 2.874 | 19.13 / 3.161 | **17.56 / 2.712** | 18.11 / 2.853 |
| Qwen 1.7B → 0.6B | 22.16 / 2.631 | 23.58 / 2.797 | **21.44 / 2.567** | 21.99 / 2.622 |
| Llama 1B → 3B | 9.06 / 2.638 | 10.00 / 2.984 | **8.58 / 2.224** | 9.31 / 2.716 |
| Llama 3B → 1B | 11.45 / 2.450 | 11.48 / 2.265 | **10.59 / 2.031** | 11.00 / 2.153 |

- The full-width map is the best receiver-side transfer everywhere; the gap to the 16× cache is
  largest when the receiver is much larger (Llama 1B → 3B: +0.49 NLL).
- The head-aligned (CacheBridge-style) map is worse than full-width maps on perplexity in all four
  directions: heads do not line up across model sizes.
- Choosing the ridge per layer on held-out reconstruction error picked stronger regularization and
  was never better downstream than a fixed small ridge: reconstruction error is the wrong criterion.
- The full-width map also shows how much the 3-neighbour map understated transfer: for Llama 1B → 3B
  it recovers 65% of the prefix's value on CNN/DailyMail, against 38%.

### 4.5 Selective recompute: quality against the receiver's budget

Best of rank disagreement / random for each row (for 16× caches, rank disagreement; full tables in
`results/tables/08_selective_recompute.txt`):

| Direction | Base | ρ=0 | 0.1 | 0.2 | 0.3 | 0.5 | exact |
|---|---|---|---|---|---|---|---|
| Qwen 0.6B → 1.7B, ppl | no transfer | 29.84 | 21.03 | 19.46 | 19.08 | 17.49 | 15.45 |
| | full-width | 17.56 | 16.73 | 16.30 | 15.95 | 15.45 | |
| | 16× shared | 18.11 | 17.03 | 16.47 | 16.07 | 15.44 | |
| Qwen 1.7B → 0.6B, ppl | full-width | 21.44 | 20.76 | 20.39 | 20.12 | 19.54 | 19.22 |
| | 16× shared | 21.99 | 21.17 | 20.61 | 20.19 | 19.80 | |
| Llama 1B → 3B, CNN NLL | full-width | 2.224 | 2.075 | 1.989 | 1.913 | 1.818 | 1.680 |
| | 16× shared | 2.731 | 2.435 | 2.224 | 2.086 | 1.884 | |
| Llama 3B → 1B, CNN NLL | full-width | 2.032 | 1.978 | 1.937 | 1.892 | 1.841 | 1.772 |
| | 16× shared | 2.153 | 2.100 | 2.041 | 1.985 | 1.880 | |

- Transfer plus recompute beats prefilling only the end of the prompt at every budget, by a wide margin.
- Recompute closes the compressed cache's gap in Qwen (none left at ρ = 0.5) and narrows it in Llama.
- Rank disagreement was consistently better than random only on Qwen 1.7B → 0.6B CNN/DailyMail; in
  the other seven direction–task pairs random was equal or better at most budgets. RaReCache's reported advantage comes from skipping shared prompt templates, which these
  tasks lack.
- In Llama 3B → 1B, computing the receiver's first 2 of 16 layers exactly recovers most of the
  perplexity gap: early layers carry most of that direction's transfer error.

### 4.6 Measured receiver latency

Wall-clock time on a T4 (fp16, CUDA events, eager PyTorch), as shares of the receiver's own prefill at
T = 1024. Paths at ρ = 0.3: full-width = map + RoPE/cache + recompute; 16× = decoder + RoPE/cache +
selection + recompute.

| Direction | Full-width map | 16× decoder | Full-width + 0.3 (B=1 / B=8) | 16× + 0.3 (B=1 / B=8) |
|---|---|---|---|---|
| Qwen 0.6B → 1.7B | 26–28% | 7–8% | 79% / 70% | 64% / 55% |
| Qwen 1.7B → 0.6B | 54–59% | 14–16% | 129% / 110% | 93% / 78% |
| Llama 1B → 3B | 7–8% | 3–4% | 55% / 46% | 53% / 44% |
| Llama 3B → 1B | 14–15% | 4–6% | 62% / 52% | 60% / 43% |

Combined with 4.5 (batch 1, Qwen 0.6B → 1.7B): 62% of a prefill gives 16.07 ppl / 2.535 NLL with the
16× cache (ρ = 0.3), against 69% for 16.30 / 2.561 with the full-width map (ρ = 0.2); 84% gives
15.44 / 2.458 (16×, ρ = 0.5), close to exact (15.45 / 2.401). For the 0.6B receiver, the full-width map
is slower than its own prefill at every batch size; batching removes the per-layer overhead that made
small-model recompute expensive at batch 1, but the 16× path still pays a fixed ~30% before recompute.
In Llama the two paths take similar time and the full-width map gives better quality.

### 4.7 Larger models

The larger-model runs use bf16 on an NVIDIA L4. [Table 11](../results/tables/11_larger_models_recompute.txt)
reports WikiText-2 perplexity and CNN/DailyMail summary NLL for both directions.
[Table 12](../results/tables/12_larger_models_timing.txt) reports receiver-side timing for both
directions at batch sizes 1, 2, 4, and 8. It uses synthetic caches with the models' actual shapes
and the same timing protocol as the batched T4 evaluation.

## 5. What holds and what does not

| Claim | Status |
|---|---|
| The source reads its own 16× cache well | Modest cost: +0.4 ppl in Qwen, +0.45–1.1 in Llama; sharing adds ≤ +0.06 ppl / +0.09 NLL |
| A shared basis is much better for receivers than the reader's own basis | Only with a weak decoder; small or no gain with a strong one |
| Compressed codes beat uncompressed transfer | No: the full-width map beats every compressed cache |
| Transfer + recompute beats partial own prefill | Holds, by a wide margin, in all directions |
| 16× cache + recompute gives better quality per unit of receiver latency than the best uncompressed transfer | Holds when the full-width map is costly relative to the receiver (Qwen, both directions); not in Llama |
| Rank disagreement beats random selection | Not on these tasks (consistently better in 1 of 8 direction–task pairs) |
| Reconstruction error selects good transfer maps | No |

## 6. Related work and novelty

Single-model cache compression by transform coding is covered by KVTC (calibrated PCA + bit allocation)
and refinements (AATC, NOVA-KV, OSCAR). Cross-model cache reuse covers fine-tuned variants of one
architecture (DroidSpeak, KVComm, ICaRus), learned projectors (C2C, Mixture-of-Translators, LatentAlign)
and, closest to us, closed-form ridge transfer within a family (Heo et al. 2608.03893), compact
attention-calibrated mappers (CacheBridge 2609.00891) and selective recomputation after mapping
(RaReCache 2610.11358). BellowsKV (2610.35023) is the closest structural precedent: one quantized
latent read by several layers of one model through their own projections.

We found no work that stores one compressed cache and has models of different sizes decode it without
training. The contribution is that setup and its evaluation, including where it pays off (costly maps
relative to the receiver) and where it does not, plus negative findings about head-aligned maps,
reconstruction-based model selection and rank-disagreement selection on template-free tasks.

## 7. Limitations

- Small models (0.6B–4B), two families, one GPU class for quality runs; 24 perplexity sequences and
  100 summary items per setting. Differences of a few hundredths of NLL are within noise.
- Quantization is simulated (no bit-packing kernels). Latency is measured for receiver-side kernels
  in eager PyTorch at batch 1–8, not in a serving system with paged attention, CUDA graphs or fused
  decode-and-RoPE kernels.
- Calibration and evaluation use general text (WikiText-2, CNN/DailyMail); prompts with shared
  templates (chat, few-shot) may change which selection rule wins.
- The source model's encoding cost (about 8–17 ms per prefix on a T4) is paid once per stored
  prefix and not counted in receiver latency.

## 8. Reproducibility

Experiments run on Colab through the Colab CLI; each script reads its settings from environment
variables and writes JSON. `scripts/` holds the run chains (with automatic reattach after dropped
connections), `analysis/` turns raw JSON in `results/raw/` into the tables in `results/tables/`.
Experiment index: `experiments/01`–`09` (see the README's repository layout).
