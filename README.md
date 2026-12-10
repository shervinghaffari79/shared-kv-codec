# shared-kv-codec

**One compressed prefix KV cache that several models of a family can read.**

A source model prefills a shared prefix once. Each layer's keys (before RoPE) and values are
compressed into a small number of coefficients per token and quantized. Every model in the family,
the source included, reads the same stored cache through its own linear decoder. Everything is
fitted in closed form from a little calibration text: no training, no changes to the models.

Findings so far (four directions, Qwen3 0.6B ↔ 1.7B and Llama-3.2 1B ↔ 3B):

- With a simple 3-neighbour decoder, a basis fitted jointly for all readers (closed-form reduced-rank
  regression) is clearly better for the receiving model than the reader's own PCA basis (sections 2–4).
- **That advantage mostly disappears once the receiver uses a strong decoder** (top-8 source layers,
  section 5): small receiver gains remain in 3 of 4 directions, none in Llama 1B → 3B. Most of the
  earlier gain came from compensating for a weak decoder.
- **The strongest uncompressed map beats every compressed cache** (full-width ridge from the top-8
  source layers, section 6). At 16× the compressed cache costs about 0.4–0.7 perplexity against it,
  and 0.05–0.5 summary NLL; the cost is largest when the receiver is much larger (Llama 1B → 3B).
- What remains: one 16× cache that the source reads at a modest cost (+0.4 ppl in Qwen, +0.45–1.1
  in Llama, against its exact cache) and other models read in
  closed form. With selective recompute (section 7), its gap to the uncompressed map closes by
  ρ ≈ 0.3–0.5 for Qwen 0.6B → 1.7B, where its decoder is also 4× cheaper than the full-width map
  (measured on a T4: better and faster than the full-width map at 45–85% of a prefill); for
  Llama 1B → 3B the gap only narrows and the uncompressed map wins at equal compute. For large-to-small
  transfer (Qwen 1.7B → 0.6B) the full-width map costs more than the receiver's own prefill, while
  the 16× cache plus 30% recompute reaches nearly the same quality at 0.57 of a prefill. In both Llama
  directions the full-width map is cheap (8–14% of a prefill) and wins at equal compute.

> Full write-up: [`docs/technical_report.md`](docs/technical_report.md).
>
> Status: research in progress. Results below are from small models (0.6B–3B) on a free/paid Colab
> T4. See [Limits](#limits) before citing anything.

## Method

For source layer `s` and tensor `K` or `V`:

- **Encoder:** `Z_s = (X_s − μ) E_s`, where `X_s` concatenates the source's layers `s−1, s, s+1`.
  `E_s` is the closed-form reduced-rank regression of the weighted target
  `[A_s / σ_A, √w · B_l / σ_B, …]` on `X_s`, keeping 256 directions.
  - `w = 0`: the reader's own PCA basis (per-layer transform coding, as in KVTC).
  - `w > 0`: a basis shared between reader and receivers. `w = ∞`: fitted for the receivers only.
- **Quantizer:** fixed Gaussian-optimal uniform steps per coefficient, set from calibration
  statistics, no per-token metadata. Bits per coefficient by reverse water-filling under the same
  weighted objective.
- **Decoders:** least-squares linear maps from the stored coefficients to each model's layer; the
  receiver reapplies its own RoPE. Each model computes the first 4 (sink) tokens itself, which is
  exact and cheap because attention is causal.
- Compression ratios are relative to the **source** model's fp16 cache.

## Key results (so far)

### 1. Low-rank alone loses to quantization (background)

On Qwen2.5-0.5B and 1.5B, plain per-group quantization beats per-page SVD, shared-basis SVD and
low-rank + 2-bit hybrids at equal bytes (`results/tables/01*`). This motivated transform coding with
bit allocation instead of low-rank alone.

### 2. Shared basis vs the reader's own basis (Qwen3-0.6B ↔ 1.7B, quantized, water-filling)

WikiText-2 perplexity, reader / receiver:

| Compression | Direction | Reader's own basis | Shared, w = 0.25 | Shared, w = 1 |
|---|---|---|---|---|
| 16× | 0.6B reads → 1.7B | 19.63 / 21.00 | **19.57 / 19.99** | 19.69 / 19.29 |
| 16× | 1.7B reads → 0.6B | 15.86 / 26.08 | **15.83 / 24.67** | 15.87 / 23.53 |

Exact caches: 0.6B 19.22, 1.7B 15.45. Uncompressed linear transfer to the receiver: 18.27 (→1.7B),
22.16 (→0.6B).

### 3. Real-data tasks (`results/tables/04_extended_real_data.txt`)

CNN/DailyMail summary negative log-likelihood per token, 16×, receiver (lower is better):

| Direction | Reader's own basis | Shared, w = 1 | Share of gap to uncompressed transfer closed | Reader cost |
|---|---|---|---|---|
| Qwen3 0.6B → 1.7B | 3.530 | **3.143** | 59% | +0.001 |
| Qwen3 1.7B → 0.6B | 3.278 | **2.789** | 76% | −0.009 |
| Llama-3.2 1B → 3B | 3.097 | **3.009** | 19% | +0.090 (w = 0.25: +0.015) |
| Llama-3.2 3B → 1B | 3.170 | **2.679** | 68% | +0.026 (w = 0.25: +0.006) |

HotpotQA (distractor setting, 10 real passages): informative only where the receiver uses the
passages. Qwen 1.7B → 0.6B at 16×: answer found 15% → 21%, F1 16 → 19, answer NLL 4.40 → 3.87 with
the shared basis. Qwen3-1.7B and the Llama reader do not separate the methods (see Limits).

### 4. Three models reading one cache

Qwen3-0.6B reads; Qwen3-1.7B and Qwen3-4B decode the same stored cache (bf16, L4).
Full tables: `results/tables/05_three_models_one_cache.txt`.

WikiText-2 perplexity:

| Setting | 0.6B (reader) | 1.7B | 4B |
|---|---|---|---|
| Own exact cache | 19.24 | 15.49 | 12.43 |
| No prefix | — | 29.99 | 24.52 |
| Uncompressed transfer | — | 18.33 | 17.00 |
| 16×, reader's own basis | 19.62 | 21.05 | 20.72 |
| 16×, shared w = 0.25 | **19.61** | 19.97 | 18.88 |
| 16×, shared w = 1 | 19.69 | **19.50** | **18.16** |

CNN/DailyMail summary NLL per token:

| Setting | 0.6B (reader) | 1.7B | 4B |
|---|---|---|---|
| Own exact cache | 2.334 | 2.398 | 2.440 |
| No article | — | 4.040 | 3.939 |
| Uncompressed transfer | — | 2.880 | 3.354 |
| 16×, reader's own basis | 2.368 | 3.533 | 3.880 |
| 16×, shared w = 0.25 | 2.375 | 3.346 | 3.732 |
| 16×, shared w = 1 | 2.387 | **3.278** | **3.590** |

At 16× with w = 1 the shared basis closes 57% / 69% (WikiText-2) and 39% / 55% (CNN/DailyMail) of
the 1.7B / 4B receivers' gap to uncompressed transfer; the reader's cost is at most +0.07 perplexity
and +0.02 NLL (w = 0.25: +0.01 / +0.007). On HotpotQA the 0.6B → 4B transfer itself fails
(uncompressed transfer scores below no passages), so that cell cannot separate the methods.

### 5. Mapper comparison (strongest closed-form decoders), `results/tables/06_mapper_comparison.txt`

The receiver also gets a stronger decoder: per-target-head ridge from the codes of the top-8 source
layers (chosen per target layer by single-layer fit, as in Heo et al. / CacheBridge), instead of the
3-neighbour decoder. Same stored codes; only the receiver's decoder changes. Receiver results with
the top-8 decoder (fp32, T4); lower is better:

| Direction | Task, budget | own basis (w=0) | shared w=0.25 | shared w=1 | uncompressed transfer (3-nbr / per-head top-8) | reader cost (w=1 vs w=0) |
|---|---|---|---|---|---|---|
| Qwen 0.6B → 1.7B | WikiText-2 ppl, 32× | 19.98 | 19.62 | 19.49 | 18.27 / 19.13 | +0.09 |
| | WikiText-2 ppl, 16× | 18.55 | 18.31 | 18.11 | | +0.06 |
| | CNN/DM NLL, 32× | 3.479 | 3.443 | 3.301 | 2.874 / 3.161 | +0.008 |
| | CNN/DM NLL, 16× | 2.951 | 2.928 | 2.853 | | +0.001 |
| Qwen 1.7B → 0.6B | WikiText-2 ppl, 32× | 25.28 | 24.96 | 24.29 | 22.16 / 23.58 | +0.11 |
| | WikiText-2 ppl, 16× | 22.60 | 22.38 | 21.99 | | +0.01 |
| | CNN/DM NLL, 32× | 3.021 | 3.022 | 2.910 | 2.631 / 2.797 | +0.001 |
| | CNN/DM NLL, 16× | 2.652 | 2.654 | 2.622 | | −0.009 |
| Llama 1B → 3B (fp16) | WikiText-2 ppl, 32× | 10.47 | 10.61 | 10.43 | 9.06 / 10.00 | +0.39 |
| | WikiText-2 ppl, 16× | 9.41 | 9.42 | 9.31 | | −0.07 |
| | CNN/DM NLL, 32× | 3.017 | 3.046 | 3.038 | 2.638 / 2.984 | +0.21 |
| | CNN/DM NLL, 16× | 2.716 | 2.754 | 2.731 | | +0.09 |
| Llama 3B → 1B (fp16) | WikiText-2 ppl, 32× | 11.88 | 11.88 | 11.64 | 11.45 / 11.48 | +0.09 |
| | WikiText-2 ppl, 16× | 11.15 | 11.09 | 11.00 | | +0.06 |
| | CNN/DM NLL, 32× | 2.404 | 2.447 | 2.372 | 2.450 / 2.265 | +0.07 |
| | CNN/DM NLL, 16× | 2.171 | 2.174 | 2.153 | | +0.03 |

- Qwen: the shared basis (w=1) still helps with the strong decoder in all 8 cells, but by less. At 16×,
  0.6B → 1.7B: −0.44 ppl / −0.10 NLL with top-8 against −1.71 / −0.39 with the 3-neighbour decoder;
  1.7B → 0.6B: −0.62 / −0.03 against −2.56 / −0.49. A better decoder recovers much of what the
  shared basis gave. w=0.25 is no longer reliably better than w=0 on CNN/DM.
- Llama 1B → 3B: with the top-8 decoder the shared basis no longer helps. Perplexity improves
  slightly (−0.10 at 16×), CNN/DM gets slightly worse (+0.015 at 16×, +0.021 at 32×), and the reader
  pays more than in Qwen. Here the strong decoder recovers essentially all of the shared-basis gain
  (with the 3-neighbour decoder: −1.04 ppl / −0.09 NLL at 16×).
- Llama 3B → 1B: small gains remain (16×: −0.15 ppl / −0.018 NLL, against −2.03 / −0.49 with the
  3-neighbour decoder), at a reader cost of +0.06 ppl / +0.03 NLL.
- Overall: with a strong receiver decoder, the shared basis gives small receiver gains in 3 of 4
  directions and none in Llama 1B → 3B. Most of its earlier advantage came from compensating for a
  weak decoder; the remaining effect is small and not worth much reader cost.
- The top-8 decoder on 16× codes beats both uncompressed transfer baselines in Qwen (with w=1) and
  in Llama 3B → 1B (even with w=0), not in Llama 1B → 3B. It does not beat the full-width top-8
  uncompressed map (next section). Rank-limited codes act
  as a regulariser; the per-head CacheBridge-style map (head h reads only head h) is weaker than the
  full-width 3-neighbour map here, since heads are not aligned across models.

### 6. Full-width top-8 uncompressed transfer, `results/tables/07_fullwidth_transfer.txt`

The strongest uncompressed linear baseline: each target layer (all heads) is a ridge regression on the
full-width K or V of the same 8 source layers the top-8 decoder uses, so every target head reads every
source head. Ridge either fixed (1e-3 × mean eigenvalue, as everywhere else) or tuned per layer on 8
held-out calibration sequences (by reconstruction error) and refitted on all 48. The refitted
3-neighbour map reproduces the mapper run exactly (consistency check).

| Receiver | 3-nbr | per-head top-8 | **full-width top-8, ridge 1e-3** | full-width top-8, tuned | best compressed (16×, w=1, top-8 decoder) |
|---|---|---|---|---|---|
| Qwen 0.6B → 1.7B, WikiText-2 ppl | 18.27 | 19.13 | **17.56** | 18.00 | 18.11 |
| Qwen 0.6B → 1.7B, CNN/DM NLL | 2.874 | 3.161 | **2.712** | 2.809 | 2.853 |
| Qwen 1.7B → 0.6B, WikiText-2 ppl | 22.16 | 23.58 | **21.44** | 21.84 | 21.99 |
| Qwen 1.7B → 0.6B, CNN/DM NLL | 2.631 | 2.797 | 2.567 | **2.566** | 2.622 |
| Llama 1B → 3B, WikiText-2 ppl | 9.06 | 10.00 | **8.58** | 8.75 | 9.31 |
| Llama 1B → 3B, CNN/DM NLL | 2.638 | 2.984 | **2.224** | 2.350 | 2.716 |
| Llama 3B → 1B, WikiText-2 ppl | 11.45 | 11.48 | **10.59** | 10.80 | 11.00 |
| Llama 3B → 1B, CNN/DM NLL | 2.450 | 2.265 | **2.031** | 2.087 | 2.153 |

- The full-width top-8 map beats every compressed configuration in all four directions, so
  "compressed codes beat uncompressed transfer" does not hold against the strongest uncompressed baseline.
- Tuning the ridge for reconstruction error picks stronger regularisation and is no better downstream
  than the fixed small ridge in all four directions (worse on perplexity, equal or worse on CNN/DM):
  reconstruction error is not the right selection criterion for transfer.
- Llama 1B → 3B: the full-width map recovers 65% of the prefix's value on CNN/DM (3-neighbour: 38%),
  and the 16× compressed cache falls well behind it (+0.49 NLL): when the receiver is much larger,
  compression costs a lot.

### 7. Selective recompute: receiver compute vs quality, `results/tables/08_selective_recompute.txt`

The receiver starts from a transferred cache and recomputes a fraction ρ of the prefix positions
through all its layers, attending to the transferred cache elsewhere (CacheBlend-style). Positions are
chosen by RaReCache's rank disagreement (2610.11358, r = 128), at random, or as the suffix; or the
receiver computes its first ρL layers exactly (DroidSpeak adapted, as in RaReCache). "No transfer"
prefills only the first 4 and the last ρ of the positions. Checks: recomputing every position
reproduces the exact cache (max relative error 2.5e-5), and masked suffix recompute equals a plain
forward pass (3e-6).

Qwen3-0.6B → 1.7B, best rule per row (rank disagreement or random, which are within noise of each
other); lower is better:

| Receiver budget ρ | 0 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|
| WikiText-2 ppl: no transfer (own prefill of last ρ) | 29.84 | 21.03 | 19.46 | 19.08 | 17.49 |
| full-width top-8 map (uncompressed) | 17.56 | 16.73 | 16.30 | 15.95 | 15.45 |
| 16× shared cache (w=1), top-8 decoder | 18.11 | 17.03 | 16.47 | 16.07 | 15.44 |
| 16× own basis (w=0), top-8 decoder | 18.55 | 17.44 | 16.72 | 16.29 | 15.51 |
| CNN/DM NLL: no transfer | 4.038 | 3.847 | 3.699 | 3.567 | 3.343 |
| full-width top-8 map | 2.712 | 2.597 | 2.561 | 2.514 | 2.466 |
| 16× shared cache (w=1) | 2.853 | 2.710 | 2.608 | 2.535 | 2.458 |
| 16× own basis (w=0) | 2.951 | 2.779 | 2.645 | 2.546 | 2.461 |

Exact cache: 15.45 ppl, 2.401 NLL. Receiver-side map cost per token, from parameter counts: the
full-width map is 33% of the receiver's own prefill, the 16× code decoder 8%.

Llama-3.2-1B → 3B (fp16), same rows (best of rank disagreement / random; for the 16× caches rank
disagreement only). Exact cache: 7.54 ppl, 1.680 NLL. Map cost: full-width 8%, 16× decoder 4%.

| Receiver budget ρ | 0 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|
| WikiText-2 ppl: no transfer | 13.98 | 9.83 | 9.00 | 8.59 | 8.15 |
| full-width top-8 map | 8.58 | 8.30 | 8.08 | 7.91 | 7.75 |
| 16× shared cache (w=1) | 9.31 | 8.91 | 8.50 | 8.20 | 7.91 |
| 16× own basis (w=0) | 9.41 | 8.93 | 8.54 | 8.25 | 7.92 |
| CNN/DM NLL: no transfer | 3.238 | 2.850 | 2.679 | 2.546 | 2.374 |
| full-width top-8 map | 2.224 | 2.075 | 1.989 | 1.913 | 1.818 |
| 16× shared cache (w=1) | 2.731 | 2.435 | 2.224 | 2.086 | 1.884 |
| 16× own basis (w=0) | 2.716 | 2.440 | 2.222 | 2.066 | 1.873 |

Qwen3-1.7B → 0.6B (large to small). Exact cache: 19.22 ppl, 2.334 NLL. Map cost: **full-width 107%**
(more than the receiver's own prefill), 16× decoder 27%.

| Receiver budget ρ | 0 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|
| WikiText-2 ppl: no transfer | 40.96 | 28.44 | 25.70 | 24.57 | 22.35 |
| full-width top-8 map | 21.44 | 20.76 | 20.39 | 20.12 | 19.54 |
| 16× shared cache (w=1) | 21.99 | 21.17 | 20.61 | 20.19 | 19.80 |
| 16× own basis (w=0) | 22.60 | 21.54 | 20.87 | 20.32 | 19.89 |
| CNN/DM NLL: no transfer | 4.261 | 3.981 | 3.826 | 3.682 | 3.427 |
| full-width top-8 map | 2.567 | 2.515 | 2.474 | 2.447 | 2.391 |
| 16× shared cache (w=1) | 2.622 | 2.551 | 2.505 | 2.462 | 2.395 |
| 16× own basis (w=0) | 2.652 | 2.573 | 2.526 | 2.481 | 2.406 |

Llama-3.2-3B → 1B (large to small, fp16). Exact cache: 9.34 ppl, 1.772 NLL. Map cost: full-width 14%,
16× decoder 3%. Here the layer prefix is the best rule on perplexity, so it is shown too.

| Receiver budget ρ | 0 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|
| WikiText-2 ppl: no transfer | 17.46 | 12.40 | 11.36 | 10.78 | 10.18 |
| full-width top-8 map, best token rule | 10.60 | 10.44 | 10.22 | 10.00 | 9.94 |
| full-width top-8 map, layer prefix | 10.60 | 9.78 | 9.77 | 9.73 | 9.65 |
| 16× shared cache (w=1), rank disagreement | 11.00 | 10.85 | 10.77 | 10.57 | 10.13 |
| 16× shared cache (w=1), layer prefix | 11.00 | 10.03 | 10.02 | 9.96 | 9.82 |
| 16× own basis (w=0), rank disagreement | 11.15 | 10.99 | 10.79 | 10.64 | 10.15 |
| CNN/DM NLL: no transfer | 3.418 | 3.028 | 2.865 | 2.735 | 2.553 |
| full-width top-8 map, best token rule | 2.032 | 1.978 | 1.937 | 1.892 | 1.841 |
| 16× shared cache (w=1), rank disagreement | 2.153 | 2.100 | 2.041 | 1.985 | 1.880 |
| 16× own basis (w=0), rank disagreement | 2.171 | 2.113 | 2.050 | 1.993 | 1.884 |

- Transfer plus recompute beats prefilling only the end of the prompt at every budget, by a wide
  margin (ρ = 0.3: 16.0 vs 19.1 ppl, 2.51 vs 3.57 NLL).
- Qwen 0.6B → 1.7B: recompute closes the gap between the 16× cache and the uncompressed map, from
  0.55 ppl / 0.14 NLL at ρ = 0 to 0.1 / 0.02 at ρ = 0.3 and none at ρ = 0.5. Counting the map, the
  receiver spends about 0.38 of a prefill with the 16× cache at ρ = 0.3 against 0.63 with the
  full-width map, for nearly the same quality. The shared basis helps over the own basis at small
  budgets; at ρ = 0.5 they meet.
- Llama 1B → 3B: recompute narrows the gap but does not close it (0.73 ppl / 0.51 NLL at ρ = 0,
  0.15 / 0.06 at ρ = 0.5). The full-width map is cheap here (8% vs 4%), so at equal receiver compute
  the uncompressed map wins; the 16× cache only saves storage. Shared and own basis are equal.
- Qwen 1.7B → 0.6B: the full-width map costs more than the receiver's own prefill, so it saves no
  compute at all. The 16× cache (27% decoder) at ρ = 0.3 spends 0.57 of a prefill and is within
  0.07 ppl / 0.015 NLL of the full-width map at the same ρ. When a large model's cache serves a
  smaller one, the compressed cache is the only one of the two that saves compute. The shared basis
  is slightly better than the own basis at every budget.
- Llama 3B → 1B: recompute narrows the gap (0.41 ppl / 0.12 NLL at ρ = 0, 0.17 / 0.04 at ρ = 0.5) but
  the full-width map is cheap (14% vs 3%), so at equal receiver compute it wins, as in Llama 1B → 3B.
  Computing the receiver's first 2 of 16 layers exactly recovers most of the perplexity gap, so the
  early layers carry most of the transfer error here; on CNN/DM token recompute is better.
- Overall: the 16× cache plus recompute beats the uncompressed map at equal receiver compute in both
  Qwen directions and loses in both Llama directions. It pays off when the full-width map is costly
  relative to the receiver (Qwen: 33% and 107% of a prefill; Llama: 8% and 14%) and when 16×
  compression loses little for the pair.
- Rank disagreement does not reliably beat random selection here: random is equal or better in
  Qwen 0.6B → 1.7B and in both Llama directions (clearly on CNN/DM); rank disagreement is better on
  Qwen 1.7B → 0.6B CNN/DM. RaReCache's advantage comes from skipping shared prompt templates, which these tasks do
  not have. The layer prefix is worse; the suffix is competitive on Llama perplexity but poor on
  CNN/DM.

### 8. Measured receiver latency (T4, fp16, batch 1), `results/tables/09_receiver_timing.txt`

Wall-clock time of each receiver-side step (median of 10, CUDA events, Hugging Face eager PyTorch),
with random tensors of the right shapes. Shares of the receiver's own prefill at T = 1024:

| Direction | Own prefill | Full-width map | 16× decoder | RoPE + cache | Recompute 0.1 / 0.3 / 0.5 |
|---|---|---|---|---|---|
| Qwen 0.6B → 1.7B | 173 ms | 28% | 7% | 6% | 29% / 44% / 66% |
| Qwen 1.7B → 0.6B | 88 ms | 58% | 14% | 12% | 55% / 58% / 76% |
| Llama 1B → 3B | 358 ms | 8% | 3% | 3% | 17% / 41% / 57% |
| Llama 3B → 1B | 126 ms | 13% | 5% | 5% | 19% / 41% / 59% |

The map shares agree with the multiply-add counts except Qwen 1.7B → 0.6B (58% measured, 107%
counted): the 0.6B receiver's own forward pass is dominated by per-layer overhead at batch 1, which
also makes recomputing 10% of positions cost 55% of a prefill. T = 2048 (in the table file) shows the
same picture with less overhead; Llama 1B → 3B at T = 2048 ran out of memory in this benchmark.

Latency vs quality at T = 1024 (quality from section 7):

- Qwen 0.6B → 1.7B: the 16× cache is better and faster across the 45–85% range, e.g. 62% of a prefill
  gives 16.07 ppl / 2.535 NLL (16×, ρ = 0.3) against 69% for 16.30 / 2.561 (full-width, ρ = 0.2);
  84% gives 15.44 / 2.458 (16×, ρ = 0.5) against 79% for 15.95 / 2.514 (full-width, ρ = 0.3).
- Qwen 1.7B → 0.6B: every full-width path is slower than the receiver's own prefill (125–155%).
  The 16× cache saves time only without recompute (26% of a prefill, 21.99 ppl vs 19.22 exact); with
  recompute it costs 91–94% at batch 1, so little is saved.
- Llama 1B → 3B and 3B → 1B: the full-width map is better at every latency (on CNN/DM within 0.01
  NLL in one case; e.g. Llama 1B → 3B:
  28% gives 8.30 / 2.075 against 37% for 8.50 / 2.224 with the 16× cache).
- Measured latency confirms the multiply-add conclusions: the compressed shared cache wins on
  receiver compute only when the full-width map is costly relative to the receiver. Batched serving,
  CUDA graphs or fused kernels would reduce the per-layer overhead that hurts the small receiver.

### 9. Batched receiver timing (T4, fp16, T = 1024), `results/tables/10_batched_timing.txt`

The same steps for batches of B = 1, 2, 4, 8 prompts, as shares of the receiver's own batched prefill
(per-sequence shares). Paths at ρ = 0.3: full-width = map + RoPE/cache + recompute; 16× = decoder +
RoPE/cache + rank disagreement + recompute.

| Direction | B | Map | 16× decoder | Recompute 0.1 / 0.3 | Full-width + 0.3 | 16× + 0.3 |
|---|---|---|---|---|---|---|
| Qwen 0.6B → 1.7B | 1 | 28% | 7% | 31% / 44% | 79% | 64% |
| | 8 | 26% | 8% | 17% / 38% | 70% | 55% |
| Qwen 1.7B → 0.6B | 1 | 59% | 14% | 58% / 57% | 129% | 93% |
| | 8 | 54% | 16% | 21% / 45% | 110% | 78% |
| Llama 1B → 3B | 1 | 7% | 3% | 17% / 41% | 55% | 53% |
| | 8 | 8% | 4% | 15% / 35% | 46% | 44% |
| Llama 3B → 1B | 1 | 14% | 6% | 27% / 41% | 62% | 60% |
| | 8 | 15% | 4% | 15% / 35% | 52% | 43% |

- Batching removes the per-layer overhead of the small receiver: recomputing 10% of positions for the
  0.6B receiver drops from 58% of a prefill at B = 1 to 21% at B = 8, and the 16× path at ρ = 0.3 from
  93% to 78%. The full-width map stays slower than the receiver's own prefill at every batch size in
  Qwen 1.7B → 0.6B, because the map alone is 54–59% of it.
- The 16× path still pays a fixed 30% (decoder + RoPE/cache + selection) before recompute for the
  0.6B receiver; fusing these steps would be the next engineering step.
- The rankings from section 8 hold at every batch size: the 16× cache is the faster path in both Qwen
  directions; in Llama the two paths take similar time (the full-width map is cheap) and the
  full-width map gives better quality.
- (The first version of this benchmark kept autograd graphs from untimed setup calls, which inflated
  memory and caused the out-of-memory skips in section 8; timed sections always ran without gradients,
  so the section 8 timings are unaffected.)

### 10. Larger receiver: Qwen3-0.6B → 4B (bf16, L4), `results/tables/11_larger_models_recompute.txt`

Same selective-recompute comparison; top-8 source layers chosen in the script. bf16 numbers are
comparable within this run, not with the fp32 Qwen runs (two equal bf16 prefills already differ by
5% in Frobenius norm; see `results/raw/diag_low_precision_recompute.txt`). Map cost: full-width 17%,
16× decoder 4% of the receiver's prefill (multiply-adds).

| Receiver budget ρ | 0 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|
| WikiText-2 ppl: no transfer | 24.52 | 17.54 | 16.10 | 15.49 | 14.31 |
| full-width top-8 map (best of rank disagreement / random) | 16.14 | 14.80 | 14.13 | 13.39 | 12.68 |
| 16× shared cache (w=1), rank disagreement | 16.67 | 15.04 | 14.11 | 13.48 | 12.78 |
| 16× own basis (w=0), rank disagreement | 17.21 | 15.38 | 14.31 | 13.66 | 12.90 |
| CNN/DM NLL: no transfer | 3.939 | 3.883 | 3.732 | 3.563 | 3.333 |
| full-width top-8 map | 3.075 | 2.775 | 2.676 | 2.602 | 2.527 |
| 16× shared cache (w=1) | 3.249 | 2.958 | 2.741 | 2.618 | 2.516 |
| 16× own basis (w=0) | 3.403 | 3.064 | 2.806 | 2.652 | 2.526 |

Exact cache: 12.43 ppl, 2.440 NLL.

- The shared basis helps more with the larger receiver: −0.54 ppl / −0.15 NLL over the own basis at
  ρ = 0 with the top-8 decoder (0.6B → 1.7B: −0.44 / −0.10).
- With recompute the 16× cache matches the full-width map from ρ ≈ 0.2 (within 0.1 ppl and 0.07 NLL;
  better on CNN/DM at ρ = 0.5). Counting the map, the 16× cache at ρ = 0.3 (about 0.34 of a prefill)
  beats the full-width map at ρ = 0.2 (about 0.37): 13.48 / 2.618 against 14.13 / 2.676.
- Rank disagreement beats random on CNN/DM here (ρ ≥ 0.2), random wins on perplexity.

For Qwen3-4B → 1.7B (bf16, L4), the 16× shared cache at ρ = 0.3 scores 16.076 perplexity
and 2.633 summary NLL. The full-width map with the same rank-disagreement rule scores 15.870
and 2.587. At ρ = 0.5, the shared cache scores 15.530 and 2.489, compared with 15.418 and 2.506
for the full-width map. The exact receiver cache scores 15.492 and 2.398.
See [Table 11](results/tables/11_larger_models_recompute.txt) for all budgets and rules.

### 11. Larger-model receiver timing (bf16, L4)

[Table 12](results/tables/12_larger_models_timing.txt) records CUDA-event timing for both Qwen3
directions at 1,024 prefix tokens and batch sizes 1, 2, 4, and 8. It uses synthetic cache tensors
with the models' actual shapes and measures receiver-side operations in eager PyTorch.
At 30% recompute, the 16× path takes 45–59% of a receiver prefill for 0.6B → 4B and 51–95%
for 4B → 1.7B. The full-width path takes 52–64% and 65–101%, respectively.

#### Quality versus measured latency at batch 1

![Quality versus receiver latency for Qwen3-0.6B to 4B](results/figures/qwen3_0.6b_to_4b_quality_latency.png)

![Quality versus receiver latency for Qwen3-4B to 1.7B](results/figures/qwen3_4b_to_1.7b_quality_latency.png)

Quality points come from [Table 11](results/tables/11_larger_models_recompute.txt) (24 WikiText-2
sequences and 100 CNN/DailyMail summaries). Timing uses a 1,024-token prefix, synthetic cache
tensors with real model shapes, and medians of six measurements per stage. The plotted latency sums
the medians for mapping or decoding, RoPE/cache assembly, and, at nonzero recompute fractions,
rank-disagreement selection and recompute. Selection is charged to both paths in these plots,
since both quality curves use that rule. Table 12 excludes selection from the full-width path.
Points are connected in recompute-budget order, with 20% omitted because it was not timed.
These receiver-only estimates exclude source prefill and encoding, bit packing, storage and I/O.

At 50% recompute, 0.6B → 4B uses 149 ms with the 16× shared cache versus 202 ms for
exact prefill. Its perplexity/summary NLL are 12.782/2.516 versus 12.430/2.440 for exact.
For 4B → 1.7B, the same cache setting takes 82 ms versus 78 ms for exact prefill and
trails exact on both quality metrics.

Regenerate with `python analysis/plot_qwen3_quality_latency.py` (requires Matplotlib).

### 12. Bit-packed end-to-end prefix preparation

The [benchmark table and plots](results/tables/13_bitpacked_qwen3.md) compare the 16×
shared cache, full-width top-8 transfer, and receiver-only exact prefill on an NVIDIA L4.
Both models use bf16. Calibration uses the mixed-precision numerics from experiment 07.
Each measured transfer starts with source prefill and ends with the receiver's cache ready
for continuation. The packed path stores variable-width integer fields in actual bytes.
The full-width path writes the source's raw bf16 keys and values. Both write a cache file,
flush it with `fsync`, immediately read it back from the Colab runtime's local filesystem,
restore it to the GPU, and build the receiver cache. The first four tokens come from a separate
receiver prefill. Nonzero recompute budgets use the same rank-disagreement rule on both paths.

The exact baseline runs the receiver's full prefill directly. Latency is elapsed wall time
with CUDA synchronization, including Python staging and the host/GPU transfers. It excludes
model loading, calibration, tokenization and continuation scoring. The file read is page-cache
warm. This benchmark covers one source write and one receiver read per sample, with no network
storage, model swapping, generated-token timing or concurrent serving. The payload size excludes
resident fit matrices, the fixed slot layout and metadata that an external file format would carry.
The 16× ratio is relative to source bf16 cache payload bytes after the four sink positions.

At 50% recompute on WikiText-2, the packed/full-width/exact median latencies are
737/776/216 ms for 0.6B → 4B and 929/1,073/75 ms for 4B → 1.7B. The packed payload
is exactly 16× smaller in both directions. Packing plus unpacking, host-to-device copy,
and decoding are substantial costs in this implementation. This is a storage savings
result and a wall-time improvement over file-backed full-width transfer in this setup.
Exact receiver prefill is faster for a single write/read.

From the repository root on Colab, run the following and repeat with the second source/target
pair `Qwen/Qwen3-4B` and `Qwen/Qwen3-1.7B`, saving its output to
`qwen_4b_1.7b_bitpacked_l4.json`. The script checks packed/unpacked coefficients against the
simulated quantizer before collecting timings. The raw JSON contains per-prefix latencies and scores.

```sh
KV_MODE=bitpacked KV_DTYPE=bf16 KV_WS=1 KV_SMOKE=0 \
  KV_SRC=Qwen/Qwen3-0.6B KV_TGTS=Qwen/Qwen3-4B \
  KV_OUT=/content/qwen_0.6b_4b_bitpacked_l4.json \
  python experiments/07_selective_recompute.py
```

Copy both JSON outputs to `results/raw/` and run `python analysis/plot_bitpacked_benchmark.py`.

### 13. Attention-weighted shared-cache ablation

[Table 14 and plots](results/tables/14_attention_ablation.md) compare a 2 × 2 factorial
at rank 256 and exactly 16× packed payload: attention weighting in the reduced-rank
basis fit, in bit allocation, in both, or in neither. Calibration uses 48 training
prefixes and both models' metrics. The key metric is a block-diagonal second moment
of normalized queries rotated into the key frame at relative offsets 0, 16, 64, 256
and 512. The value metric is the grouped attention output-projection Gram matrix
with cross-KV-head terms omitted. Each metric uses trace normalization and 10% identity
shrinkage. These are sensitivity proxies for weighting errors across channels and readers.

Basis weighting fits the normalized, metric-transformed targets with the same reduced-rank
ridge procedure as the unweighted fit. Allocation weighting scores each coefficient by its
variance times the squared norm of its local per-reader decoder rows under the same metrics;
the unweighted arm uses their Euclidean norms. Both use the same scalar quantizer and slot
budget. The source reads with its local least-squares decoder. The receiver uses the same
top-eight source-layer selections from experiment 07, with ridge coefficients fitted for
each basis before quantization and shared between its two allocation arms. This keeps the
allocation contrast free of decoder refitting.

Every arm scores both readers on 24 WikiText-2 sequences and 100 CNN/DailyMail summaries
after an actual in-memory pack/unpack round trip. Exact caches supply the first four positions
in every arm. There is no selective recompute or disk-timing component in this ablation.
Each per-prefix payload is checked against the same raw bf16 byte budget. Table 14 reports
pointwise paired intervals, including factorial main effects and the interaction.

Basis weighting alone has mixed effects. On CNN/DailyMail it reduces the 0.6B
source's NLL by 0.0152 nats/token but increases the 4B receiver's by 0.0290.
In 4B → 1.7B it reduces the receiver's NLL by 0.0147. Neither receiver shows a clear
WikiText-2 improvement. Bit weighting alone changes every reader-task score by less
than 0.003 nats/token in magnitude. These results support keeping the unweighted
codec as the default for these two directions.

To reproduce the forward run on a bf16 Colab L4 from the repository root:

```sh
KV_MODE=attention_ablation KV_DTYPE=bf16 KV_SMOKE=0 \
  KV_SRC=Qwen/Qwen3-0.6B KV_TGTS=Qwen/Qwen3-4B \
  KV_SEL="$(jq -c '._meta.sel' results/raw/rc_qwen_0.6b_4b.json)" \
  KV_OUT=/content/attention_qwen_0.6b_4b_l4.json \
  python experiments/07_selective_recompute.py
```

For the reverse run use `Qwen/Qwen3-4B`, `Qwen/Qwen3-1.7B`,
`rc_qwen_4b_1.7b.json`, and `attention_qwen_4b_1.7b_l4.json`. Copy both outputs
to `results/raw/` and run `python analysis/plot_attention_ablation.py`.

## Repository layout

| Path | Contents |
|---|---|
| `experiments/01_lowrank_vs_quant.py` | Page SVD / shared-basis SVD / low-rank + quantization vs quantization at equal bytes |
| `experiments/02_shared_codec_fp16.py` | Shared codec, fp16 coefficients, rank sweep, Qwen3 0.6B → 1.7B |
| `experiments/03_shared_codec_quantized.py` | Adds quantization and water-filling; both directions |
| `experiments/04_shared_codec_extended.py` | Any family (mismatched head sizes / layer counts), N receivers, WikiText-2 + HotpotQA + CNN/DailyMail |
| `experiments/05_mapper_comparison.py` | Strongest closed-form mappers and decoders as baselines |
| `experiments/06_fullwidth_transfer.py` | Full-width top-8 uncompressed ridge map (strongest uncompressed linear baseline), ridge tuned on held-out data |
| `experiments/07_selective_recompute.py` | Receiver compute budget vs quality: rank-disagreement (RaReCache), random, suffix and layer-prefix recompute on full-width and 16× compressed caches |
| `experiments/08_receiver_timing.py` | Wall-clock time of receiver-side steps on a T4 (prefill, maps, decoder, RoPE, rank disagreement, recompute) |
| `experiments/09_receiver_timing_batched.py` | The same steps for batches of 1–8 prompts |
| `analysis/` | Scripts that turn raw JSON into the tables in `results/tables/` |
| `results/raw/` | Raw JSON outputs |
| `scripts/` | Colab run chains (sequential runs, automatic reconnection after dropped connections) |
| `docs/related_work_and_gaps.md` | Literature map, gap analysis and novelty checks |

## Reproducing

The experiments run on Google Colab through the [Colab CLI](https://github.com/googlecolab/google-colab-cli):

```bash
uv tool install google-colab-cli      # then sign in on first use
colab new -s run --gpu T4
printf 'import os\nos.environ.update(KV_SRC="Qwen/Qwen3-0.6B", KV_TGTS="Qwen/Qwen3-1.7B", KV_DTYPE="fp32", KV_OUT="/content/out.json")\n' | colab exec -s run
colab exec -s run --timeout 0 -f experiments/04_shared_codec_extended.py
colab download -s run /content/out.json results/raw/out.json
python analysis/analyze_extended.py results/raw/out.json
```

Set `KV_SMOKE=1` for a 5-minute check. Llama models use the ungated `unsloth/Llama-3.2-*` mirrors
in fp16. A full run takes 30–60 minutes on a T4.

## Limits

- Small models (0.6B–3B), two families, ~6k scored tokens per perplexity setting, 80–100 task items.
- Sections 2–4 use a 3-neighbour cross-model map, which understates transfer: the full-width top-8
  map recovers 65% of the prefix's value on CNN/DailyMail for Llama 1B → 3B, against 38% with
  3-neighbour. Sections 5–6 supersede the earlier shared-basis conclusions.
- HotpotQA zero-shot is too noisy at this scale for models that barely use the passages.
- Simulated quantization (no bit-packing kernels). Latency is measured only for the receiver-side
  steps at batch 1 on a T4 in eager PyTorch (section 8), not in a serving system.
- Novelty: no prior work found that stores one compressed cache read by different models without
  training (see `docs/related_work_and_gaps.md`), but the components are standard (reduced-rank
  regression, transform coding, closed-form transfer). Closest precedents: KVTC, Heo et al.
  (2608.03893), CacheBridge (2609.00891), BellowsKV (2610.35023).
