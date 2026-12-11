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

### 4.7 Larger models, multi-reader scaling, projection vs. quantization, and GPU bit-packing

- **Larger Qwen3 (`0.6B → 4B` and `4B → 1.7B`, bf16, L4; [Table 11](../results/tables/11_larger_models_recompute.txt), [Table 12](../results/tables/12_larger_models_timing.txt)):**
  recompute closes the 16× cache's gap to the full-width map by $\rho \approx 0.2\text{–}0.3$ (`0.6B → 4B` at $\rho=0.3$:
  `13.48` ppl / `2.618` NLL at 43–59% of a prefill vs `14.13` / `2.676` for full-width at $\rho=0.2$; `4B → 1.7B` at
  $\rho=0.3$: `16.08` / `2.633` vs `15.87` / `2.587`).
- **Attention-sensitivity weighting ([Table 14](../results/tables/14_attention_ablation.md)):** a paired 2×2 bit-packed
  factorial (`basis` × `bit allocation` weighted by query-$K$ and $W_O$-$V$ Gram matrices) shifts bit-allocation NLL by
  $<0.003$ nats/token and creates opposing source-vs-receiver trade-offs on basis weighting, supporting unweighted MSE.
- **Projection vs. quantization & paired random selection ([Table 15](../results/tables/15_lowrank_vs_quant_codes.txt)):**
  for 1024-wide sources (`Qwen3 0.6B/1.7B`, `Llama-3.2 3B`), quantizing unquantized `rank-256 fp16` (4×) to `16×` water-filling
  adds only `+0.08–0.36` ppl and `+0.025–0.039` NLL (while equal-byte `rank-64 fp16` loses `+1.45–2.40` ppl). Conversely, in
  `Llama-3.2 1B → 3B` (`HD=512 → 1024`), 75% of the 16× loss (`+0.54` ppl / `+0.38` NLL over `rank-256 fp16`) comes from bit
  starvation at 512 bits/slot. Zero-cost `"random"` selection on 16× caches matches or beats `"rank disagreement"` in 7 of 8
  direction–task pairs.
- **`SEL`-aware encoders, global water-filling, 3-model top-8 recompute, and `NH_A != NH_B` ([Table 16](../results/tables/16_sel_encoder_three_model_and_mismatched_nh.txt)):**
  eliminating unassigned source slots when $L_A > L_B$ (`sel-enc`) consistently trims `0.04–0.24` ppl across budgets; global
  cross-layer/$K$-vs-$V$ water-filling splits bits `~48% K / 52% V` and matches per-slot budgets within `0.02` ppl; one stored
  `Qwen3-0.6B` 16× cache serves `0.6B`, `1.7B`, and `4B` simultaneously with top-8 decoders + recompute at `≤ 0.04` ppl /
  `≤ 0.014` NLL penalty vs. 2-model caches; and full-width layer selection transfers cleanly from `Qwen2.5-1.5B` (`NH=2`) to
  `Qwen2.5-7B` (`NH=4`), where source-only `16× w=0` beats shared RRR `w=1` (`7.12` vs `7.78` ppl at $\rho=0.3$).
- **End-to-end GPU bit-packing and sink-folded recompute ([Table 13](../results/tables/13_bitpacked_qwen3.md), [Table 17](../results/tables/17_gpu_bitpack_and_sinkfold.txt)):**
  replacing CPU NumPy packing/unpacking (`460–577 ms`) and the separate 4-token `receiver_sink` pass (`45–58 ms`) with
  vectorized CUDA scatter/gather bit-packing (`GPUPackedCodec`), batched `bmm` encode/decode/RoPE, and sink-folded recompute
  (`positions = [0..3] + S`) speeds up 1-write/1-read end-to-end transfer by **2.4–2.7×** (`691.5 → 255.9 ms` for `0.6B → 4B`,
  `917.0 → 384.8 ms` for `4B → 1.7B` at $\rho=30\%$). For cached reads (`0.6B → 4B`, $\rho=30\%$), receiver load + GPU unpack/decode
  + recompute takes **`143.8 ms` (`13.38` ppl) vs. `206.3 ms` for exact 4B prefill** (`30%` wall-clock speedup from an actual
  7.3 MB disk file, and **`200.4 ms` vs. `1,112.2 ms`** for uncompressed transfer over 1 Gbps remote storage).

### 4.8 Zero-Attention Layer-0 Error-Probe Recompute on Receiver-Blind `16×` Codes (1.7B–8B)

A 5-idea smoke test ([Table 18](../results/tables/18_ideas_smoke.txt)) ruled out depth-asymmetric early-layer recompute
(loses to token-only `random` at equal FLOPs) and embedded `16×→8×` bit-planes (recovers only ~50% of an independent 8×
codec) and identified **Zero-Attention Layer-0 Error-Probe Recompute (`L0-probe`) on receiver-blind (`w=0`) `16×` codes**
as the highest-leverage design. Because Layer 0's pre-RoPE $K_0, V_0$ depend solely on `layer0.input_layernorm(embed_tokens(x))`
with zero attention (`max|dK0|=0.00e+00, max|dV0|=0.00e+00` across all 6 pairs), the receiver obtains exact Layer-0 KV for
all prefix tokens in `0.5–3.1 ms` plus a live per-token error probe (`‖K̂₀ − K₀‖ + ‖V̂₀ − V₀‖`) in `0.3 ms` (`7.5–35×` faster
than `rankdis`).

Full evaluation across 6 pairs up to 8B receivers on NVIDIA L4 ([Table 19](../results/tables/19_l0_probe_full.txt)):
- **Speed & in-VRAM compression at 7B–8B:** `Qwen2.5-1.5B → 7B` (`NH=2 → 4`, `T=4096`) runs end-to-end in **`0.25× / 0.35×`**
  of exact prefill (`315.8 / 435.5 ms` vs `1,262.0 ms`, **2.9–4.0× faster**) at $\rho=0.1 / 0.2$ using **`0.031×` (32× smaller)**
  KV VRAM; `Llama-3.2-1B → Meta-Llama-3.1-8B` (`T=2048`) runs in **`0.34× / 0.46×`** (`226.1 / 311.4 ms` vs `674.0 ms`,
  **2.2–3.0× faster**) using **`0.016×` (62.5× smaller)** KV VRAM; `Qwen3-0.6B → 8B` (13.3× scale-up, `T=1024`) runs in
  **`0.44× / 0.52×`** (`152.7 / 178.9 ms` vs `344.9 ms`) using **`0.048×` (21× smaller)** KV VRAM.
- **Quality:** `L0-probe` beats `rankdis` across almost all pairs/budgets and beats `random` at `T=1024` on all 6 pairs
  (e.g. `Qwen3-8B` `10.74` vs `11.48` ppl; `Qwen2.5-7B` `7.36` vs `8.01`; `Llama-3.1-8B` `8.14` vs `8.71`), at `T=2048` on
  `Qwen2.5-7B` and `Llama-3.1-8B`, and on every CNN/DM budget for `Qwen3-8B` (`2.831/2.558/2.421`) and `Qwen2.5-7B`
  (`2.588/2.316/2.146`). At `T=2048–4096` on smaller models (`Qwen3-4B`) and `T=4096` on `Qwen2.5-7B`, uniform `random`
  slightly edges out unstratified `L0-probe` at $\rho=0.2$, showing that spatial coverage matters at longer contexts.
- **Fast receiver onboarding:** Fitting a receiver decoder on `n=8` prefixes takes **`14.8–26.0s`** on one L4 and matches
  `n=48` within `0.006–0.026` CNN/DM NLL at $\rho=0.2\text{–}0.3$.

### 4.9 In-VRAM `16×` Page Recall (Single-Model & Cross-Model, `T = 4k–16k`)

`experiments/13_paged_in_vram_recall.py` ([Table 20](../results/tables/20_paged_in_vram_recall.txt)) bridges compressed
cross-model KV sharing with page-granular KV recall (`PAGE=64`, sink + 2 recent hot pages) across three model families
(`Qwen2.5-1.5B → 7B`, `Qwen3-0.6B → 4B`, `Llama-3.2-1B → Meta-Llama-3.1-8B`, 24 passkey needles across 6 depths +
WikiText-2 at `T = 4096, 8192, 16384`):

- **Single-model In-VRAM `16×` vs. `ArkVale` CPU offload vs. `PagedEviction`:** storing cold pages `16×` bit-packed
  inside GPU VRAM (zero PCIe) cuts idle KV VRAM **`8.2×–10.0×`**, runs **`1.6×–2.3×` faster** than `ArkVale` pinned-CPU
  PCIe H2D recall (`4.96` vs `11.46 ms` on `7B` `4k@12.5%`; `10.31` vs `23.54 ms` on `8B` `4k@12.5%`), and preserves
  **identical Needle Exact-Match** across every pair and budget (`83.3%–100.0%` vs `0.0%` for `PagedEviction`).
- **Zero-full-decode cross-model page recall + sparse receiver recompute:** dense linear cross-model transfer
  (`cross_full_decode`) gets **`0.0%` EM** on 5-digit passkeys even with 100% of pages decoded (keys retain retrieval
  structure, values blur arbitrary digits) and OOMs alongside exact prefill at `16k` (`7B`, `4B`) and `8k` (`8B`) on a
  22 GiB L4. Projecting only receiver-blind 2-subpage (`32`-tok) source-code centroids through the receiver's K-decoder
  (`1.2–15.4 ms`, `2.0–5.5%` idle VRAM = `18×–51×` smaller) and sparsely recomputing only the top `12.5%–25%` retrieved
  pages (`cross_16x_sub2_rc`) achieves:
  - **`Qwen2.5-1.5B → 7B`:** `95.8%` EM at `8k@12.5%` in **`352 ms` (`7.4×` faster than exact `2,606 ms`)**, and
    **`100.0%` (24/24) EM** at `16k@25%` (`95.8%` at `12.5%`, `657 ms`) where exact `7B` prefill OOMs.
  - **`Qwen3-0.6B → 4B`:** **`100.0%` (24/24) EM** at `8k@12.5%` in **`249 ms` (`8.5×` faster than exact `2,119 ms`)**,
    and **`100.0%` (24/24) EM** at `16k@12.5%` (`462 ms`) where exact `4B` prefill OOMs.
  - **`Llama-3.2-1B → Meta-Llama-3.1-8B`:** **`100.0%` (24/24) EM** at `4k@12.5%` in **`235 ms` (`5.6×` faster than
    exact `1,329 ms`)** — beating even `8B`'s own `(k_min, k_max)` digest (`58.3%` @ `12.5%`, `83.3%` @ `25%`) — and
    **`91.7%` (22/24) EM** at `8k@25%` (`720 ms`, `21 MB` = `0.020×` VRAM) where exact `8B` prefill OOMs.

## 5. What holds and what does not

| Claim | Status |
|---|---|
| The source reads its own 16× cache well | Modest cost: +0.4 ppl in Qwen, +0.45–1.1 in Llama; sharing adds ≤ +0.06 ppl / +0.09 NLL |
| A shared basis is much better for receivers than the reader's own basis | Only with a weak decoder; small or no gain with a strong one |
| Compressed codes beat uncompressed transfer | No: the full-width map beats every compressed cache |
| Transfer + recompute beats partial own prefill | Holds, by a wide margin, in all directions |
| 16× cache + recompute gives better quality per unit of receiver latency than the best uncompressed transfer | Holds when the full-width map is costly relative to the receiver (Qwen, both directions); not in Llama |
| Rank disagreement beats random selection | Not on template-free text (random matches or beats it on both full-width and 16× caches in most pairs, at 0 ms cost) |
| Reconstruction error or static attention Gram metrics improve the codec | No: held-out MSE over-regularizes ridge maps, and 2×2 query/$W_O$ Gram weighting yields $<0.003$ NLL gain on bit allocation |
| Narrow-KV sources (`HD=256/512`) benefit from RRR shared basis (`w=1`) when feeding wider receivers | No: with a top-8 decoder, source-only orthogonal PCA (`w=0`) ties or beats `w=1` (`Llama 1B→3B`, `Qwen2.5 1.5B→7B`) without knowing receivers at encode time |
| Real bit-packed file load + GPU decode + recompute beats exact receiver prefill | Holds for small-to-large reuse (`0.6B→4B`: `143.8 ms` vs `206.3 ms` exact; `200.4 ms` vs `1,112 ms` full-width at 1 Gbps) |
| Zero-attention Layer-0 error probe (`L0-probe`) on `16× w=0` scales to 7B–8B & `T=4096` | Holds: `0.25–0.52×` exact prefill (**2–4× faster**) in `1.6–4.8%` KV VRAM, `15–26s` `n=8` attach, beats `rankdis` and `random` at `T=1024` across all 6 pairs (uniform `random` catches up on some `T=4096` cases without spatial stratification) |
| Zero-full-decode cross-model `16×` page recall + sparse recompute scales to `T=8k–16k` & verbatim retrieval | Holds across Qwen2.5-7B, Qwen3-4B, and Llama-3.1-8B: `91.7%–100.0%` Needle EM (vs `0%` for dense linear transfer & `PagedEviction`), **`3.7×–8.5×` faster** than exact prefill where exact fits, and runs `16k` (`7B`/`4B`) and `8k` (`8B`) cleanly in `2.0–5.5%` VRAM where exact OOMs |
| Single-model In-VRAM `16×` page recall beats `ArkVale` CPU PCIe offload | Holds across all 3 families: **`1.6×–2.3×` faster** recall latency, `8.2×–10.0×` lower VRAM, identical Needle EM |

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

- Models up to 8B (`0.5B–8B`) across Qwen2.5, Qwen3, and Llama-3.1/3.2 at $T = 1024\text{–}16,384$. Exact prefill OOMs at `T=16k` (`Qwen2.5-7B`, `Qwen3-4B`) and `T=8k` (`Llama-3.1-8B`) on a 22 GiB L4; cross-model sparse page recall runs cleanly at those lengths.
- Open evaluation priorities for the paged cross-model retrieval line: matched-byte summary ablations (`1-centroid` vs. `2-subpage` vs. `ClusterKV`/`SpecPC`/`CTkvr`), harder RULER multi-needle/multi-hop & LongBench v2 tasks, joint query-relevance + `L0-probe` triage, and full cold (`Q=1`) vs. amortized (`Q=4, 16`) serving cost accounting.
- Vectorized CUDA bit-packing/unpacking (`GPUPackedCodec`) and `fsync` disk I/O are benchmarked end to end at batch 1 on an L4,
  but not yet integrated into a paged-attention serving engine (vLLM/SGLang) with CUDA graphs or fused Triton unpack-and-GEMM kernels.
- Calibration and evaluation use general text (WikiText-2, CNN/DailyMail); prompts with shared
  templates (chat, few-shot) may change which selection rule wins.
- The source model's encoding cost (about 8–17 ms per prefix on a T4) is paid once per stored
  prefix and not counted in receiver latency.

## 8. Reproducibility

Experiments run on Colab through the Colab CLI; each script reads its settings from environment
variables and writes JSON. `scripts/` holds the run chains (with automatic reattach after dropped
connections), `analysis/` turns raw JSON in `results/raw/` into the tables in `results/tables/`.
Experiment index: `experiments/01`–`13` plus `experiments/ideas_smoke.py` (see the README's repository layout).
