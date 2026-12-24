# Results worth taking into the next paper (as of 2026-12-24)

Based on all 74 commits (`main` and `claude/passkey-diagnosis`), the README, the plan and tables 01-41. Every number below was read from its result table. "Pairs" are source -> receiver.
Intervals for exact match are 95% Wilson intervals. "Loss recovered" is the share of the WikiText-2 loss from dropping the middle of the prompt.

## 1. Core results

### 1.1 The prompt text plus another model's 16x cache beats either one alone

Holds on all three pairs, T = 4096, L4, closed form, no exact receiver layer. Tables 22, 23, 29.

| Pair | 8 digits: text alone / cache alone / both | both, with another document's cache | WikiText-2 loss recovered: text / cache / both |
|---|---|---|---|
| Qwen3 0.6B -> 4B (24 prompts) | 0% / 21% / **75%** | 0% | -26% / 38% / **57%** |
| Qwen2.5 1.5B -> 7B (24) | 0% / 0% / **25%** | 0% | 7% / 40% / **62%** |
| Llama 3.2 1B -> 3B (48) | 0% / 25% / **94%** | 0% | -8% / 58% / **71%** |

- All paired intervals against text alone and cache alone exclude zero. With 3 exact layers, Qwen2.5 reaches 75% on 8 digits.
- Use 8 digits as the headline. On 5 digits another document's cache already gives 65% on Qwen3, so that test does not isolate the transferred content.
- **State with it:** measured time is 30% (Qwen3) and 16% (Qwen2.5) of a full prefill at 8192 tokens, without the small model. The 4-15% in tables 22 and 23 are operation counts.
- **State with it:** the map was fitted on WikiText-2. It recovers 17% on code and is worse than dropping the pages on German (table 34). On Qwen2.5 at 8192 tokens 8 digits fall to 12%. Mixed calibration text is untested for this method.
- Closest work: Heo et al. 2608.03893, KV-Lingo 2609.32610, RidgeFill 2611.09709. The combination was not found.

### 1.2 The small model's compressed cache finds the pages, the large model computes only those

T = 8192, pages of 64 tokens, best 25% computed exactly. Tables 31, 32. Times on an L4, first answer token.

| | Qwen3 0.6B -> 4B | Qwen2.5 1.5B -> 7B |
|---|---|---|
| 8 digits, 48 prompts | 100% [93, 100] | 98% [89, 100] |
| four similar facts, 48 prompts | 100% [93, 100] | 88% [75, 94] |
| WikiText-2 loss recovered | 92% | 87% |
| time, small model's cache already stored | 25% of a full prefill | 29% |
| time, small model's prefill and encoding included | 57% | 59% |
| stored size against the receiver's cache | 5.2% | 3.9% |

- An earlier version of the test also ran Llama 1B -> 8B: 24 of 24 passkeys at 4k and 22 of 24 at 8k (table 20).
- The pages depend on the question. With the cache stored, a full prefill is cheaper from about the 5th (Qwen3) or 4th (Qwen2.5) question on the same prompt; from cold, from the 3rd.
- **Novelty risk, not in our notes before:** Speculative Prefill (2502.02789) already lets a small model choose chunks by attention and the large model compute only those, at their original positions,
  without training; Cross-Family Speculative Prefill (2603.02631) extends it. What is left for us: selection from a stored 16x cache with the receiver's own query, so the small model
  does not run again for a new question. This must be compared directly.
- **Missing baselines:** Speculative Prefill, random pages, and plain text retrieval (BM25 or embeddings).

### 1.3 Why transferred caches lose exact facts: the keys, not the values

Qwen3 0.6B -> 4B, 48 prompts, 5 digits, table 21. Mapped keys with exact values: 0%. Exact keys with mapped values: 100%, also at 16x. Predicting keys before the receiver's normalization: 88%.
One pair only. KV-Lingo already reports the failure and the pre-normalization fix; the swap test is ours. It explains 1.1.

## 2. Supporting results

- **One 16x cache, three models** (Qwen3 0.6B read by 0.6B, 1.7B and 4B; T = 1024, table 16). With 30% of positions recomputed: 16.06 perplexity on 1.7B (exact 15.49) and 13.39 on 4B (exact 12.43);
  the source itself reads it at 19.59-19.69 (exact 19.24). Not found in the literature checked, but narrow. Selective recompute after mapping is RaReCache (2610.11358).
- **Attaching a new receiver takes 15-26 seconds** and 8 calibration prompts, on six pairs up to 8B; with 20% recompute, summary NLL rises by at most 0.025 against 48 prompts (table 19; at 10% recompute by up to 0.07).
- **Real packed files on the GPU** (Qwen3 0.6B -> 4B, table 17): reading a stored cache with 30% recompute takes 144 ms against 206 ms for a prefill, at 13.38 against 12.43 perplexity.
  First use costs more than a prefill (256 ms).
- **Two cheap improvements:** reading 16 source layers instead of 8 adds 4-5 points of WikiText-2 loss recovered at no storage (tables 28, 30, not pre-set); restoring key length on Qwen2.5 raises 5 digits from 35% to 79% (table 23).

## 3. Needs one more test first

- **Storing a cache as its difference from what the text and the small cache predict** (table 35, all pre-set rules passed): a quarter of the bits at better quality (88% at 64x against 82% at 16x).
  The small cache is not counted; with it counted, 88% against 82% at about the same total size. One pair, WikiText-2 only.
- **Difference from the text alone:** about half the bits at equal quality (83% at 32x against 82% at 16x). Same model, no small cache needed. Not pre-set, one model. The simpler and more useful of the two.

## 4. Negative results that make the paper stronger

- The jointly fitted basis, the original idea of this repository, loses most of its advantage once the receiver has a strong decoder (tables 06, 07).
- One reconstructed cache scored better than the exact cache on WikiText-2, which cannot be recovered information. In its sister arm, more than half of the score was there with the wrong document (tables 33, 37). Every method needs a wrong-document control and text outside the calibration set.
- The chunk-cache table passed 4 of 5 rules on Qwen3 and 1 of 5 on Qwen2.5 (table 41). One model family is not enough.
- Also no-go: drafting, storing only the remainder, two sources, pages with text and cache, depth-parallel prefill, prompt-adaptive map.

## 5. Claims in the README that should not go into the paper as written

1. **"Exact prefill runs out of memory at 16k" (section 18).** The failure is caught around our own code, which also keeps a second copy of all keys and values in 32 bits and packs it. By size, model plus cache need about
   16 GB (7B), 10 GB (4B) and 17 GB (8B at 8k) of 22 GB. Not rerun, but the claim is not supported.
2. **WikiText-2 perplexity in table 20.** Pages are chosen with the first 16 tokens of the text that is then scored (`experiments/13_paged_in_vram_recall.py`, `Q_wt = capture_queries_B(cont[:16], ...)`). Use tables 31 and 32.
3. **"3.7-8.5x faster" (section 18)** leaves out the small model's prefill and encoding.
4. **"Keys locate the right page, values blur digits" (section 18).** Table 21 shows the opposite.
5. **"0% for dense transfer" (section 18)** describes the older map. The corrected one gives 65% on Qwen3 with the cache alone (table 22).
6. **"8.2-10x lower VRAM" next to ArkVale** is against the full cache, not against ArkVale. Our ArkVale is a rebuild, and its perplexity is better than ours at every budget.
7. **"L0-probe beats random at 1024 on all six pairs"** comes from 6 texts. In the main test (24 texts, 100 summaries) the differences are small and go both ways.
8. Sections 8 and 9 are T4 timings; do not mix them with L4 numbers.

## 6. Suggested paper

**Claim:** a small model's compressed cache is useful to a larger model in two ways: as an index that tells it what to compute, and as a supplement to the text it already has.
Order: 1.3 (why plain transfer fails), 1.1 (what fixes it), 1.2 (when to recompute instead), the three-model cache and packed timing as systems support, section 4 as the evaluation lesson.

**Before submission, in this order:**
1. Page finding against Speculative Prefill, random pages and text retrieval, on RULER. This decides whether 1.2 is a contribution.
2. Text plus cache with mixed calibration text, scored on code and German.
3. The Llama pair in the 8192-token page test, and the key/value swap on a second pair.
