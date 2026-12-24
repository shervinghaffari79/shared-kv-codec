# Experiment plan (as of 2026-12-23)

Main idea: the receiver already has the prompt text, so a shared cache should carry only what it is missing.
Best result so far (experiment 15, Qwen3 0.6B -> 4B, T = 4096): text + 16x cache recovers 100% of 5-digit
passkeys, 75% of 8-digit passkeys and 57% of the WikiText-2 loss, with no receiver layer run exactly.
Second pair (Qwen2.5 1.5B -> 7B, no key normalization): 79%, 25% and 62% with no exact layer; 98%, 75% and 69%
with 3 of 28 layers exact.

| # | Test | Status |
|---|---|---|
| 1 | Cross-model drafting with verification | stage A: NO-GO on both pairs; stage B not run |
| 2 | Experiment 15 on a receiver without key normalization (Qwen2.5 1.5B -> 7B) | done, see section 2 |
| 3 | Store only what the prompt text does not predict | NO-GO on both pairs; section 3 |
| 4 | Combine the caches of two smaller models | NO-GO on both pairs; section 4 |
| 5 | Predict each key's length instead of one correction per head | GO on Llama 1B -> 3B, NO-GO on Qwen2.5 1.5B -> 7B (helps passkeys, not WikiText-2); section 4 |
| 6 | Text + cache on a pair outside the Qwen family (Llama 1B -> 3B) | holds; section 4 |
| 7 | Page summaries + text + cache, with measured time | NO-GO on both pairs; section 5 |
| 8 | Depth-parallel prefill from a predicted middle state | NO-GO on Qwen3 0.6B -> 4B (better on WikiText-2, worse on passkeys; control: the WikiText-2 gain is partly style); section 6 |
| 9 | Store a cache as its difference from the small model's cache | **GO** on Qwen3 0.6B -> 4B (screening, WikiText-2 only); section 6 |
| 10 | Prompt-adaptive map from the exactly computed start of the prompt | NO-GO on Qwen3 0.6B -> 4B (2 of 5 conditions missed narrowly); the uncorrected map fails on German; section 6 |
| 11 | Chunk caches corrected by a linear map, without the model | **GO** on Qwen3 4B (screening, WikiText-2 only), but a fixed shift per position does as well; section 6 |
| 12 | Small model supplies the context correction for the large model's chunk caches | done: **NO-GO**, 0 of 6 comparisons passed; a fixed shift per position does as well or better; section 7, `results/tables/38_idea2_ctx.txt` |
| 13 | Free draft cache: map the large model's cache down to the draft model | done: **NO-GO**, narrowly: quality passed (98% of the own cache), time failed (51% of the draft prefill, limit 50%); section 7, `results/tables/39_idea2_draft.txt` |
| 14 | Restore a cache from a few recomputed layers and a stored difference | done: **NO-GO**, 5 of 7 comparisons passed; 5.3x less storage costs quality on both texts; section 7, `results/tables/40_idea2_part.txt` |
| 15 | Confirmation: chunk caches with a fixed table and the first 64 tokens of every chunk recomputed | done: **NO-GO** on both questions; Qwen3-4B passes 4 of 5 rules, Qwen2.5-7B passes 1 of 5; section 8, `results/tables/41_chunk_confirmation.txt` |

## 1. Cross-model drafting with verification

**Question.** Can the receiver answer at once from another model's cache while its exact prefill runs, and still
produce exactly the output of a normal run?

**Method.**
1. Build the receiver's approximate cache from the prompt text and the source's 16x cache (`joint0`, `joint4`).
2. Draft K tokens greedily from it while the exact prefill runs.
3. When the exact cache is ready, run the draft through it in one pass. Keep the longest prefix that equals the
   exact model's greedy choices, replace the first wrong token by the exact choice, drop the rest.
4. Continue normally from the exact cache.

**Stage A: is the draft good enough? (offline, no concurrency)**
- Measure: accepted tokens before the first rejection (mean, median, share with 0), for K = 8, 16, 32, 64.
- Prompts: WikiText-2 continuations, CNN/DailyMail summaries, passkeys (5 and 8 digits), question answering.
- Drafts compared:
  - text + 16x cache, and the same with 4 exact layers;
  - 16x cache alone, and the old post-normalization map;
  - the receiver's own first layers alone (RidgeFill idea);
  - the source model writing the draft itself (ordinary speculative decoding), the baseline that matters most;
  - the cache of another document, and dropped pages, as controls.
- Check: the verified output equals normal greedy decoding token by token. Batched and one-by-one passes round
  differently in bf16, so run the check in fp32 on a subset and report bf16 mismatches with their logit gap.

**Go / no-go, fixed before the run.** Continue only if text + 16x cache
- has a median of at least 8 accepted tokens on WikiText-2 and CNN/DailyMail, and
- is accepted for longer than the source model's own draft (paired 95% interval above zero).
The second condition matters because the source model can draft without any cache transfer.

**As built (fixed before the first GPU run).** `experiments/16_cross_model_drafting.py`, both pairs, T = 4096. Several
CNN/DailyMail articles or SQuAD paragraphs fill the document; the question is about one from the middle. 48 prompts each
for WikiText-2, CNN/DailyMail and SQuAD, 24 each for 5 and 8 digits. One round of drafting, up to 64 tokens. The source
model drafts from its exact and from its 16x cache. The pre-set decision uses `joint0`; the version with 3 or 4 exact
layers is reported for information. fp32 check of the verified output: passed on a small CPU model (8 of 8, per draft).

**Result, Qwen3 0.6B -> 4B (2026-12-23): NO-GO.** Table: `results/tables/24_drafting_qwen3.txt`. Median accepted tokens of
text + 16x cache: 7 on WikiText-2 and 1 on CNN/DailyMail, against the required 8. It does outlast the source model's own
draft on both (+7.6 [5.2, 10.2] and +2.1 [1.5, 2.9]) and on SQuAD (+3.2 [1.0, 5.5]), but not on passkeys, where the source
model drafts the full answer from its own 16x cache. On CNN/DailyMail most first differences are in the opening
format, so that set says little about content. Verified output equals normal decoding in 181 of 192 long and short
prompts in bf16; the 11 differences have a top-2 logit gap of 0.25 or less.

**Result, Qwen2.5 1.5B -> 7B (2026-12-23): NO-GO.** Table: `results/tables/25_drafting_qwen25.txt`. Median accepted tokens of
text + 16x cache: 5 on WikiText-2 and 0 on CNN/DailyMail. Against the source model's own draft: +3.7 [1.9, 5.6] on
WikiText-2, but -1.9 [-2.9, -1.0] on CNN/DailyMail, -0.5 [-3.3, 2.1] on SQuAD, -0.3 [-1.5, 0.6] on 5 digits and
-2.5 [-3.3, -1.5] on 8 digits. On WikiText-2 the mean (6.6) is close to that of dropped pages (6.0) and of the 16x
cache alone (6.7), so the transferred content adds little there. With 3 exact layers the medians are 6 and 0, also a
NO-GO. Verified output equals normal decoding in 184 of 192 prompts in bf16; the 8 differences have a top-2 logit gap
of 0.125 or less.

**Stage B: is it faster? (only if A passes; it did not, so not run)**
- Exact prefill and drafting run concurrently on one GPU; report time to first token, time until the first verified
  token, total time and total compute, against a normal prefill and against the source model drafting.
- Drafted tokens shown before verification may be withdrawn. Report how often that happens.

**Limits to state.** The exact prefill still runs, so this saves waiting time, not compute.

**Closest work.** VeriCache (2605.17613) drafts from a compressed cache and rejects at the first mismatch; Callo
(2611.18459) drafts from an invalidated cache during prefill and verifies before committing; RebaseKV (2611.35764)
replays its draft without rejecting. All draft from the model's own cache in the passages read. The part left for us
is the source of the draft, another model's cache, so this is an application of the main result, not a headline claim.
VeriCache reports about 19 accepted tokens for its compressed cache against about 3 for a small draft model
(Qwen 32B / 1.7B, draft length 30), which supports testing the second go / no-go condition.

## 2. Receiver without key normalization (done 2026-12-23)

Qwen2.5 1.5B -> 7B, T = 4096, L4. Full table: `results/tables/23_receiver_side_qwen25.txt`.
Compute is estimated from parameter counts, it is not a latency.

| Cache | Compute | 5 digits (48) | 8 digits (24) | WikiText-2 loss recovered |
|---|---|---|---|---|
| 16x cache alone | 1% | 0% | 0% | 40% |
| text alone | 3% | 0% | 0% | 7% |
| text + 16x cache | 4% | 79% | 25% | 62% |
| text + another document's cache | 4% | 15% | 0% | -10% |
| 3 exact layers alone | 12% | 0% | 0% | 32% |
| 3 exact layers + 16x cache | 13% | 98% | 75% | 69% |
| 10 exact layers alone | 37% | 77% | 25% | 66% |

- Combining the two sources beats either one alone on all five sets (paired 95% intervals exclude zero), as on Qwen3.
- The transfer with no exact layer is weaker than on Qwen3 0.6B -> 4B (79% against 100% on 5 digits).
- Without key normalization the key length must be restored: 35% -> 79% on 5 digits for text + 16x cache.
- With 3 exact layers, another document's cache still gives 69% on 5 digits, so part of that score does not come
  from the transferred content. On 8 digits it gives 4% against 75%.
- Adding a second previous token does not help (79% and 79%; 25% and 33%, interval on the loss includes zero).

## 3. Store only what the prompt text does not predict (fixed before the first GPU run)

**Question.** At the same stored size, is a cache that leaves out what the text already predicts better than the current one?

**Method.** The encoder predicts the source's K, V from the source's own embeddings of the current and previous token
(closed-form ridge) and codes only the remainder. It does not know the receiver. The receiver combines the codes with
its own embeddings. Sizes 16x, 32x, 64x; both pairs; 48 WikiText-2, 48 eight-digit, 24 five-digit and 24 name prompts.

**Arms.** `cur`: the current cache. `full`: same content, but bits shared between layers and source layers chosen by what
they add to the text. `rem`: as `full`, storing only the remainder. `rem - full` isolates the idea; without it a gain
could come from the better bit allocation alone.

**Decision.** GO if, with no exact receiver layer, `rem` has a lower loss than `cur` at the same size (95% interval below
zero) on WikiText-2 and on 8-digit passkeys, at two or more of the three sizes. If `rem - full` is not clearly below zero,
the gain is credited to the allocation and not to the idea.

**Limit.** The source's embedding table is needed for encoding only. Sizes count the codes, not the shared maps.

**Result, Qwen3 0.6B -> 4B (2026-12-23): NO-GO.** Table: `results/tables/26_remainder_qwen3.txt`. No exact layers:

| Size | WikiText-2 loss recovered, `cur` / `rem` | 8 digits, `cur` / `rem` | `rem - cur` NLL, WikiText-2 | `rem - cur` NLL, 8 digits |
|---|---|---|---|---|
| 16x | 61% / 60% | 75% / 75% | +0.005 [+0.001, +0.010] | -0.007 [-0.058, +0.041] |
| 32x | 57% / 56% | 75% / 77% | +0.001 [-0.003, +0.005] | -0.020 [-0.107, +0.048] |
| 64x | 50% / 51% | 73% / 71% | -0.003 [-0.006, +0.000] | +0.019 [-0.059, +0.098] |

- The text predicts about half of the source's variance (K 0.48, V 0.47), and leaving it out cut the source's own
  reconstruction error in a held-out check. That did not carry over to the receiver: its explained variance is the same
  for both (0.759 / 0.644 against 0.754 / 0.641 at 16x). On this pair the transfer map, not the stored precision,
  seems to limit quality; not tested directly, and not true for Qwen2.5 below.
- Side result, this pair only: size matters little. The current cache at 64x keeps 50% of the WikiText-2 loss and 73% on 8 digits,
  against 61% and 75% at 16x.
- With another document's cache, `rem` still scores 46% on 8 digits (`cur`: 15%), so its passkey score reflects the
  transferred content less than that of `cur` does.

**Result, Qwen2.5 1.5B -> 7B (2026-12-23): NO-GO.** Table: `results/tables/27_remainder_qwen25.txt`. No exact layers:

| Size | WikiText-2 loss recovered, `cur` / `rem` | 8 digits, `cur` / `rem` | 5 digits, `cur` / `rem` | `rem - cur` NLL, WikiText-2 | `rem - cur` NLL, 8 digits |
|---|---|---|---|---|---|
| 16x | 66% / 62% | 25% / 17% | 79% / 54% | +0.011 [+0.007, +0.017] | +0.137 [+0.079, +0.202] |
| 32x | 60% / 57% | 2% / 8% | 50% / 21% | +0.006 [+0.001, +0.012] | +0.115 [+0.046, +0.186] |
| 64x | 51% / 52% | 0% / 0% | 0% / 0% | -0.003 [-0.007, +0.002] | -0.240 [-0.318, -0.168] |

- Here `rem` is worse than `cur` at 16x and 32x. At 64x it has a lower passkey loss, but both score 0%.
- Size does matter on this pair: with `cur`, 5 digits fall from 79% to 50% to 0% and 8 digits from 25% to 2% to 0%.
  With 3 exact layers 16x gives 77% on 8 digits, 32x 48% and 64x 6%.
- Rates are not comparable between the pairs. The Qwen2.5 1.5B cache is four times narrower than the Qwen3 0.6B
  cache, so its 16x cache has as many bits per token (14336) as the Qwen3 cache at 64x.

## 4. Two sources, key length, Llama (fixed before the first GPU run)

Experiment 18, T = 4096, 48 WikiText-2, 48 eight-digit, 24 five-digit and 24 name prompts. All decisions use no exact
receiver layer and need a paired 95% interval of the NLL difference below zero on WikiText-2 **and** on 8-digit passkeys.

| Set | Sources | Receiver | Tests |
|---|---|---|---|
| Qwen3 | 0.6B + 1.7B | 4B | two sources |
| Llama 3.2 | 1B | 3B | key length, text + cache |
| Qwen2.5 | 0.5B + 1.5B | 7B | two sources, key length |

1. **Two sources.** Do the caches of two smaller models carry more for the receiver than one cache of the same size?
   Qwen3: both at 32x against each at 16x. Qwen2.5: 16x of the 0.5B plus 28x of the 1.5B, which together are as large
   as 16x of the 1.5B. The combination reads 16 source layers, so the single caches are also read with 16 (`a16w`,
   `b16w`). GO only if the combination beats all four single readings.
2. **Key length.** GO if the predicted length (`_len`) beats the constant per head, for the largest single source at 16x.
   The true length (`_orc`) shows the most any prediction could give. Qwen3 normalizes keys, so it is left out.
3. **Llama.** The main result holds there if text + cache beats the text alone and the cache alone.

**Limits.** Two sources need two prefills of small models: about 0.6 of the receiver's compute for Qwen3 and 0.3 for
Qwen2.5 by parameter count, so a gain matters only where both caches already exist.

**Result, Qwen3 0.6B + 1.7B -> 4B (2026-12-24): NO-GO.** Table: `results/tables/28_two_sources_qwen3.txt`. Same total size, no exact layers:

| Cache | WikiText-2 loss recovered | 8 digits |
|---|---|---|
| 0.6B, 8 / 16 source layers read | 61% / 66% | 75% / 77% |
| 1.7B, 8 / 16 source layers read | 69% / 74% | 94% / 94% |
| both at 32x (8 layers each) | 70% | 92% |

- The combination beats the 0.6B cache but not the 1.7B cache, and it is worse than the 1.7B cache read with 16 layers on
  WikiText-2 (+0.015 [+0.011, +0.019]). The whole budget is better spent on the better model.
- Reading 16 source layers instead of 8 costs no storage and gives +5 points on WikiText-2 for both sources.
- A larger source helps (94% against 75% on 8 digits), but its own prefill is about 43% of the receiver's, against 15%.

**Result, Llama 3.2 1B -> 3B (2026-12-24): text + cache holds, key length GO.** Table: `results/tables/29_two_sources_llama.txt`. No exact layers:

| Cache | WikiText-2 loss recovered | 8 digits | 5 digits | names |
|---|---|---|---|---|
| text alone | -8% | 0% | 0% | 0% |
| 16x cache alone | 58% | 25% | 42% | 17% |
| text + 16x cache | 71% | 94% | 96% | 75% |
| the same, predicted key length | 74% | 96% | 100% | 71% |
| the same, true key length | 70% | 98% | 96% | 88% |
| text + another document's cache | -10% | 0% | 21% | 21% |

- Predicted length against one constant per head: WikiText-2 -0.007 [-0.012, -0.002], 8 digits -0.092 [-0.169, -0.031].
  A small gain. Exact match on names is not better (71% against 75%, 24 prompts), though their loss is lower.
- The true length is not an upper bound, as the plan assumed: on WikiText-2 it is no better than the constant. With an
  imperfect key direction, the true length is not the best one.
- The 1B model costs about 39% of the 3B model's prefill, so this pair tests generality and is not a cheap setting.

**Result, Qwen2.5 0.5B + 1.5B -> 7B (2026-12-24): two sources NO-GO, key length NO-GO.** Table: `results/tables/30_two_sources_qwen25.txt`.
No exact layers, bits per token in brackets:

| Cache | WikiText-2 loss recovered | 8 digits | 5 digits |
|---|---|---|---|
| 1.5B, 8 source layers (14336) | 67% | 25% | 79% |
| 1.5B, 16 source layers (14336) | 71% | 29% | 88% |
| 0.5B + 1.5B (14320) | 65% | 27% | 75% |
| 1.5B, predicted key length (14336) | 66% | 42% | 71% |
| 1.5B, true key length (14336) | 67% | 40% | 88% |

- Two sources lose to the 1.5B cache of the same size, also when it is read with 8 layers (+0.004 [+0.002, +0.006] on WikiText-2).
- The predicted length lowers the loss on 8 digits (-0.150 [-0.214, -0.092]) and leaves WikiText-2 unchanged (+0.001 [-0.002, +0.004]);
  the true length does not change WikiText-2 either. It therefore fails the rule, which asked for both. Exact match on 5 digits is lower (71%
  against 79%, 24 prompts) although the loss is not. It may still be worth using where exact recall matters.
- 16 source layers help here too: 71% against 67% of the WikiText-2 loss recovered, at no extra storage. This was not a pre-set test.

## 5. Page summaries with text + 16x cache (fixed before the first GPU run)

**Question.** Experiment 13 finds the relevant pages from summaries of the small model's cache and recomputes them exactly,
because the transferred cache could not be read. Text + cache can be read. Does it replace most of that recomputation?

**Method.** Experiment 19, T = 8192, both Qwen pairs. Two 32-token summaries per 64-token page (means of the 16x codes) are
mapped to receiver keys and scored against the question. Main arms:
- `rc@25%`: the best 25% of the pages recomputed exactly (experiment 13, the baseline);
- `J@25%`: the same pages from text + cache, no recompute; `J4@25%` / `J3@25%` with the first 4 or 3 layers run on them;
- `J+r4@25%`: the 4 best of these pages recomputed, the others from text + cache;
- `J+r4`: the 4 best pages recomputed, **all** others from text + cache.
Controls: text alone on the same pages, cache alone, only the 4 best pages, all pages from text + cache, 12.5% instead of 25%.

**Prompts.** 33 WikiText-2, 48 eight-digit, 24 five-digit, and 48 new ones with four vaults and passkeys, one asked for.

**Two changes against experiment 13.** No arm uses anything from a full prefill, and pages for WikiText-2 are chosen by the
end of the prompt, not by the first tokens of the scored continuation. Numbers are therefore not directly comparable.

**Time.** Wall clock from stored bits and token ids on the GPU to the logits of the first answer token, for every arm
including the full prefill. The small model's prefill and encoding are timed separately.

**Decisions**, both against `rc@25%`:
- A, better quality: GO if `J+r4` has a lower WikiText-2 loss (95% interval below zero), at most 0.10 more NLL on 8-digit and
  on four-vault prompts (upper bound), and is not slower.
- B, faster: GO if `J+r4@25%` takes at most 70% of the time, with at most 0.02 more NLL on WikiText-2 and 0.10 on the two
  passkey sets (upper bounds).

**Result, Qwen3 0.6B -> 4B (2026-12-24): A NO-GO, B NO-GO.** Table: `results/tables/31_pages_text_cache_qwen3.txt`. T = 8192:

| Arm | Time to first token | WikiText-2 loss recovered | 8 digits | four vaults |
|---|---|---|---|---|
| full prefill | 2099 ms | 100% | 100% | 100% |
| best 4 pages recomputed | 172 ms (8%) | 41% | 81% | 42% |
| `J+r4@12.5%` | 226 ms (11%) | 64% | 98% | 92% |
| `J+r4@25%` | 296 ms (14%) | 68% | 98% | 96% |
| **best 12.5% recomputed** | **306 ms (15%)** | **79%** | **100%** | **96%** |
| **best 25% recomputed** | **514 ms (25%)** | **92%** | **100%** | **100%** |
| all pages from text + cache | 640 ms (30%) | 58% | 69% | 96% |
| `J+r4`, all pages | 736 ms (35%) | 69% | 96% | 98% |

- Recomputing the chosen pages is better than reading them from text + cache at equal time: 12.5% recomputed beats `J+r4@25%` on every set
  or ties, for about the same milliseconds.
- Text + cache for all pages is slower than recomputing the best quarter, and worse. Its measured time is 30% of a full prefill, without
  the small model, whose prefill and encoding add 688 ms (33%). The compute shares in sections 1-4 (15% for this pair) are operation
  counts and **understate the time** of this implementation.
- What the small model's cache does well is finding the pages: the needed page is among the best 16 of 125 in 100% (one passkey) and
  96% (four vaults) of prompts. With and without the text the summaries choose equally well.
- Text + cache does add to a very small recompute budget: `J+r4@12.5%` against the 4 pages alone, 98% against 81% and 92% against 42%, for 54 ms.
  Whether 6 to 8 recomputed pages would do the same in that time was not tested.
- Page choice depends on the question, so recomputation is repeated for every question; text + cache for all pages is not.

**Result, Qwen2.5 1.5B -> 7B (2026-12-24): A NO-GO, B NO-GO.** Table: `results/tables/32_pages_text_cache_qwen25.txt`. T = 8192:

| Arm | Time to first token | WikiText-2 loss recovered | 8 digits | four vaults |
|---|---|---|---|---|
| full prefill | 2615 ms | 100% | 100% | 100% |
| `J3@25%` (3 layers run on the chosen pages) | 319 ms (12%) | 65% | 73% | 77% |
| `J+r4@25%` | 326 ms (12%) | 70% | 58% | 27% |
| all pages from text + cache | 420 ms (16%) | 64% | 12% | 8% |
| best 12.5% recomputed | 455 ms (17%) | 75% | 94% | 56% |
| `J+r4`, all pages | 552 ms (21%) | 75% | 60% | 27% |
| **best 25% recomputed** | **746 ms (29%)** | **87%** | **98%** | **88%** |

- Same conclusion as on Qwen3. The combination is faster here, but clearly worse on exact recall.
- Text + cache without exact layers does not hold up at 8192 tokens on this pair: 12% on 8 digits, against 25% at 4096.
- Finding the page is harder here with four similar facts: the needed page is among the best 16 in 56-58% and the best 31 in 88% of prompts, and
  recompute accuracy equals those shares. The mapping of the summaries with or without the text makes no clear difference.
- Not a pre-set comparison: `J3@25%` gets 77% on four vaults in 319 ms, against 56% in 455 ms for recomputing half as many pages.
  Reading more pages approximately can beat reading fewer exactly when the page choice is uncertain. Needs its own test.
- The small model's prefill and encoding take 788 ms (30%), not included above.

## 6. New ideas, screened in this order (fixed before the first GPU run)

Experiment 20, Qwen3 0.6B -> 4B, T = 4096, 48 eight-digit prompts, 48 WikiText-2 documents (up to 24 per domain in the third).
One pair, short tests: a GO means "worth a full test", not a result. Novelty from abstracts and passages (searched 2026-12-24).

| Order | Idea | What it saves | Novelty |
|---|---|---|---|
| 1 | **Depth-parallel prefill.** Predict the state entering the middle layer from the small cache and the text, then run the lower and upper layers at the same time on two devices (or four quarters on four) | waiting time | nothing similar found |
| 2 | **Difference storage.** Keep the big model's own cache as its difference from what the small model's stored cache predicts | storage, when both caches are kept | not found; DCKV (2610.36950) conditions a trained codec on the prompt text only and saves 4-6% that way |
| 3 | **Prompt-adaptive map.** The first n tokens can be computed exactly because attention is causal; use them to correct the map for this prompt | quality on code and other languages at n/T of a prefill | not found; KVCOMM (2510.12872) and KVCMAS (2609.34060) correct caches online between agents of one model |
| 4 | **Chunk caches with a linear correction**, no model pass | prefill of reused documents | crowded area (CacheBlend, SurroKV 2612.32638, CacheRepair 2609.35139); an offline ridge map was not found |

**Decisions** (paired 95% intervals of the NLL difference):
1. GO if `dp2` beats `a16.18` on WikiText-2 and on 8 digits. Both take about half a prefill plus the small model; `a16.18` computes the lower
   half and maps the rest on one device. Separately, `dp4` against a computed first quarter plus the map (`low9+J`).
2. GO if the difference at 64x and 128x is not worse than the cache alone at 32x and 64x (at most +0.005 on WikiText-2 and +0.05 on
   8 digits), beats the difference from the text at 64x and 128x, and beats the map without any stored difference at 64x.
3. GO if, with n = 1024, the corrected map beats the uncorrected one and a mean shift on Python code and on German, and is
   not worse on WikiText-2 (+0.005).
4. GO if the correction beats uncorrected chunks, closes at least half of the gap to the exact cache on WikiText-2, and is not worse than
   recomputing the first 64 tokens of every chunk (+0.005).

**Limits.** Idea 1 is judged on quality at an assumed latency; the layers are not run on two devices here. Ideas 2 to 4 are not timed. The first
page and the last two pages are exact in every arm. For idea 2 the small cache is about as large as the big one at 21x and counts
as free only because it is kept anyway.

**Result 1, depth-parallel prefill (2026-12-24, table 33): NO-GO for two and for four devices.**

| Arm (T = 4096) | WikiText-2 | 8 digits |
|---|---|---|
| text + 16x cache | 61% | 75% |
| lower 18 layers exact, upper from text + cache | 69% | 92% |
| lower 18 layers exact, upper mapped from the middle state too (`a16.18`) | 78% | 98% |
| `dp2`, upper 18 layers run from the predicted middle state | 99% | 88% |
| `dp4`, three predicted states | 103% | 85% |
| `dp2g`, predicted state rescaled | 107% | 31% |

`dp2` beats `a16.18` on WikiText-2 (-0.070 [-0.088, -0.053]) and loses on 8 digits (+0.128 [+0.036, +0.240]).
**The WikiText-2 numbers of this test must not be read as recovered information.** `dp2g` is better than the exact cache
(-0.024 [-0.045, -0.004]), which no reconstruction can be. The calibration text is the WikiText-2 training split (no overlap with the test
split), so the map may pull the model towards WikiText-2 style.

**Control of result 1 (`depthctl`, fixed before the run; it does not change the decision).** Same maps, 24 documents each of WikiText-2, Python code and German.
- `dp2` carries information about the document if it beats `dp2 wrong` (state predicted for another document) on every text.
- It carries over if it beats `a16.18` on code and on German.
- "Better than exact" is an effect of the calibration text if `dp2g` is below exact on WikiText-2 but not on code or German.

**Control, result (2026-12-24, table 37): the WikiText-2 score of `dp2` is partly style.** Share of the loss recovered (24 documents per text):

| Arm | WikiText-2 | code | German | 8 digits |
|---|---|---|---|---|
| `a16.18` | 76% | 62% | 35% | 98% |
| `dp2` | 96% | 59% | 5% | 88% |
| `dp2`, state of another document | 55% | 35% | 2% | 0% |

`dp2` beats the wrong document on WikiText-2 (-0.122 [-0.186, -0.066]) but not clearly on code or German, and it does not beat `a16.18` on either. More than half
of its WikiText-2 score comes without the right document. With 24 documents `dp2g` is no longer clearly better than exact (-0.014 [-0.040, +0.014]).

**Result 2, difference storage: first attempt failed** (GPU out of memory in the check, before any score: 24 decoded caches were kept on the GPU).
They are now kept in main memory; scores of a tiny model on CPU are identical before and after.

**Result 2, difference storage (rerun, 2026-12-24, table 35): GO, all five conditions.** WikiText-2 loss recovered / 8 digits, 48 each:

| Stored for the big model | bits per token | cache alone | difference from text | difference from text + small cache |
|---|---|---|---|---|
| 16x | 73,728 | 82% / 100% | | |
| 32x | 36,864 | 73% / 100% | 83% / 100% | 92% / 100% |
| 64x | 18,432 | 47% / 96% | 72% / 100% | 88% / 100% |
| 128x | 9,216 | 3% / 65% | 55% / 92% | 84% / 98% |
| 256x | 4,608 | | | 80% / 92% |
| nothing | 0 | | | 69% / 79% |

- The small cache itself takes 57,344 bits per token. With it counted, 128x takes 66,560 bits in total (84% / 98%), against 73,728 for the big cache alone at 16x (82% / 100%).
  So the gain is large only when the small cache is kept anyway.
- Not pre-set: the difference from the text alone needs no small cache and about halves the bits at equal quality (32x against 16x, 64x against 32x).

**Result 3, prompt-adaptive map (2026-12-24, table 34): NO-GO.** Share of the loss recovered (24 documents per text), exact match on 48 prompts:

| Arm (T = 4096) | WikiText-2 | Python code | German | 8 digits in code |
|---|---|---|---|---|
| `J`, text + 16x cache | 65% | 17% | -37% | 77% |
| `P512`, first 512 tokens exact, map unchanged | 68% | 34% | -5% | 85% |
| `M512`, mean corrected | 69% | 33% | 49% | 73% |
| `A512`, map corrected | 70% | 45% | 54% | 90% |
| `P1024` | 71% | 42% | 17% | 85% |
| `M1024` | 72% | 36% | 57% | 77% |
| `A1024` | 73% | 47% | 63% | 88% |

- Missed: `A1024` against `P1024` on code (-0.014 [-0.034, +0.002]) and against `M1024` on German (-0.009 [-0.019, +0.001]). The other three conditions hold.
- Not pre-set: with n = 512 the corrected map beats both alternatives on code and on German. To be confirmed on another pair before it counts.
- **The larger finding is about the main method: a map fitted on WikiText-2 does not carry over.** Text + cache recovers 17% on code, and on German it is worse
  than dropping the pages. Passkeys survive the change of text (77%). All earlier WikiText-2 results used a map fitted on WikiText-2 (training split).
  The obvious remedy, untested: calibrate on mixed text (prose, code, other languages), which costs nothing at run time.

**Result 4, chunk caches (2026-12-24, table 36): GO, all three conditions.** Share of the loss recovered on WikiText-2 / 8 digits, chunks of 512 tokens:
uncorrected 53% / 98%, mean shift per position 86% / 100%, ridge map 83% / 100%, first 64 tokens of each chunk recomputed 80% / 100%, ridge map and recomputing 89% / 100%.
- The ridge map closes 64% of the gap and beats recomputing (-0.011 [-0.021, -0.001]), without running the model.
- It is not better than a fixed shift per position in the chunk (+0.009 [-0.001, +0.019]), which is a small table that does not look at the content. The simpler method should be the one tested further.
- Passkeys do not separate the methods, uncorrected chunks already reach 98%.

**Limit of results 2 and 4.** Fitted and scored on WikiText-2. Result 3 shows that such maps can fail on other text, and the control of result 1 is still running,
so neither counts as established before a test on code and German.

**Considered and dropped, already published:** mixing the logits of a small model that reads the document with those of a large one that does not (PAIR, 2610.16003);
a ridge map between versions of a model (compared in 2611.14051); reusing repeated text inside a prompt (ContextPilot, 2511.03475).

## 7. Three more ideas (fixed before the first GPU run, 2026-12-24)

Experiment 21, Qwen3 0.6B and 4B, T = 4096. Because of results 1 and 3 above, the maps are fitted on two thirds WikiText-2 and one third Python code, and scored on
24 held-out documents of each, plus 24 eight-digit prompts. One pair, screening only. Order: `ctx`, `draft`, `part`.

| Idea | What it saves | Closest published work (abstracts, searched 2026-12-24) |
|---|---|---|
| **`ctx`** The small model reads the assembled prompt; the change that context makes to its cache is mapped to the change of the large model's chunk caches | large model's prefill of reused documents | CacheClip 2510.10129 uses a small model to choose tokens to recompute; CacheRepair 2609.35139 trains a repair network; this use not found |
| **`draft`** The large model's cache is mapped down to an off-the-shelf draft model, which never reads the document. Output stays exact, drafts are verified | draft model's prefill | KV-Lingo 2609.32610 maps large to small, not for drafting; H-Spec 2609.24197 trains a drafter that reads the target's cache; the combination not found |
| **`part`** Run the first layers, predict the rest, store only the quantized difference | storage of a cache | PrismCache 2612.18227 predicts layer from layer; KVPR 2411.17089 mixes recomputing and loading; conditioning the stored difference on recomputed layers not found |

**Decisions** (paired 95% intervals):
- `ctx`: GO if it beats the fixed shift per position, recomputing the first 160 tokens of every chunk (31% of the large model's prefill, against about 33% for the small model's), and the change of another document, on WikiText-2 and on code.
- `draft`: GO if the mapped cache with its last 128 tokens read by the draft model keeps at least 95% of the tokens per pass of the draft model's own cache (mean over five sets),
  beats a draft model that reads only the last 512 tokens on CNN/DailyMail, SQuAD and 8 digits, and encoding plus mapping takes at most half of the draft model's prefill (measured).
- `part`: GO if with 9 of 36 layers recomputed, 6,912 stored bits per token are not worse than 36,864 bits of the difference from the text alone (at most +0.005 on both texts, +0.05 on 8 digits),
  and beat both no storage and the text difference at 128x on both texts.

**Checked on CPU with small models:** identical small and large models recover 98% with `ctx`; `part` returns to the exact cache at a high rate; the draft model's own cache reaches the maximum.

**Same conditions as the earlier runs:** Colab L4 only, T = 4096, bf16 and 300 calibration sequences, as in experiment 20. The analysis gives no decision for a run on another GPU, length or
calibration size. The calibration text differs from experiment 20 (code is mixed in), so percentages are not compared across the two; every baseline is rerun on the same documents instead.

**Result of `ctx`: NO-GO** (L4, 24 documents each; share of the loss recovered on WikiText-2 / code).

| Correction of the chunk caches | WikiText-2 | Code |
|---|---|---|
| none | 54% | 51% |
| fixed shift per position (no small model) | 82% | 93% |
| `ctx`, small model's change | 86% | 86% |
| `ctx`, change of another document | 82% | 83% |
| first 160 tokens of every chunk recomputed (31%) | 85% | 93% |
| fixed shift + first 64 tokens recomputed (12.5%) | 90% | 97% |

The small model's change carries almost no document-specific information (not separable from another document's), and on code the fixed shift is better (+0.019 [+0.010, +0.028]).
Not a pre-set comparison: the fixed shift with 64 tokens recomputed beats recomputing 160 on WikiText-2 (-0.014 [-0.025, -0.005]) and on code (-0.010 [-0.016, -0.004]).
The fixed shift is thus no longer a WikiText-only result, but code was in its calibration text. 8-digit prompts are at 100% with no correction and do not separate the arms.

**Result of `draft`: NO-GO, narrowly** (L4, 24 prompts per set; accepted tokens per pass of the large model, drafts of 4, maximum 5).

| Draft model's cache | WikiText-2 | CNN/DailyMail | SQuAD | 8 digits | Code |
|---|---|---|---|---|---|
| own, reads everything | 2.62 | 2.72 | 3.08 | 5.00 | 3.42 |
| mapped from the large model, last 128 tokens read (`J+r`) | 2.54 | 2.64 | 3.10 | 5.00 | 3.24 |
| last 512 tokens only | 2.49 | 1.95 | 1.90 | 1.16 | 3.23 |
| mapped from another document, last 128 tokens read | 2.26 | 1.99 | 1.82 | 3.75 | 2.75 |

`J+r` keeps 98% of the own cache's tokens per pass (pass) and beats the 512-token window where the answer is in the document (+1.91 [+1.57, +2.25], pass).
Encoding and mapping take 100.7 ms against 196.3 ms for the draft model's prefill: 51%, over the limit of 50% (fail). This time does not include reading the last 128 tokens, so `J+r` costs more than that.
On WikiText-2 and code the 512-token window (46 ms) is about as good, so the gain is limited to prompts where the answer is far back. The saving is under 100 ms, beside 910 ms for the large model's prefill.
Tokens per pass come from comparing greedy drafts with the large model's own output; no speculative decoder was timed end to end.

**Result of `part`: NO-GO** (L4, 24 documents each; share of the loss recovered on WikiText-2 / code, exact match on 8 digits).

| Restored from | Stored bits per token | WikiText-2 | Code | 8 digits |
|---|---|---|---|---|
| text and stored difference, 32x | 36,864 | 79% | 86% | 100% |
| text and stored difference, 128x | 9,216 | 48% | 44% | 88% |
| 9 of 36 layers, nothing stored | 0 | 51% | 37% | 100% |
| 9 layers and stored difference, 64x | 13,824 | 81% | 83% | 100% |
| **9 layers and stored difference, 128x (pre-set)** | 6,912 | 74% | 74% | 100% |
| 9 layers and stored difference, 512x | 1,728 | 66% | 60% | 92% |

At 6,912 bits it is worse than the text difference at 36,864 bits (+0.016 [+0.007, +0.024] on WikiText-2, +0.032 [+0.020, +0.045] on code; limit +0.005). It beats no storage and the text difference at 128x.
Not pre-set: 13,824 bits are about level with 36,864 (-0.004 [-0.011, +0.002]; +0.006 [-0.001, +0.014]), and 1,728 bits beat 9,216 on both texts (-0.053, -0.042).
So 9 recomputed layers, about a quarter of the prefill, reduce storage about 2.7x at similar quality, not 5.3x.

**Dropped, already published:** repairing a cache after an edit (2612.38268, 2609.17983, 2609.33759, 2407.03157) and storing a few middle states to replay later (AnchorKV 2611.00117).

## 8. Confirmation of the chunk-cache lead (fixed before the first GPU run, 2026-12-24)

Experiment 22. The lead comes from a comparison in experiment 21 that was not pre-set: a fixed table (mean change per layer and position in the chunk) plus recomputing the
first 64 of every 512 tokens beat recomputing the first 160. L4 only, T = 4096, bf16, 300 calibration sequences (200 WikiText-2, 100 Python code), Qwen3-4B and Qwen2.5-7B.

- **Text, 24 documents each, none used before with this method:** WikiText-2 validation, other Python files, German books (no German in the calibration text).
- **Recall, 32 prompts each, eight digits, four vaults per prompt:** `split` names the vault at the end of a chunk and gives the code at the start of the next; `far` gives the code
  200 to 350 tokens into the next chunk as "Its passkey is", out of reach of every method that recomputes the start of a chunk.

**The literature search before this run changed the test.** SurroKV (2612.32638) encodes every chunk behind a fixed unrelated text and drops that text: no training, no online cost, and it is
combined with recomputing first tokens. It targets the same mean effect as the table. AgentKVShift (2607.21604) estimates one shift per chunk from the recomputed tokens. A table indexed by
position and fitted offline was not found (abstracts, and passages of these two), but it only matters if it beats them. Both are rebuilt in a simple form, as is CacheBlend's selection (2405.16444).

**Decision for `tab+re64`** (paired 95% intervals; GO only if all hold on both models):
1. not worse than recomputing the first 160 tokens on every text (at most +0.005);
2. better than `re64`, `sel64` (CacheBlend's choice) and `shift64` (AgentKVShift) on every text, all with the same number of recomputed tokens;
3. better than `sur+re64` (SurroKV) over all texts together, and not worse on any (at most +0.005);
4. exact match at most 5 points below `re160` on each recall test that can separate methods (exact cache at least 80%, uncorrected chunks at least 10 points lower); at least one test must qualify;
5. table and 64 tokens take less measured time than 160 tokens.

**Second question, decided separately:** `surT+re64`, a table fitted on what the surrogate context leaves over. GO if it beats `sur+re64` on every text and both models.

**Limits known now:** the chunks are consecutive parts of one document, not passages from different documents; the published methods are simple rebuilds, not the authors' systems.

### Result, first model: Qwen3-4B (L4, 22.7 minutes), `results/tables/41_chunk_confirmation.txt`

| share of the loss recovered | WikiText | code | German | exact match `split` | exact match `far` |
|---|---|---|---|---|---|
| exact cache | 100% | 100% | 100% | 100% | 88% |
| uncorrected chunks | 52% | 73% | 38% | 6% | 25% |
| first 64 recomputed | 78% | 94% | 100% | 56% | 28% |
| first 160 recomputed | 86% | 96% | 101% | 69% | 38% |
| **table and first 64** | 88% | 97% | 104% | 72% | 38% |
| surrogate and first 64 | 77% | 84% | 28% | 78% | 31% |
| table on the surrogate and first 64 | 93% | 91% | 55% | 78% | 41% |

- **`tab+re64`: 4 of 5 rules pass, so the overall decision is NO-GO whatever the second model gives.** Rule 2 fails on one of nine comparisons: against `sel64` on German, -0.006 [-0.011, +0.001].
  Recomputing 64 tokens already recovers all of the loss there, so that text cannot separate the methods well. The rule stays as written.
- Time: table and 64 tokens 226 ms, 160 tokens 344 ms, full prefill 952 ms.
- **Second question: passes on this model** (`surT+re64` beats `sur+re64` on every text), but not on the second one below. It is worse than `tab+re64` on code and German.
- **No chunk method is safe for recall.** With an exact cache the model finds 100% and 88% of the codes; the best chunk method finds 78% and 41%.
- **Limits of the SurroKV comparison.** The surrogate is one 512-token English WikiText passage, in line with the paper's advice (fluent prose, 512 to 1024 tokens), but the table was fitted on prose and code.
  The paper picks the tokens to recompute by the query's attention; here the first 64 of every chunk are recomputed. The recall numbers therefore do not describe the published system.

### Result, second model: Qwen2.5-7B (L4, 27.7 minutes)

| share of the loss recovered | WikiText | code | German | exact match `split` | exact match `far` |
|---|---|---|---|---|---|
| exact cache | 100% | 100% | 100% | 97% | 84% |
| uncorrected chunks | 72% | 80% | 53% | 3% | 28% |
| first 64 recomputed | 90% | 92% | 89% | 62% | 47% |
| first 160 recomputed | 95% | 95% | 94% | 75% | 59% |
| **table and first 64** | 91% | 93% | 91% | 62% | 62% |
| surrogate and first 64 | 92% | 92% | 83% | 72% | 72% |
| table on the surrogate and first 64 | 91% | 92% | 85% | 69% | 72% |

### Decision: NO-GO on both questions

- **`tab+re64` passes only rule 5 (time) here.** Over all texts it gains nothing over `re64` alone (-0.001 [-0.003, +0.001]) and is worse than `re160` (+0.007 [+0.004, +0.010]).
- **`surT+re64` does not beat `sur+re64`** (-0.000 [-0.002, +0.001] over all texts). The gain seen on Qwen3-4B is specific to that model; the reason was not tested.
- **On both models** the table alone, with nothing recomputed, beats uncorrected chunks on every text, but it makes the correct code less likely when the answer sits at a chunk border
  (`split` answer NLL 0.58 to 1.01 and 0.56 to 1.36). It is not safe without recomputing.
- The lead of experiment 21 is closed: it held on the model family where it was found and not on the other.
