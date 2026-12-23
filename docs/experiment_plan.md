# Experiment plan (as of 2026-12-23)

Main idea: the receiver already has the prompt text, so a shared cache should carry only what it is missing.
Best result so far (experiment 15, Qwen3 0.6B -> 4B, T = 4096): text + 16x cache recovers 100% of 5-digit
passkeys, 75% of 8-digit passkeys and 57% of the WikiText-2 loss, with no receiver layer run exactly.

| # | Test | Status |
|---|---|---|
| 1 | Cross-model drafting with verification | planned, specified below |
| 2 | Experiment 15 on a receiver without key normalization (Qwen2.5 1.5B -> 7B) | code ready, waiting for an L4 |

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

**Stage B: is it faster? (only if A passes)**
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
