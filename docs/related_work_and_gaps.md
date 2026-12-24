# KV-cache gap map (as of 2026-12-08)

Status: "taken" = published work covers it; "possibly open" = nothing found in the papers checked, not proven new.

## A. Compression of one model's cache (from the earlier five-paper read)
| Idea | Status | Closest work |
|---|---|---|
| Calibrated PCA + bit allocation + entropy coding | taken | KVTC 2511.01815 |
| Attention-aware bit allocation | taken | AATC 2608.14191 |
| Attention-optimal non-orthogonal transform + VQ | taken | NOVA-KV 2608.04074 |
| Query-covariance rotations | taken | OSCAR 2605.17757 |
| RoPE-frequency-block allocation | taken | Block-GTQ 2606.24033, A2ATS |
| End-to-end learned storage codec | taken (hybrid model only) | DCKV 2610.36950 |
| A1: attention-aware storage coding of prefix caches on dense models | possibly open | KVTC (MSE) + AATC future work |
| A2: token-id / neighbour prediction for fixed-width live caches | possibly open, needs check | DCKV (storage only), AQUA-KV, TempoKV |
| A3: joint K/V live-cache quantization | possibly open | NOVA-KV future work |

## B. Between layers
| Idea | Status | Closest work |
|---|---|---|
| Share KV across layers (architecture) | taken | CLA, Gemma cross-layer sharing |
| Merge/share KV of adjacent layers post hoc | taken | MiniCache, KVSharer, systematic study 2410.14442 |
| Cross-layer shared SVD basis | taken | xKV 2503.18893 |
| Predict a layer from the previous one, store residual | taken | AQUA-KV, DepthWeave-KV, EchoKV |
| Cross-layer concatenated PCA for storage | taken | KVTC |

## C. Between heads
| Idea | Status | Closest work |
|---|---|---|
| Procrustes-align heads, then merge (MHA->GQA) | taken | Align-before-merge 2412.20677 |
| Merge KV heads into a latent (GQA->MLA) | taken | TransMLA, MHA2MLA |
| Heads share a subspace up to rotation | taken (observation) | KVTC Sec. 2 |

## D. Between models
| Idea | Status | Closest work |
|---|---|---|
| Reuse cache across fine-tuned variants (same architecture) | taken | DroidSpeak, KVComm, activated-LoRA reuse, ICaRus |
| Learned neural projector/fuser between models | taken | C2C 2510.03215 |
| Learned shared latent space for several models | taken (trained adapters, communication) | LatentAlign 2601.06123 |
| Closed-form ridge map within a family (matched KV) | taken | Heo et al. 2608.03893 |
| Attention-calibrated compact mapper | taken | CacheBridge 2609.00891 |
| Selective recomputation after mapping | taken | RaReCache 2610.11358 |
| Heterogeneous / cross-family translation | taken (learned) | Universal reuse layer 2608.30963, Mixture-of-Translators 2607.28979 |
| D1: one compressed cache in a closed-form family-shared basis, decoded by any member | possibly open | combines KVTC + Heo et al.; LatentAlign is trained and not a codec |
| D2: closed-form transfer between mismatched head sizes | possibly open | Heo et al. limitation (3); learned methods cover it |
| D3: transfer quality when the source cache is already compressed | possibly open | not seen in any paper checked |

Note (own derivation, unverified by literature): for an unconstrained linear map, weighting output
dimensions by a query metric does not change the least-squares solution. Attention-aware objectives
only change a linear mapper through token weighting, rank/size constraints or nonlinearity.

## Novelty check for D1 (2026-12-09)
Tested: one quantized cache in a closed-form shared basis (reduced-rank regression), decoded by
Qwen3-0.6B and Qwen3-1.7B. Closest work found, none doing this combination:
- ICaRus 2603.13281: several models share one identical cache, but by fine-tuning decoders of one base model; no compression.
- CacheBridge 2609.00891: compact per-head ridge maps + attention-readout calibration of value maps; transfers a full cache, no stored compressed latent.
- Heo et al. 2608.03893: closed-form ridge transfer, uncompressed.
- LatentAlign 2601.06123: trained shared latent for communication, not a storage codec.
- C2KV 2607.17715: trained compressed, composable cache for one model (non-prefix reuse).
- KVTC 2511.01815: transform coding for one model.
Status: not found in the literature checked; components are known (RRR, transform coding, ridge transfer).

## Careful related-work search for D1 (2026-12-09, second pass)
New neighbours found:
- BellowsKV 2610.35023: training-free, maps hidden states of n adjacent layers of ONE model to one shared
  latent; each layer reads K/V through its own projection; the latent is quantized (better than reducing
  its dimension at equal memory). Closest structural precedent: "one latent, many readers", but across
  layers of one model, not across models.
- PReCache 2609.34054: multi-LoRA agents on one base model share the base cache plus small low-rank
  per-agent caches. Same base model.
- Orthogonal BackFill 2604.13349: compressed KV relay between agents (eviction + low-rank residual), same model.
- Unified AI Gateway 2609.06940: position paper; lists integrating KV reuse, compression and cross-model
  mapping as an open systems challenge.
- KVShot 2604.26412: speculative-decoding drafter reads the target's KV cache (trained projections).
- MentorPulse 2608.20927: cross-model latent guidance via gated cross-attention (trained).
Conclusion: still no paper storing one compressed cache that different-sized models decode training-free.
Position as the cross-model analogue of BellowsKV / KVTC, built on Heo et al.'s linear transfer.

## Update 2026-12-23: what changed and what is still open
Based on abstracts and selected passages, not full readings. "Open" = not found in the searches, not proven new.

| Claim or idea | Status | Closest work |
|---|---|---|
| Shared low-rank basis with one decoder per model | mostly taken (same architecture, one fixed pair) | Semantic Cache Distillation 2606.07684 |
| One quantized cache read by several model sizes, no training (D1) | open but narrow | KVTC + Heo et al. |
| Receiver's text or first layers + another model's compressed cache, closed form | open; parts exist | RidgeFill 2611.09709 (own layers only); 2611.12062 (token identity in trained maps) |
| Predicting keys before the receiver's normalization | taken | KV-Lingo 2609.32610 |
| Closed-form maps fail at exact retrieval | taken | KV-Lingo 2609.32610 |
| Keys matter more than values | taken for one model | RidgeFill 2611.09709; 2610.22016 |
| Drafting from an approximate cache, checked against the exact one | taken for one model | VeriCache 2605.17613, Callo 2611.18459; RebaseKV 2611.35764 (no rejection) |
| The same, drafting from another model's cache | open but narrow | as above |
| Storing only what the prompt text does not predict | open | Wyner-Ziv bounds 2605.25085 (theory, not checked closely) |
| Two small models' caches for the same text, combined for a larger receiver | open | 2610.22026 (several agents, different texts) |
| Recomputing strongly attended tokens during generation | crowded | RidgeFill (appendix), ProphetKV 2602.02579 |

## Update 2026-12-24: ideas checked before experiment 20
Same caveat: abstracts and selected passages only.

| Idea | Status | Closest work |
|---|---|---|
| Lower and upper layers of a prefill at the same time, from a predicted middle state | open | none found; Speculative Pipeline Decoding 2605.30852 does it for tokens, not for depth |
| A large model's cache stored as its difference from a small model's cache | open | DCKV 2610.36950 (text only, trained codec), KVTC 2511.01815, EmbedKV 2612.30841 (32x and more for one model) |
| Correcting a cross-model map with the exactly computed start of the prompt | open | KVCOMM 2510.12872, KVCMAS 2609.34060 (one model, between agents) |
| Offline ridge map from chunk caches computed alone to caches in context | open, crowded area | CacheRepair 2609.35139 (learned), SurroKV 2612.32638, CacheBlend |
| Small model reads the document, large model does not, logits mixed | taken | PAIR 2610.16003 |
| Ridge map between versions of one model | taken | compared in 2611.14051 |
| Repeated text inside a prompt | taken | ContextPilot 2511.03475 |
