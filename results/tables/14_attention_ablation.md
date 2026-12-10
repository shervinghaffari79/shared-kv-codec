# Attention-weighted shared-cache ablation

NVIDIA L4, bf16, rank 256, 16× packed payload. All four arms use the same prompts,
byte budget, quantizer family, and top-eight source-layer selections. There is no
selective recompute. Exact is each model's own uncompressed cache.

Negative contrasts favor weighting. Intervals are pointwise 95% paired percentile
bootstrap intervals from 10,000 prefix resamples. WikiText-2 pools tokens before
exponentiating NLL for perplexity. CNN/DailyMail averages per-summary token NLL.
The intervals describe variation across the scored prompts. They do not measure
run-to-run variation or account for dependence among contiguous WikiText-2 chunks.

## Qwen3 0.6B → 4B

![Paired NLL contrasts](../figures/attention_qwen_0.6b_4b_l4.png)

### Qwen3-0.6B, WikiText-2

| Unweighted | Basis only | Bits only | Both | Exact |
|---:|---:|---:|---:|---:|
| 19.6571 | 19.8186 | 19.6480 | 19.8141 | 19.2436 |

| Contrast | Δ NLL | 95% interval |
|---|---:|---:|
| Basis only vs unweighted | +0.0082 | [+0.0019, +0.0145] |
| Bits only vs unweighted | -0.0005 | [-0.0021, +0.0012] |
| Both vs unweighted | +0.0080 | [+0.0026, +0.0137] |
| Basis main effect | +0.0083 | [+0.0026, +0.0142] |
| Bit-allocation main effect | -0.0003 | [-0.0016, +0.0008] |
| Interaction | +0.0002 | [-0.0021, +0.0027] |

### Qwen3-4B, WikiText-2

| Unweighted | Basis only | Bits only | Both | Exact |
|---:|---:|---:|---:|---:|
| 16.6714 | 16.6531 | 16.6897 | 16.6721 | 12.4298 |

| Contrast | Δ NLL | 95% interval |
|---|---:|---:|
| Basis only vs unweighted | -0.0011 | [-0.0067, +0.0050] |
| Bits only vs unweighted | +0.0011 | [-0.0006, +0.0029] |
| Both vs unweighted | +0.0000 | [-0.0053, +0.0058] |
| Basis main effect | -0.0011 | [-0.0064, +0.0047] |
| Bit-allocation main effect | +0.0011 | [-0.0002, +0.0025] |
| Interaction | +0.0000 | [-0.0027, +0.0028] |

### Qwen3-0.6B, CNN/DailyMail

| Unweighted | Basis only | Bits only | Both | Exact |
|---:|---:|---:|---:|---:|
| 2.3896 | 2.3745 | 2.3880 | 2.3744 | 2.3338 |

| Contrast | Δ NLL | 95% interval |
|---|---:|---:|
| Basis only vs unweighted | -0.0152 | [-0.0228, -0.0074] |
| Bits only vs unweighted | -0.0016 | [-0.0031, -0.0001] |
| Both vs unweighted | -0.0152 | [-0.0230, -0.0075] |
| Basis main effect | -0.0144 | [-0.0221, -0.0067] |
| Bit-allocation main effect | -0.0008 | [-0.0020, +0.0003] |
| Interaction | +0.0015 | [-0.0005, +0.0036] |

### Qwen3-4B, CNN/DailyMail

| Unweighted | Basis only | Bits only | Both | Exact |
|---:|---:|---:|---:|---:|
| 3.2494 | 3.2784 | 3.2504 | 3.2816 | 2.4401 |

| Contrast | Δ NLL | 95% interval |
|---|---:|---:|
| Basis only vs unweighted | +0.0290 | [+0.0186, +0.0407] |
| Bits only vs unweighted | +0.0010 | [-0.0012, +0.0034] |
| Both vs unweighted | +0.0322 | [+0.0212, +0.0452] |
| Basis main effect | +0.0301 | [+0.0198, +0.0422] |
| Bit-allocation main effect | +0.0021 | [+0.0004, +0.0040] |
| Interaction | +0.0022 | [-0.0011, +0.0054] |

## Qwen3 4B → 1.7B

![Paired NLL contrasts](../figures/attention_qwen_4b_1.7b_l4.png)

### Qwen3-4B, WikiText-2

| Unweighted | Basis only | Bits only | Both | Exact |
|---:|---:|---:|---:|---:|
| 13.2093 | 13.2314 | 13.1746 | 13.2233 | 12.4298 |

| Contrast | Δ NLL | 95% interval |
|---|---:|---:|
| Basis only vs unweighted | +0.0017 | [-0.0056, +0.0089] |
| Bits only vs unweighted | -0.0026 | [-0.0048, -0.0005] |
| Both vs unweighted | +0.0011 | [-0.0057, +0.0079] |
| Basis main effect | +0.0027 | [-0.0044, +0.0099] |
| Bit-allocation main effect | -0.0016 | [-0.0035, +0.0001] |
| Interaction | +0.0020 | [-0.0004, +0.0043] |

### Qwen3-1.7B, WikiText-2

| Unweighted | Basis only | Bits only | Both | Exact |
|---:|---:|---:|---:|---:|
| 18.5033 | 18.4858 | 18.4955 | 18.4665 | 15.4921 |

| Contrast | Δ NLL | 95% interval |
|---|---:|---:|
| Basis only vs unweighted | -0.0009 | [-0.0065, +0.0044] |
| Bits only vs unweighted | -0.0004 | [-0.0017, +0.0009] |
| Both vs unweighted | -0.0020 | [-0.0066, +0.0026] |
| Basis main effect | -0.0013 | [-0.0062, +0.0034] |
| Bit-allocation main effect | -0.0007 | [-0.0019, +0.0004] |
| Interaction | -0.0006 | [-0.0031, +0.0019] |

### Qwen3-4B, CNN/DailyMail

| Unweighted | Basis only | Bits only | Both | Exact |
|---:|---:|---:|---:|---:|
| 2.3742 | 2.3783 | 2.3725 | 2.3791 | 2.4401 |

| Contrast | Δ NLL | 95% interval |
|---|---:|---:|
| Basis only vs unweighted | +0.0041 | [-0.0033, +0.0115] |
| Bits only vs unweighted | -0.0017 | [-0.0035, +0.0001] |
| Both vs unweighted | +0.0049 | [-0.0024, +0.0122] |
| Basis main effect | +0.0053 | [-0.0019, +0.0126] |
| Bit-allocation main effect | -0.0004 | [-0.0015, +0.0006] |
| Interaction | +0.0025 | [+0.0001, +0.0051] |

### Qwen3-1.7B, CNN/DailyMail

| Unweighted | Basis only | Bits only | Both | Exact |
|---:|---:|---:|---:|---:|
| 3.1701 | 3.1554 | 3.1713 | 3.1581 | 2.3980 |

| Contrast | Δ NLL | 95% interval |
|---|---:|---:|
| Basis only vs unweighted | -0.0147 | [-0.0260, -0.0032] |
| Bits only vs unweighted | +0.0012 | [-0.0013, +0.0037] |
| Both vs unweighted | -0.0120 | [-0.0232, -0.0008] |
| Basis main effect | -0.0139 | [-0.0249, -0.0029] |
| Bit-allocation main effect | +0.0019 | [+0.0003, +0.0036] |
| Interaction | +0.0015 | [-0.0025, +0.0055] |
