# Bit-packed Qwen3 prefix benchmark

Batch 1, bf16, NVIDIA L4. Fractions are recomputed after the first four tokens.
Lower quality scores are better. Latency percentiles are over prefixes.
The stage medians below need not sum to the measured end-to-end median.

## Qwen3 0.6B → 4B

![Quality versus latency](../figures/qwen_0.6b_4b_bitpacked_l4.png)

### WikiText-2 perplexity

| Path | Recompute | Quality | p50 (ms) | p90 (ms) | Median file bytes |
|---|---:|---:|---:|---:|---:|
| 16× bit-packed | 0% | 16.683 | 615.8 | 626.2 | 7,311,360 |
| 16× bit-packed | 10% | 15.058 | 685.3 | 699.9 | 7,311,360 |
| 16× bit-packed | 30% | 13.475 | 706.9 | 716.3 | 7,311,360 |
| 16× bit-packed | 50% | 12.799 | 737.3 | 746.4 | 7,311,360 |
| Full-width transfer | 0% | 16.161 | 655.7 | 674.2 | 116,981,760 |
| Full-width transfer | 10% | 14.886 | 732.6 | 756.1 | 116,981,760 |
| Full-width transfer | 30% | 13.657 | 742.7 | 762.7 | 116,981,760 |
| Full-width transfer | 50% | 12.995 | 775.8 | 800.8 | 116,981,760 |
| Exact prefill | — | 12.430 | 215.6 | 219.2 | 0 |

Median stage times at 30% recompute (ms):

- 16× bit-packed: source_prefill 48.8, encode_quantize_pack 165.7, write_fsync 29.9, read 1.7, unpack_h2d_decode 295.0, receiver_sink 57.6, rope_cache_build 17.9, select 8.9, recompute 81.4.
- Full-width transfer: source_prefill 48.9, serialize 33.0, write_fsync 371.3, read 26.6, deserialize_h2d_map 95.6, receiver_sink 58.0, rope_cache_build 18.1, select 9.0, recompute 81.3.

### CNN/DailyMail summary NLL

| Path | Recompute | Quality | p50 (ms) | p90 (ms) | Median file bytes |
|---|---:|---:|---:|---:|---:|
| 16× bit-packed | 0% | 3.249 | 563.7 | 620.4 | 6,239,744 |
| 16× bit-packed | 10% | 2.957 | 645.2 | 695.8 | 6,239,744 |
| 16× bit-packed | 30% | 2.616 | 643.3 | 707.4 | 6,239,744 |
| 16× bit-packed | 50% | 2.515 | 666.8 | 748.3 | 6,239,744 |
| Full-width transfer | 0% | 3.073 | 588.0 | 655.6 | 99,835,904 |
| Full-width transfer | 10% | 2.830 | 662.7 | 730.2 | 99,835,904 |
| Full-width transfer | 30% | 2.601 | 678.3 | 743.8 | 99,835,904 |
| Full-width transfer | 50% | 2.525 | 691.6 | 780.2 | 99,835,904 |
| Exact prefill | — | 2.440 | 167.9 | 205.7 | 0 |

Median stage times at 30% recompute (ms):

- 16× bit-packed: source_prefill 49.4, encode_quantize_pack 145.8, write_fsync 22.1, read 1.6, unpack_h2d_decode 259.6, receiver_sink 58.3, rope_cache_build 18.1, select 9.1, recompute 78.1.
- Full-width transfer: source_prefill 49.7, serialize 29.9, write_fsync 327.2, read 24.0, deserialize_h2d_map 80.7, receiver_sink 58.4, rope_cache_build 18.3, select 9.1, recompute 78.5.

## Qwen3 4B → 1.7B

![Quality versus latency](../figures/qwen_4b_1.7b_bitpacked_l4.png)

### WikiText-2 perplexity

| Path | Recompute | Quality | p50 (ms) | p90 (ms) | Median file bytes |
|---|---:|---:|---:|---:|---:|
| 16× bit-packed | 0% | 18.527 | 874.5 | 887.9 | 9,400,320 |
| 16× bit-packed | 10% | 17.203 | 927.1 | 940.8 | 9,400,320 |
| 16× bit-packed | 30% | 16.078 | 933.4 | 941.7 | 9,400,320 |
| 16× bit-packed | 50% | 15.553 | 929.0 | 947.9 | 9,400,320 |
| Full-width transfer | 0% | 17.408 | 1019.7 | 1040.1 | 150,405,120 |
| Full-width transfer | 10% | 16.576 | 1077.5 | 1102.2 | 150,405,120 |
| Full-width transfer | 30% | 15.876 | 1075.5 | 1090.1 | 150,405,120 |
| Full-width transfer | 50% | 15.419 | 1073.3 | 1089.3 | 150,405,120 |
| Exact prefill | — | 15.492 | 74.7 | 75.7 | 0 |

Median stage times at 30% recompute (ms):

- 16× bit-packed: source_prefill 203.2, encode_quantize_pack 213.0, write_fsync 37.2, read 2.2, unpack_h2d_decode 362.9, receiver_sink 44.2, rope_cache_build 13.5, select 7.1, recompute 51.2.
- Full-width transfer: source_prefill 203.9, serialize 42.6, write_fsync 496.9, read 86.2, deserialize_h2d_map 123.2, receiver_sink 44.2, rope_cache_build 13.6, select 7.1, recompute 51.2.

### CNN/DailyMail summary NLL

| Path | Recompute | Quality | p50 (ms) | p90 (ms) | Median file bytes |
|---|---:|---:|---:|---:|---:|
| 16× bit-packed | 0% | 3.170 | 740.5 | 849.0 | 8,022,528 |
| 16× bit-packed | 10% | 2.903 | 796.4 | 907.2 | 8,022,528 |
| 16× bit-packed | 30% | 2.633 | 810.1 | 912.3 | 8,022,528 |
| 16× bit-packed | 50% | 2.487 | 797.9 | 909.8 | 8,022,528 |
| Full-width transfer | 0% | 2.873 | 864.1 | 1002.7 | 128,360,448 |
| Full-width transfer | 10% | 2.726 | 927.7 | 1059.1 | 128,360,448 |
| Full-width transfer | 30% | 2.586 | 913.9 | 1054.6 | 128,360,448 |
| Full-width transfer | 50% | 2.505 | 916.5 | 1063.2 | 128,360,448 |
| Exact prefill | — | 2.398 | 53.5 | 73.3 | 0 |

Median stage times at 30% recompute (ms):

- 16× bit-packed: source_prefill 158.6, encode_quantize_pack 187.1, write_fsync 26.6, read 1.9, unpack_h2d_decode 318.2, receiver_sink 44.1, rope_cache_build 13.6, select 7.1, recompute 51.5.
- Full-width transfer: source_prefill 159.3, serialize 38.7, write_fsync 426.4, read 74.2, deserialize_h2d_map 104.6, receiver_sink 44.2, rope_cache_build 13.7, select 7.1, recompute 51.5.
