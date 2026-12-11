#!/usr/bin/env bash
# Full 3-family In-VRAM 16x Page Recall evaluation (4B-8B receivers, T=4096..16384) on Colab L4.
# Always stops the Colab session on exit (including errors) via trap.
set -euo pipefail
cd "$(dirname "$0")/.."

SESSION="${KV_SESSION:-agy-paged}"
GPU="${KV_GPU:-L4}"
trap 'colab stop -s "$SESSION" || true' EXIT

run_pair () {
  local out_name="$1"
  local env_json="$2"
  local local_path="results/raw/${out_name}"
  if [[ -f "$local_path" ]]; then
    echo "### SKIP ${out_name} (exists)"
    return 0
  fi
  echo "### START ${out_name} $(date -u +%H:%M)"
  python3 scripts/colab_run_detached.py \
    -s "$SESSION" \
    --gpu "$GPU" \
    -f experiments/13_paged_in_vram_recall.py \
    --remote-out "/content/${out_name}" \
    --local-out "$local_path" \
    --env-json "$env_json"
  echo "### END ${out_name} $(date -u +%H:%M)"
}

echo "### PAGED RECALL SUITE START $(date -u +%H:%M)"

# 1) Qwen2.5-1.5B -> Qwen2.5-7B (mismatched NH=2 -> 4, T=4096, 8192, 16384)
run_pair "paged_qwen25_1.5b_7b.json" \
  '{"KV_OUT":"/content/paged_qwen25_1.5b_7b.json","KV_SRC":"Qwen/Qwen2.5-1.5B","KV_TGT":"Qwen/Qwen2.5-7B","KV_DTYPE":"bf16","KV_TS":"4096,8192,16384","KV_NCAL":"24","KV_NWT":"8","KV_NNEEDLE":"24"}'

# 2) Qwen3-0.6B -> Qwen3-4B (6.7x scale-up, T=4096, 8192, 16384)
run_pair "paged_qwen3_0.6b_4b.json" \
  '{"KV_OUT":"/content/paged_qwen3_0.6b_4b.json","KV_SRC":"Qwen/Qwen3-0.6B","KV_TGT":"Qwen/Qwen3-4B","KV_DTYPE":"bf16","KV_TS":"4096,8192,16384","KV_NCAL":"24","KV_NWT":"8","KV_NNEEDLE":"24"}'

# 3) Llama-3.2-1B -> Meta-Llama-3.1-8B (8x scale-up, T=4096, 8192)
run_pair "paged_llama_1b_8b.json" \
  '{"KV_OUT":"/content/paged_llama_1b_8b.json","KV_SRC":"unsloth/Llama-3.2-1B","KV_TGT":"unsloth/Meta-Llama-3.1-8B","KV_DTYPE":"bf16","KV_TS":"4096,8192","KV_NCAL":"24","KV_NWT":"8","KV_NNEEDLE":"24"}'

echo "### PAGED RECALL SUITE ALL DONE $(date -u +%H:%M)"
