#!/usr/bin/env bash
# Page summaries + text + 16x cache (experiment 19) on a Colab L4. KV_PAIRS: "qwen3 qwen25" by default.
# Each pair first runs a short check at full length. A failed pair does not stop the next one. Always stops the Colab session on exit.
set -uo pipefail
cd "$(dirname "$0")/.."

SESSION="${KV_SESSION:-pages}"
GPU="${KV_GPU:-L4}"
trap 'for i in 1 2 3; do timeout 120 colab stop -s "$SESSION" && break; sleep 5; done; colab sessions || true' EXIT

run () {  # remote name, local path, extra JSON fields
  python3 scripts/colab_run_detached.py -s "$SESSION" --gpu "$GPU" -f experiments/19_pages_plus_text_and_cache.py \
    --extra experiments/18_two_sources_key_length.py --extra experiments/15_receiver_side_information.py --extra experiments/13_paged_in_vram_recall.py \
    --remote-out "/content/$1" --local-out "$2" --env-json "{\"KV_OUT\":\"/content/$1\",\"KV_SRCS\":\"$src\",\"KV_TGT\":\"$tgt\",\"KV_DTYPE\":\"bf16\",\"KV_SPLITS\":\"$splits\",\"KV_T\":\"${KV_T:-8192}\"$3}"
}

fail=0
for pair in ${KV_PAIRS:-qwen3 qwen25}; do
  case "$pair" in
    qwen3)  tag=qwen3_0.6b_4b;  src=Qwen/Qwen3-0.6B;   tgt=Qwen/Qwen3-4B;   splits=0,4 ;;
    qwen25) tag=qwen25_1.5b_7b; src=Qwen/Qwen2.5-1.5B; tgt=Qwen/Qwen2.5-7B; splits=0,3 ;;
    *) echo "unknown pair $pair"; exit 1 ;;
  esac
  echo "### CHECK $tag $(date -u +%H:%M)"
  if ! run "check_pages_$tag.json" "$(mktemp -d)/check.json" ',"KV_SMOKE":"1"'; then echo "### CHECK FAILED $tag"; fail=1; continue; fi
  echo "### FULL $tag $(date -u +%H:%M)"
  if ! run "pages_text_cache_$tag.json" "results/raw/pages_text_cache_$tag.json" ""; then echo "### FAILED $tag"; fail=1; continue; fi
  echo "### DONE $tag $(date -u +%H:%M)"
done
exit $fail
