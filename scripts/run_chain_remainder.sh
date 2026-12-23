#!/usr/bin/env bash
# Store only what the text does not predict (experiment 17) on a Colab L4. KV_PAIRS: "qwen3 qwen25" by default.
# Each pair first runs a short check at full length, so that memory problems show before the long run.
# Always stops the Colab session on exit via trap.
set -euo pipefail
cd "$(dirname "$0")/.."

SESSION="${KV_SESSION:-remainder}"
GPU="${KV_GPU:-L4}"
trap 'for i in 1 2 3; do timeout 120 colab stop -s "$SESSION" && break; sleep 5; done; colab sessions || true' EXIT

run () {  # remote name, local path, extra JSON fields
  python3 scripts/colab_run_detached.py -s "$SESSION" --gpu "$GPU" -f experiments/17_remainder_codec.py \
    --extra experiments/15_receiver_side_information.py \
    --remote-out "/content/$1" --local-out "$2" --env-json "{\"KV_OUT\":\"/content/$1\",\"KV_SRC\":\"$src\",\"KV_TGT\":\"$tgt\",\"KV_DTYPE\":\"bf16\",\"KV_SPLITS\":\"$splits\"$3}"
}

for pair in ${KV_PAIRS:-qwen3 qwen25}; do
  case "$pair" in
    qwen3)  tag=qwen3_0.6b_4b;  src=Qwen/Qwen3-0.6B;   tgt=Qwen/Qwen3-4B;   splits=0,4 ;;
    qwen25) tag=qwen25_1.5b_7b; src=Qwen/Qwen2.5-1.5B; tgt=Qwen/Qwen2.5-7B; splits=0,3 ;;
    *) echo "unknown pair $pair"; exit 1 ;;
  esac
  echo "### CHECK $tag $(date -u +%H:%M)"
  run "check_remainder_$tag.json" "$(mktemp -d)/check.json" ',"KV_SMOKE":"1"'
  echo "### FULL $tag $(date -u +%H:%M)"
  run "remainder_$tag.json" "results/raw/remainder_$tag.json" ""
  echo "### DONE $tag $(date -u +%H:%M)"
done
