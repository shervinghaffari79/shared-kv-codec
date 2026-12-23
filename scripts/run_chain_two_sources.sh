#!/usr/bin/env bash
# Two sources, key length, non-Qwen pair (experiment 18) on a Colab L4. KV_SETS: "qwen3 llama qwen25" by default.
# Each set first runs a short check at full length, so that memory problems show before the long run. A failed set does
# not stop the next one. Always stops the Colab session on exit via trap.
set -uo pipefail
cd "$(dirname "$0")/.."

SESSION="${KV_SESSION:-twosrc}"
GPU="${KV_GPU:-L4}"
trap 'for i in 1 2 3; do timeout 120 colab stop -s "$SESSION" && break; sleep 5; done; colab sessions || true' EXIT

run () {  # remote name, local path, extra JSON fields
  python3 scripts/colab_run_detached.py -s "$SESSION" --gpu "$GPU" -f experiments/18_two_sources_key_length.py \
    --extra experiments/15_receiver_side_information.py \
    --remote-out "/content/$1" --local-out "$2" --env-json "{\"KV_OUT\":\"/content/$1\",\"KV_SRCS\":\"$srcs\",\"KV_TGT\":\"$tgt\",\"KV_DTYPE\":\"bf16\",\"KV_SPLITS\":\"$splits\",\"KV_PASSES\":\"$passes\",\"KV_SWAP\":\"$swap\"$3}"
}

fail=0
for set in ${KV_SETS:-qwen3 llama qwen25}; do
  swap=0
  case "$set" in
    qwen3)  tag=qwen3_0.6b_1.7b_4b;  srcs=Qwen/Qwen3-0.6B,Qwen/Qwen3-1.7B;     tgt=Qwen/Qwen3-4B;         splits=0,4; passes="16,16;32,32" ;;
    # the 0.5B cache is smaller (HD 128 against 256): 16x of it plus 28x of the 1.5B cache is as large as 16x of the 1.5B cache
    qwen25) tag=qwen25_0.5b_1.5b_7b; srcs=Qwen/Qwen2.5-0.5B,Qwen/Qwen2.5-1.5B; tgt=Qwen/Qwen2.5-7B;       splits=0,3; passes="16,16;16,28"; swap=1 ;;
    llama)  tag=llama_1b_3b;         srcs=unsloth/Llama-3.2-1B;                tgt=unsloth/Llama-3.2-3B;  splits=0,3; passes="16" ;;
    *) echo "unknown set $set"; exit 1 ;;
  esac
  echo "### CHECK $tag $(date -u +%H:%M)"
  if ! run "check_two_sources_$tag.json" "$(mktemp -d)/check.json" ',"KV_SMOKE":"1"'; then echo "### CHECK FAILED $tag"; fail=1; continue; fi
  echo "### FULL $tag $(date -u +%H:%M)"
  if ! run "two_sources_$tag.json" "results/raw/two_sources_$tag.json" ""; then echo "### FAILED $tag"; fail=1; continue; fi
  echo "### DONE $tag $(date -u +%H:%M)"
done
exit $fail
