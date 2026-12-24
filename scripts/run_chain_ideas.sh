#!/usr/bin/env bash
# Screening of new ideas (experiment 20) on a Colab L4, in order. KV_IDEAS: "depth diff adapt chunk" by default.
# Each idea first runs a short check at full length. A failed idea does not stop the next one. Always stops the Colab session on exit.
set -uo pipefail
cd "$(dirname "$0")/.."

SESSION="${KV_SESSION:-ideas}"
GPU="${KV_GPU:-L4}"
trap 'for i in 1 2 3; do timeout 120 colab stop -s "$SESSION" && break; sleep 5; done; colab sessions || true' EXIT

run () {  # remote name, local path, extra JSON fields
  python3 scripts/colab_run_detached.py -s "$SESSION" --gpu "$GPU" -f experiments/20_new_ideas.py \
    --extra experiments/18_two_sources_key_length.py --extra experiments/15_receiver_side_information.py \
    --remote-out "/content/$1" --local-out "$2" --env-json "{\"KV_OUT\":\"/content/$1\",\"KV_IDEA\":\"$idea\",\"KV_SRCS\":\"Qwen/Qwen3-0.6B\",\"KV_TGT\":\"Qwen/Qwen3-4B\",\"KV_DTYPE\":\"bf16\"$3}"
}

fail=0
for idea in ${KV_IDEAS:-depth diff adapt chunk}; do
  echo "### CHECK $idea $(date -u +%H:%M)"
  if ! run "check_idea_$idea.json" "$(mktemp -d)/check.json" ',"KV_SMOKE":"1"'; then echo "### CHECK FAILED $idea"; fail=1; continue; fi
  echo "### FULL $idea $(date -u +%H:%M)"
  if ! run "idea_${idea}_qwen3_0.6b_4b.json" "results/raw/idea_${idea}_qwen3_0.6b_4b.json" ""; then echo "### FAILED $idea"; fail=1; continue; fi
  echo "### DONE $idea $(date -u +%H:%M)"
done
exit $fail
