#!/usr/bin/env bash
# Experiment 22 on a Colab L4 for two models. A short check at full length comes first; a failed model does not stop the next one.
# Always stops the Colab session on exit.
set -uo pipefail
cd "$(dirname "$0")/.."

SESSION="${KV_SESSION:-chunk22}"
trap 'for i in 1 2 3; do timeout 120 colab stop -s "$SESSION" && break; sleep 5; done; colab sessions || true' EXIT

run () {  # model, remote name, local path, extra JSON fields
  python3 scripts/colab_run_detached.py -s "$SESSION" --gpu L4 -f experiments/22_chunk_confirmation.py --extra experiments/15_receiver_side_information.py \
    --remote-out "/content/$2" --local-out "$3" --env-json "{\"KV_OUT\":\"/content/$2\",\"KV_TGT\":\"$1\",\"KV_DTYPE\":\"bf16\"$4}"
}

fail=0
for pair in ${KV_MODELS:-qwen3_4b:Qwen/Qwen3-4B qwen25_7b:Qwen/Qwen2.5-7B}; do
  name="${pair%%:*}"; model="${pair#*:}"
  echo "### CHECK $name $(date -u +%H:%M)"
  if ! run "$model" "check_chunk_$name.json" "$(mktemp -d)/check.json" ',"KV_SMOKE":"1"'; then echo "### CHECK FAILED $name"; fail=1; continue; fi
  echo "### FULL $name $(date -u +%H:%M)"
  if ! run "$model" "chunk_confirmation_$name.json" "results/raw/chunk_confirmation_$name.json" ""; then echo "### FAILED $name"; fail=1; continue; fi
  echo "### DONE $name $(date -u +%H:%M)"
done
exit $fail
