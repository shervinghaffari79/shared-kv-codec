#!/usr/bin/env bash
# Passkey-loss diagnosis (experiment 14) on a Colab L4. Pairs: qwen3 (default), qwen25, or both.
# KV_SMOKE=1 runs the short check only. Always stops the Colab session on exit via trap.
set -euo pipefail
cd "$(dirname "$0")/.."

SESSION="${KV_SESSION:-passkey}"
GPU="${KV_GPU:-L4}"
PAIRS="${KV_PAIRS:-qwen3}"
SMOKE="${KV_SMOKE:-0}"
trap 'colab stop -s "$SESSION" || true' EXIT

for pair in $PAIRS; do
  case "$pair" in
    qwen3)  tag=qwen3_0.6b_4b;    src=Qwen/Qwen3-0.6B;   tgt=Qwen/Qwen3-4B ;;
    qwen25) tag=qwen25_1.5b_7b;   src=Qwen/Qwen2.5-1.5B; tgt=Qwen/Qwen2.5-7B ;;
    *) echo "unknown pair $pair"; exit 1 ;;
  esac
  name="passkey_${tag}.json"; out="results/raw/${name}"
  if [[ "$SMOKE" == 1 ]]; then name="passkey_smoke_${tag}.json"; out="${KV_SMOKE_DIR:-/tmp}/${name}"; fi
  echo "### START ${name} $(date -u +%H:%M)"
  python3 scripts/colab_run_detached.py -s "$SESSION" --gpu "$GPU" \
    -f experiments/14_passkey_loss_diagnosis.py --remote-out "/content/${name}" --local-out "$out" \
    --env-json "{\"KV_OUT\":\"/content/${name}\",\"KV_SRC\":\"${src}\",\"KV_TGT\":\"${tgt}\",\"KV_DTYPE\":\"bf16\",\"KV_SMOKE\":\"${SMOKE}\"}"
  echo "### END ${name} $(date -u +%H:%M)"
done
