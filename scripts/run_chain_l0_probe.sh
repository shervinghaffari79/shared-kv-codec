#!/bin/bash
# Complete evaluation of Zero-Attention L0-Probe Recompute on Receiver-Blind (w=0) 16x Codes, up to 8B models
set -e
export PATH="$HOME/Library/Python/3.9/bin:$HOME/.local/bin:$PATH"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/results/raw"
S="${KV_SESSION:-agy-l0}"
GPU="${KV_GPU:-L4}"

run_pair() { # src tgt dtype out smoke long_ts
  local SRC="$1" TGT="$2" DTY="$3" OUTF="$4" SMOKE="$5" LTS="$6"
  if [ "$SMOKE" = "0" ] && [ -f "$RAW/$OUTF" ]; then
    echo "### SKIP $OUTF (exists)"
    return
  fi
  echo "### START $OUTF $(date -u +%H:%M)"
  local ENV_JSON
  ENV_JSON=$(python3 - "$SRC" "$TGT" "$DTY" "$OUTF" "$SMOKE" "$LTS" <<'PY'
import json, sys
src, tgt, dt, out, smoke, lts = sys.argv[1:]
print(json.dumps(dict(
    KV_SMOKE=smoke, KV_SRC=src, KV_TGT=tgt, KV_DTYPE=dt,
    KV_OUT="/content/" + out, KV_LONG_T=lts,
)))
PY
)
  python3 "$ROOT/scripts/colab_run_detached.py" \
    -s "$S" --gpu "$GPU" \
    -f "$ROOT/experiments/12_l0_probe_eval.py" \
    --remote-out "/content/$OUTF" \
    --local-out "$RAW/$OUTF" \
    --env-json "$ENV_JSON"
  ls -la "$RAW/$OUTF"* 2>&1
  echo "### END $OUTF $(date -u +%H:%M)"
}

echo "### L0-PROBE SUITE START $(date -u +%H:%M)"
# Smoke gate already passed (0.00e+00 L0 exact diff); proceed directly to full 6-pair suite
run_pair "Qwen/Qwen3-0.6B" "Qwen/Qwen3-8B" "bf16" "l0_qwen3_0.6b_8b.json" "0" "1024,2048,4096"
run_pair "Qwen/Qwen2.5-1.5B" "Qwen/Qwen2.5-7B" "bf16" "l0_qwen25_1.5b_7b.json" "0" "1024,2048,4096"
run_pair "unsloth/Llama-3.2-1B" "unsloth/Meta-Llama-3.1-8B" "bf16" "l0_llama_1b_8b.json" "0" "1024,2048,4096"
run_pair "Qwen/Qwen3-0.6B" "Qwen/Qwen3-4B" "bf16" "l0_qwen3_0.6b_4b.json" "0" "1024,2048,4096"
run_pair "Qwen/Qwen3-0.6B" "Qwen/Qwen3-1.7B" "bf16" "l0_qwen3_0.6b_1.7b.json" "0" "1024,2048,4096"
run_pair "unsloth/Llama-3.2-1B" "unsloth/Llama-3.2-3B" "fp16" "l0_llama_1b_3b.json" "0" "1024,2048,4096"

colab stop -s "$S" 2>&1 | tail -1 || true
echo "### L0-PROBE SUITE ALL DONE $(date -u +%H:%M)"
