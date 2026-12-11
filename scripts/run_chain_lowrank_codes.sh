#!/bin/bash
# Step 1: Unquantized low-rank codes vs quantized 16x codes + paired random vs rank-disagreement selection
set -e
export PATH="$HOME/Library/Python/3.9/bin:$HOME/.local/bin:$PATH"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/results/raw"
S="${KV_SESSION:-agy-lr}"
GPU="${KV_GPU:-L4}"

run_lr() { # src tgt dtype out smoke selfile
  local SRC="$1" TGT="$2" DTY="$3" OUTF="$4" SMOKE="$5" SELF="$RAW/$6"
  if [ "$SMOKE" = "0" ] && [ -f "$RAW/$OUTF" ]; then
    echo "### SKIP $OUTF (already exists at $RAW/$OUTF)"
    return
  fi
  [ -f "$SELF" ] || { echo "### SKIP $OUTF (missing $SELF)"; return; }
  echo "### START $OUTF $(date -u +%H:%M)"
  local ENV_JSON
  ENV_JSON=$(python3 - "$SRC" "$TGT" "$DTY" "$OUTF" "$SMOKE" "$SELF" <<'PY'
import json, sys
src, tgt, dt, out, smoke, selfile = sys.argv[1:]
sel = json.dumps(json.load(open(selfile))["_meta"]["sel"])
print(json.dumps(dict(
    KV_SMOKE=smoke, KV_SRC=src, KV_TGTS=tgt, KV_DTYPE=dt,
    KV_OUT="/content/" + out, KV_SEL=sel, KV_WS="0,1", KV_MODE="lowrank"
)))
PY
)
  python3 "$ROOT/scripts/colab_run_detached.py" \
    -s "$S" --gpu "$GPU" \
    -f "$ROOT/experiments/07_selective_recompute.py" \
    --remote-out "/content/$OUTF" \
    --local-out "$RAW/$OUTF" \
    --env-json "$ENV_JSON"
  ls -la "$RAW/$OUTF"* 2>&1
  echo "### END $OUTF $(date -u +%H:%M)"
}

echo "### LR START $(date -u +%H:%M)"
if [ ! -f "$RAW/lr_qwen_fwd.json" ]; then
  run_lr "Qwen/Qwen3-0.6B" "Qwen/Qwen3-1.7B" "fp32" "lr_smoke.json" "1" "m_qwen_fwd.json"
  rm -f "$RAW/lr_smoke.json"
fi
run_lr "Qwen/Qwen3-0.6B" "Qwen/Qwen3-1.7B" "fp32" "lr_qwen_fwd.json" "0" "m_qwen_fwd.json"
run_lr "unsloth/Llama-3.2-1B" "unsloth/Llama-3.2-3B" "fp16" "lr_llama_fwd.json" "0" "m_llama_fwd.json"
run_lr "Qwen/Qwen3-1.7B" "Qwen/Qwen3-0.6B" "fp32" "lr_qwen_rev.json" "0" "m_qwen_rev.json"
run_lr "unsloth/Llama-3.2-3B" "unsloth/Llama-3.2-1B" "fp16" "lr_llama_rev.json" "0" "m_llama_rev.json"

if [ "${KV_KEEP_SESSION:-0}" != "1" ]; then
  colab stop -s "$S" 2>&1 | tail -1 || true
fi
echo "### LR ALL DONE $(date -u +%H:%M)"
