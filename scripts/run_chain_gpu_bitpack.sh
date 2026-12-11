#!/bin/bash
# Step 3: Vectorized GPU bit-packing + batched encode/decode/RoPE + sink-folded selective recompute
set -e
export PATH="$HOME/Library/Python/3.9/bin:$HOME/.local/bin:$PATH"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/results/raw"
S="${KV_SESSION:-agy-lr}"
GPU="${KV_GPU:-L4}"

run_job() { # src tgt dtype out smoke selfile
  local SRC="$1" TGT="$2" DTY="$3" OUTF="$4" SMOKE="$5" SELF="$6"
  if [ "$SMOKE" = "0" ] && [ -f "$RAW/$OUTF" ]; then
    echo "### SKIP $OUTF (already exists)"
    return
  fi
  echo "### START $OUTF $(date -u +%H:%M)"
  local ENV_JSON
  ENV_JSON=$(python3 - "$SRC" "$TGT" "$DTY" "$OUTF" "$SMOKE" "$SELF" <<'PY'
import json, os, sys
src, tgt, dt, out, smoke, selfile = sys.argv[1:]
env = dict(KV_SMOKE=smoke, KV_SRC=src, KV_TGTS=tgt, KV_DTYPE=dt, KV_OUT="/content/" + out)
if selfile and os.path.exists(selfile):
    env["KV_SEL"] = json.dumps(json.load(open(selfile))["_meta"]["sel"])
print(json.dumps(env))
PY
)
  python3 "$ROOT/scripts/colab_run_detached.py" \
    -s "$S" --gpu "$GPU" \
    -f "$ROOT/experiments/11_gpu_bitpack_and_sinkfold.py" \
    --remote-out "/content/$OUTF" \
    --local-out "$RAW/$OUTF" \
    --env-json "$ENV_JSON"
  ls -la "$RAW/$OUTF"* 2>&1
  echo "### END $OUTF $(date -u +%H:%M)"
}

echo "### EXP11 START $(date -u +%H:%M)"
run_job "Qwen/Qwen3-0.6B" "Qwen/Qwen3-4B" "bf16" "exp11_smoke.json" "1" "$RAW/rc_qwen_0.6b_4b.json"
rm -f "$RAW/exp11_smoke.json"

run_job "Qwen/Qwen3-0.6B" "Qwen/Qwen3-4B" "bf16" "gpu_bitpack_qwen_0.6b_4b_l4.json" "0" "$RAW/rc_qwen_0.6b_4b.json"
run_job "Qwen/Qwen3-4B" "Qwen/Qwen3-1.7B" "bf16" "gpu_bitpack_qwen_4b_1.7b_l4.json" "0" "$RAW/rc_qwen_4b_1.7b.json"

if [ "${KV_KEEP_SESSION:-0}" != "1" ]; then
  colab stop -s "$S" 2>&1 | tail -1 || true
fi
echo "### EXP11 ALL DONE $(date -u +%H:%M)"
