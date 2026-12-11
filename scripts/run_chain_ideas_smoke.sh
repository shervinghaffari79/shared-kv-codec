#!/bin/bash
# Smoke tests for the five follow-up ideas (experiments/ideas_smoke.py via 07 KV_MODE=ideas)
set -e
export PATH="$HOME/Library/Python/3.9/bin:$HOME/.local/bin:$PATH"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/results/raw"
S="${KV_SESSION:-agy-ideas}"
GPU="${KV_GPU:-L4}"

run_job() { # src tgt dtype out ideas selfile
  local SRC="$1" TGT="$2" DTY="$3" OUTF="$4" IDEAS="$5" SELF="$RAW/$6"
  if [ -f "$RAW/$OUTF" ]; then echo "### SKIP $OUTF (exists)"; return; fi
  echo "### START $OUTF $(date -u +%H:%M)"
  local ENV_JSON
  ENV_JSON=$(python3 - "$SRC" "$TGT" "$DTY" "$OUTF" "$IDEAS" "$SELF" <<'PY'
import json, sys
src, tgt, dt, out, ideas, selfile = sys.argv[1:]
print(json.dumps(dict(
    KV_SMOKE="0", KV_SRC=src, KV_TGTS=tgt, KV_DTYPE=dt, KV_OUT="/content/" + out,
    KV_SEL=json.dumps(json.load(open(selfile))["_meta"]["sel"]), KV_WS="0,1", KV_MODE="ideas",
    KV_IDEAS=ideas, KV_NCAL="24", KV_NEVAL="12", KV_NTASK="40",
)))
PY
)
  python3 "$ROOT/scripts/colab_run_detached.py" -s "$S" --gpu "$GPU" \
    -f "$ROOT/experiments/07_selective_recompute.py" \
    --extra "$ROOT/experiments/ideas_smoke.py" \
    --remote-out "/content/$OUTF" --local-out "$RAW/$OUTF" --env-json "$ENV_JSON"
  ls -la "$RAW/$OUTF"* 2>&1
  echo "### END $OUTF $(date -u +%H:%M)"
}

echo "### IDEAS START $(date -u +%H:%M)"
run_job "Qwen/Qwen3-0.6B" "Qwen/Qwen3-4B" "bf16" "ideas_qwen_0.6b_4b.json" "1,2,4,5" "rc_qwen_0.6b_4b.json"
run_job "unsloth/Llama-3.2-1B" "unsloth/Llama-3.2-3B" "fp16" "ideas_llama_1b_3b.json" "1,2,3" "m_llama_fwd.json"
colab stop -s "$S" 2>&1 | tail -1 || true
echo "### IDEAS ALL DONE $(date -u +%H:%M)"
