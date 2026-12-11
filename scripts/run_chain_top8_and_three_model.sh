#!/bin/bash
# Step 2: SEL-aware shared encoder, global water-filling, 3-model top-8 recompute, and NH_A != NH_B transfer
set -e
export PATH="$HOME/Library/Python/3.9/bin:$HOME/.local/bin:$PATH"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/results/raw"
S="${KV_SESSION:-agy-lr}"
GPU="${KV_GPU:-L4}"

run_job() { # src tgts dtype out smoke rhos selfile
  local SRC="$1" TGTS="$2" DTY="$3" OUTF="$4" SMOKE="$5" RHOS="$6" SELF="$7"
  if [ "$SMOKE" = "0" ] && [ -f "$RAW/$OUTF" ]; then
    echo "### SKIP $OUTF (already exists)"
    return
  fi
  echo "### START $OUTF $(date -u +%H:%M)"
  local ENV_JSON
  ENV_JSON=$(python3 - "$SRC" "$TGTS" "$DTY" "$OUTF" "$SMOKE" "$RHOS" "$SELF" <<'PY'
import json, os, sys
src, tgts, dt, out, smoke, rhos, selfile = sys.argv[1:]
env = dict(KV_SMOKE=smoke, KV_SRC=src, KV_TGTS=tgts, KV_DTYPE=dt, KV_OUT="/content/" + out, KV_RHOS=rhos)
if selfile and "," in selfile:
    merged = {}
    for part in selfile.split(","):
        k, p = part.split("=", 1)
        merged[k] = json.load(open(p))["_meta"]["sel"]
    env["KV_SEL"] = json.dumps(merged)
elif selfile and os.path.exists(selfile):
    env["KV_SEL"] = json.dumps(json.load(open(selfile))["_meta"]["sel"])
print(json.dumps(env))
PY
)
  python3 "$ROOT/scripts/colab_run_detached.py" \
    -s "$S" --gpu "$GPU" \
    -f "$ROOT/experiments/10_top8_encoder_and_three_model.py" \
    --remote-out "/content/$OUTF" \
    --local-out "$RAW/$OUTF" \
    --env-json "$ENV_JSON"
  ls -la "$RAW/$OUTF"* 2>&1
  echo "### END $OUTF $(date -u +%H:%M)"
}

echo "### EXP10 START $(date -u +%H:%M)"
if [ ! -f "$RAW/exp10_qwen_4b_1.7b.json" ]; then
  run_job "Qwen/Qwen3-4B" "Qwen/Qwen3-1.7B" "bf16" "exp10_smoke.json" "1" "0.2" "$RAW/rc_qwen_4b_1.7b.json"
  rm -f "$RAW/exp10_smoke.json"
fi

# 1. Dead-slot fix + global water-filling when L_A > L_B
run_job "Qwen/Qwen3-4B" "Qwen/Qwen3-1.7B" "bf16" "exp10_qwen_4b_1.7b.json" "0" "0.1,0.2,0.3,0.5" "$RAW/rc_qwen_4b_1.7b.json"
run_job "unsloth/Llama-3.2-3B" "unsloth/Llama-3.2-1B" "fp16" "exp10_llama_3b_1b.json" "0" "0.1,0.2,0.3,0.5" "$RAW/m_llama_rev.json"

# 2. Three-model shared cache (0.6B -> 1.7B, 4B) with strong top-8 decoders and selective recompute
run_job "Qwen/Qwen3-0.6B" "Qwen/Qwen3-1.7B,Qwen/Qwen3-4B" "bf16" "exp10_qwen_three_top8.json" "0" "0.1,0.3,0.5" "Qwen3-1.7B=$RAW/m_qwen_fwd.json,Qwen3-4B=$RAW/rc_qwen_0.6b_4b.json"

# 3. True mismatched KV-head counts (Gap D2): Qwen2.5-1.5B (NH=2) -> Qwen2.5-7B (NH=4)
run_job "Qwen/Qwen2.5-1.5B" "Qwen/Qwen2.5-7B" "bf16" "exp10_qwen25_1.5b_7b.json" "0" "0.1,0.3,0.5" ""

if [ "${KV_KEEP_SESSION:-0}" != "1" ]; then
  colab stop -s "$S" 2>&1 | tail -1 || true
fi
echo "### EXP10 ALL DONE $(date -u +%H:%M)"
