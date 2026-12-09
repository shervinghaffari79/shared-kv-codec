#!/bin/bash
# unquantized low-rank codes vs quantized 16x codes (selective recompute, KV_MODE=lowrank), queued after the L4 chain
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../experiments"   # m_*.json from run_chain_mappers.sh must be here
echo "### LR START $(date -u +%H:%M)"
S=lr
ensure() { colab status -s $S >/dev/null 2>&1 || colab new -s $S --gpu T4 2>&1 | tail -1; }
run() { # src tgt dtype out smoke selfile
  local OUTF=$4
  [ -f "$6" ] || { echo "### SKIP $OUTF (no $6)"; return; }
  echo "### START $OUTF $(date -u +%H:%M)"
  ensure
  colab restart-kernel -s $S 2>&1 | tail -1
  python3 - "$1" "$2" "$3" "$OUTF" "$5" "$6" > cell_env.py <<'PY'
import json, sys
src, tgt, dt, out, smoke, selfile = sys.argv[1:]
sel = json.dumps(json.load(open(selfile))["_meta"]["sel"])
print("import os")
print(f"os.environ.update(KV_SMOKE={smoke!r}, KV_SRC={src!r}, KV_TGTS={tgt!r}, KV_DTYPE={dt!r}, KV_OUT={'/content/' + out!r}, KV_SEL={sel!r}, KV_WS='0,1', KV_MODE='lowrank')")
PY
  colab exec -s $S -f cell_env.py
  colab exec -s $S --timeout 0 -f 07_selective_recompute.py 2>&1 | sed -u "s/\x1b\[[0-9;]*m//g" | tee "run_$OUTF.log" | grep --line-buffered -E "^\[|Error|Traceback" | grep --line-buffered -v -i warn
  tries=0
  while grep -q "Connection was lost" "run_$OUTF.log" && [ $tries -lt 12 ]; do
    tries=$((tries+1)); echo "### reattach $tries $(date -u +%H:%M)"
    printf 'import os, time\nt=time.time()\nwhile not os.path.exists("/content/%s") and time.time()-t < 4*3600: time.sleep(20)\nprint("REATTACHED", os.path.exists("/content/%s"))\n' "$OUTF" "$OUTF" \
      | colab exec -s $S --timeout 0 2>&1 | sed -u "s/\x1b\[[0-9;]*m//g" > "run_$OUTF.log"
    grep -E "REATTACHED|lost|Error" "run_$OUTF.log" | tail -2
  done
  colab download -s $S "/content/$OUTF" "./$OUTF" 2>/dev/null || colab download -s $S "/content/$OUTF.partial" "./$OUTF.partial" 2>/dev/null
  ls -la $OUTF* 2>&1; echo "### END $OUTF $(date -u +%H:%M)"
}
run Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B fp32 lr_smoke.json 1 m_qwen_fwd.json
if [ ! -f lr_smoke.json ]; then echo "### LR SMOKE FAILED"; colab stop -s $S 2>&1 | tail -1; exit 1; fi
run Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B fp32 lr_qwen_fwd.json 0 m_qwen_fwd.json
run unsloth/Llama-3.2-1B unsloth/Llama-3.2-3B fp16 lr_llama_fwd.json 0 m_llama_fwd.json
run Qwen/Qwen3-1.7B Qwen/Qwen3-0.6B fp32 lr_qwen_rev.json 0 m_qwen_rev.json
run unsloth/Llama-3.2-3B unsloth/Llama-3.2-1B fp16 lr_llama_rev.json 0 m_llama_rev.json
colab stop -s $S 2>&1 | tail -1
echo "### LR ALL DONE $(date -u +%H:%M)"
