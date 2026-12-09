#!/bin/bash
# mapper comparison, queued after chain3 finishes; a smoke test gates the full runs
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../experiments"
until grep -q "### ALL DONE" chain.log; do sleep 60; done
echo "### MAPS START $(date -u +%H:%M)"
ensure() { colab status -s $1 >/dev/null 2>&1 || colab new -s $1 --gpu $2 2>&1 | tail -1; }
run() { # session src tgt dtype out smoke
  local S=$1 OUTF=$5
  echo "### START $OUTF $(date -u +%H:%M)"
  ensure $S T4
  colab restart-kernel -s $S 2>&1 | tail -1
  printf 'import os\nos.environ.update(KV_SMOKE="%s", KV_SRC="%s", KV_TGTS="%s", KV_DTYPE="%s", KV_OUT="/content/%s")\n' "$6" "$2" "$3" "$4" "$OUTF" | colab exec -s $S
  colab exec -s $S --timeout 0 -f 05_mapper_comparison.py 2>&1 | sed -u "s/\x1b\[[0-9;]*m//g" | tee "run_$OUTF.log" | grep --line-buffered -E "^\[|Error|Traceback" | grep --line-buffered -v -i warn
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
run sm Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B fp32 m_smoke.json 1
if [ ! -f m_smoke.json ]; then echo "### MAPS SMOKE FAILED"; colab stop -s sm 2>&1 | tail -1; exit 1; fi
run sm Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B fp32 m_qwen_fwd.json 0
run sm Qwen/Qwen3-1.7B Qwen/Qwen3-0.6B fp32 m_qwen_rev.json 0
run sm unsloth/Llama-3.2-1B unsloth/Llama-3.2-3B fp16 m_llama_fwd.json 0
run sm unsloth/Llama-3.2-3B unsloth/Llama-3.2-1B fp16 m_llama_rev.json 0
colab stop -s sm 2>&1 | tail -1
echo "### MAPS ALL DONE $(date -u +%H:%M)"
