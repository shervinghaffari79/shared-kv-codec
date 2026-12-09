#!/bin/bash
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../experiments"
ensure() { # session gpu
  colab status -s $1 >/dev/null 2>&1 || colab new -s $1 --gpu $2 2>&1 | tail -1
}
run() { # session gpu src tgts dtype out
  local S=$1 G=$2 OUTF=$6
  echo "### START $OUTF $(date -u +%H:%M)"
  ensure $S $G
  colab restart-kernel -s $S 2>&1 | tail -1
  printf 'import os\nos.environ.update(KV_SMOKE="0", KV_SRC="%s", KV_TGTS="%s", KV_DTYPE="%s", KV_OUT="/content/%s")\n' "$3" "$4" "$5" "$OUTF" | colab exec -s $S
  colab exec -s $S --timeout 0 -f 04_shared_codec_extended.py 2>&1 | sed -u "s/\x1b\[[0-9;]*m//g" | tee "run_$OUTF.log" | grep --line-buffered -E "^\[|Error|Traceback" | grep --line-buffered -v -i warn
  # after a dropped connection, reconnect with a cell that waits (queued behind the running one) for the result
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
run sq T4 Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B fp32 x_qwen_fwd.json
run sq T4 Qwen/Qwen3-1.7B Qwen/Qwen3-0.6B fp32 x_qwen_rev.json
run sq T4 unsloth/Llama-3.2-1B unsloth/Llama-3.2-3B fp16 x_llama_fwd.json
run sq T4 unsloth/Llama-3.2-3B unsloth/Llama-3.2-1B fp16 x_llama_rev.json
colab stop -s sq 2>&1 | tail -1
if colab new -s s3 --gpu L4 2>&1 | tail -1 | grep -q READY; then G=L4; DTY=bf16; else G=T4; DTY=fp16; fi
echo "three-model gpu $G dtype $DTY"
run s3 $G Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B,Qwen/Qwen3-4B $DTY x_qwen_three.json
colab stop -s s3 2>&1 | tail -1
echo "### ALL DONE $(date -u +%H:%M)"
