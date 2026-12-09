#!/bin/bash
# receiver-side timing benchmark on a T4; smoke test gates the full run
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../experiments"
S=bench
echo "### BENCH START $(date -u +%H:%M)"
colab status -s $S >/dev/null 2>&1 || colab new -s $S --gpu T4 2>&1 | tail -1
run() { # out smoke
  local OUTF=$1
  echo "### START $OUTF $(date -u +%H:%M)"
  colab restart-kernel -s $S 2>&1 | tail -1
  printf 'import os\nos.environ.update(KV_SMOKE="%s", KV_OUT="/content/%s")\n' "$2" "$OUTF" | colab exec -s $S
  colab exec -s $S --timeout 0 -f 08_receiver_timing.py 2>&1 | sed -u "s/\x1b\[[0-9;]*m//g" | tee "run_$OUTF.log" | grep --line-buffered -E "^\[|Error|Traceback" | grep --line-buffered -v -i warn
  tries=0
  while grep -q "Connection was lost" "run_$OUTF.log" && [ $tries -lt 12 ]; do
    tries=$((tries+1)); echo "### reattach $tries $(date -u +%H:%M)"
    printf 'import os, time\nt=time.time()\nwhile not os.path.exists("/content/%s") and time.time()-t < 2*3600: time.sleep(20)\nprint("REATTACHED", os.path.exists("/content/%s"))\n' "$OUTF" "$OUTF" \
      | colab exec -s $S --timeout 0 2>&1 | sed -u "s/\x1b\[[0-9;]*m//g" > "run_$OUTF.log"
    grep -E "REATTACHED|lost|Error" "run_$OUTF.log" | tail -2
  done
  colab download -s $S "/content/$OUTF" "./$OUTF" 2>/dev/null
  ls -la $OUTF* 2>&1; echo "### END $OUTF $(date -u +%H:%M)"
}
run bench_smoke.json 1
if [ ! -f bench_smoke.json ]; then echo "### BENCH SMOKE FAILED"; colab stop -s $S 2>&1 | tail -1; exit 1; fi
run bench.json 0
colab stop -s $S 2>&1 | tail -1
echo "### BENCH ALL DONE $(date -u +%H:%M)"
