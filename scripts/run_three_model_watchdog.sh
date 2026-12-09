#!/bin/bash
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../experiments"
S=s3; OUTF=x_qwen_three.json
busy() { echo 'print("ALIVE")' | timeout 45 colab exec -s $S 2>/dev/null | grep -q ALIVE && return 1 || return 0; }
for attempt in 1 2 3; do
  echo "### START $OUTF attempt $attempt $(date -u +%H:%M)"
  colab exec -s $S --timeout 0 -f three_run.py > "run_$OUTF.log" 2>&1 &
  EP=$!
  # watchdog: a command that reports a lost connection but does not exit is killed after 60 s
  while kill -0 $EP 2>/dev/null; do
    if grep -q "Connection was lost" "run_$OUTF.log"; then sleep 60; kill $EP 2>/dev/null; break; fi
    grep -q -E "DONE|Traceback \(most" "run_$OUTF.log" && ! grep -q "Connection was lost" "run_$OUTF.log" && break
    sleep 15
  done
  wait $EP 2>/dev/null
  sed "s/\x1b\[[0-9;]*m//g" "run_$OUTF.log" | grep -E "^\[|Error|Traceback" | grep -v -i warn | tail -5
  [ -f /dev/null ] && colab download -s $S "/content/$OUTF" "./$OUTF" 2>/dev/null && break
  if busy; then
    echo "### kernel busy: script running, waiting for result $(date -u +%H:%M)"
    for i in $(seq 1 180); do
      colab download -s $S "/content/$OUTF" "./$OUTF" 2>/dev/null && break 2
      sleep 60
    done
  else
    echo "### kernel idle: script did not run or crashed, retrying"
    grep -q "Traceback (most" "run_$OUTF.log" && ! grep -q "Connection was lost" "run_$OUTF.log" && break
  fi
done
colab download -s $S "/content/$OUTF.partial" "./$OUTF.partial" 2>/dev/null
ls -la $OUTF* 2>&1; echo "### END $OUTF $(date -u +%H:%M)"
colab stop -s $S 2>&1 | tail -1
echo "### ALL DONE $(date -u +%H:%M)"
