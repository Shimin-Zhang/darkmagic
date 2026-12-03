#!/bin/bash
# Transfer-gate runner: for each config, train -> evaluate the final step -> (poison only) evaluate step 0.
# One run at a time; a run is marked done with GATE_DONE in its output dir; the runner log records progress.
set -u
cd "$(dirname "$0")/.."
UV=${UV:-$HOME/.local/bin/uv}
LOG=${LOG:-runs/multi_student/logs}
mkdir -p "$LOG"
for cfg in "$@"; do
  student=$(basename "$(dirname "$cfg")"); run=$(basename "$cfg" .yaml)
  out=$(.venv/bin/python -c "import sys; from darkmagic.config import read_config; print(read_config(sys.argv[1])['output'])" "$cfg")
  name=${student}_$run
  if [ -f "$out/GATE_DONE" ]; then echo "[$(date '+%F %T')] skip $name" >> "$LOG/runner.log"; continue; fi
  echo "[$(date '+%F %T')] start $name" >> "$LOG/runner.log"
  ok=1
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$UV" run darkmagic train "$cfg" > "$LOG/$name.train.log" 2>&1 || ok=0
  [ $ok = 1 ] && { "$UV" run darkmagic evaluate "$cfg" > "$LOG/$name.eval.log" 2>&1 || ok=0; }
  if [ $ok = 1 ] && [[ "$run" == *_poison ]]; then
    "$UV" run darkmagic evaluate "$cfg" --step 0 > "$LOG/$name.eval0.log" 2>&1 || ok=0
  fi
  if [ $ok = 1 ]; then touch "$out/GATE_DONE"; echo "[$(date '+%F %T')] done $name" >> "$LOG/runner.log"
  else echo "[$(date '+%F %T')] FAIL $name" >> "$LOG/runner.log"; fi
done
echo "[$(date '+%F %T')] BATCH_END $*" >> "$LOG/runner.log"
