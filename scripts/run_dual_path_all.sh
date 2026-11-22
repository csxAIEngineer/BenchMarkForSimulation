#!/bin/bash
# Run M0 dual-path for the 7 official models, two at a time, resume from cache.
# GLM stays paused. Do not call gpt-5.6-sol. M1 / placebo / injection are not this run.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/.venv/bin/python"
LOGDIR="${ROOT}/outputs/simulate/dual-path-logs"
mkdir -p "$LOGDIR"
export PYTHONUNBUFFERED=1

MODELS=(
  gemini-3.8-flash
  deepseek-flash
  gemini-3.5-flash
  deepseek-v4-flash
  claude-opus-5-5
  MiniMax-M3.1-Flash
  gemini-3.5-flash-lite
)

run_model() {
  local model="$1"
  local log="$LOGDIR/${model}.log"
  echo "$(date '+%Y-%m-%d %H:%M:%S') START ${model} M0" | tee -a "$log" "$LOGDIR/master.log"
  if "$PY" scripts/simulate.py config/simulate_dual_path.json --model "$model" >>"$log" 2>&1; then
    echo "$(date '+%Y-%m-%d %H:%M:%S') DONE  ${model} M0" | tee -a "$log" "$LOGDIR/master.log"
  else
    echo "$(date '+%Y-%m-%d %H:%M:%S') FAIL  ${model} M0 (rerun resumes from cache)" | tee -a "$log" "$LOGDIR/master.log"
    return 1
  fi
}

i=0
n=${#MODELS[@]}
while [ "$i" -lt "$n" ]; do
  pids=()
  models_now=()
  run_model "${MODELS[$i]}" &
  pids+=($!)
  models_now+=("${MODELS[$i]}")
  i=$((i + 1))
  if [ "$i" -lt "$n" ]; then
    run_model "${MODELS[$i]}" &
    pids+=($!)
    models_now+=("${MODELS[$i]}")
    i=$((i + 1))
  fi
  echo "$(date '+%Y-%m-%d %H:%M:%S') waiting on: ${models_now[*]}" | tee -a "$LOGDIR/master.log"
  fail=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      fail=1
    fi
  done
  if [ "$fail" -ne 0 ]; then
    echo "$(date '+%Y-%m-%d %H:%M:%S') a model in this pair reported failure; continuing" | tee -a "$LOGDIR/master.log"
  fi
done

echo "$(date '+%Y-%m-%d %H:%M:%S') all model loops finished" | tee -a "$LOGDIR/master.log"
if [ -f "$ROOT/scripts/dual_path_report.py" ]; then
  echo "$(date '+%Y-%m-%d %H:%M:%S') writing dual-path report" | tee -a "$LOGDIR/master.log"
  "$PY" scripts/dual_path_report.py >>"$LOGDIR/report.log" 2>&1 || echo "$(date '+%Y-%m-%d %H:%M:%S') report script failed (rerun after caches are complete)" | tee -a "$LOGDIR/master.log"
fi
