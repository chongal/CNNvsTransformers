#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
phase="$1"; n="${2:-1}"; shift 2 || true
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
PY=.venv/Scripts/python.exe
mkdir -p results/logs
remaining() { $PY experiment.py --phase "$phase" "$@" --list 2>/dev/null | grep -E "^phase" | sed -E 's/.* ([0-9]+) to run.*/\1/'; }
for attempt in 1 2 3 4 5 6; do
  [ -f results/STOP ] && break
  for k in $(seq 1 "$n"); do
    $PY experiment.py --phase "$phase" "$@" > "results/logs/${phase}_$(date +%m%d_%H%M%S)_w${k}.log" 2>&1 &
    [ "$n" -gt 1 ] && sleep 60
  done
  wait
  left=$(remaining "$@")
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $phase attempt $attempt finished, $left run(s) left"
  [ "${left:-1}" = "0" ] && break
  $PY experiment.py --phase "$phase" "$@" --clear-locks 2>/dev/null
  sleep 30
done
$PY experiment.py --phase "$phase" "$@" --list 2>/dev/null | grep -E "^phase"
