#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
PY=.venv/Scripts/python.exe
W="${WORKERS:-1}"
mkdir -p results/logs
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a results/logs/pipeline.log; }
stopcheck() { if [ -f results/STOP ]; then log "results/STOP found, pipeline stopped"; exit 0; fi; }
phase() { stopcheck; log "start $*"; scripts/run_workers.sh "$@" | tee -a results/logs/pipeline.log; log "end $1"; stopcheck; }
step() { stopcheck; log "step $*"; for i in 1 2 3; do if "$@" 2>&1 | tee -a results/logs/pipeline.log; then return 0; fi; log "step failed (attempt $i): $*"; sleep 30; done; return 1; }
stopcheck
echo $$ > results/logs/pipeline.pid
for d in results/runs/*/*/*/*/; do
  if [ -f "$d.lock" ] && [ ! -f "${d}metrics.json" ]; then rm -f "$d.lock"; log "cleared stale lock $d"; fi
done
log "pipeline started (pid $$, workers $W)"
phase orig "$W"
step $PY scripts/overfit_check.py
step $PY scripts/rescore_original.py
step $PY scripts/alias_runs.py
phase ablation "$W"
step $PY scripts/select_configs.py imbalance
phase orig_noabort "$W" --inputs A_mid
step $PY scripts/diagnose_pvt.py
phase tune "$W"
step $PY scripts/select_configs.py tuning
phase tuned "$W"
step $PY scripts/select_configs.py input
phase cv "$W"
phase pretrained "$W"
phase orig_noabort "$W"
phase larger "$W"
log "all phases done"
