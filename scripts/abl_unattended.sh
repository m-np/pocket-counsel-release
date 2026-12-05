#!/usr/bin/env bash
# Unattended ablation run (private/ablation-run-plan.md): the whole queue (abl-v1, then abl-v2)
# with --keep-going, so one failed job does not stop the GPU for days.
#
# Usage (GPU instance, repo root, inside tmux, venv active, PC_DATA and HF_TOKEN set):
#   bash scripts/abl_unattended.sh 2>&1 | tee -a abl_runner.log
#
# - If the runner process itself crashes (non-zero exit), wait 2 minutes and start it again;
#   finished jobs are skipped and running ones resume. At most MAX_RESTARTS restarts.
# - When a pass ends normally, run one more pass: it retries the jobs in
#   results/abl/failed.jsonl (a job is done only when its row is in runs.jsonl). Then stop.
# - Extra runner flags can be passed through, e.g. --arm A1 P2.
set -uo pipefail
: "${PC_DATA:?export PC_DATA first}"
: "${HF_TOKEN:?export HF_TOKEN first}"
MAX_RESTARTS=${MAX_RESTARTS:-20}
restarts=0
passes=0
while true; do
  echo "== unattended: pass $((passes + 1)), restart $restarts, $(date)"
  python -I scripts/abl_runner.py --v2 --keep-going "$@"
  code=$?
  if [ $code -eq 0 ]; then
    passes=$((passes + 1))
    if [ $passes -ge 2 ]; then
      echo "== unattended: done after $passes passes, $(date)"
      break
    fi
    continue
  fi
  restarts=$((restarts + 1))
  if [ $restarts -gt "$MAX_RESTARTS" ]; then
    echo "== unattended: runner crashed $restarts times; giving up, $(date)"
    exit 1
  fi
  echo "== unattended: runner exited with $code; restarting in 120 s"
  sleep 120
done
