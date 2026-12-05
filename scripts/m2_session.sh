#!/usr/bin/env bash
# M2 GPU session: T21 gate, Falcon fast-path check, T22 learning-rate choice and dev score.
# Run from the repo root after scripts/setup_instance.sh, inside tmux (install it first on a
# fresh instance: sudo apt-get update && sudo apt-get install -y tmux), one stage at a time:
#
#   bash scripts/m2_session.sh kernels    # install the Mamba kernels (prebuilt wheels)
#   bash scripts/m2_session.sh gate       # T21: loss falls on 100 examples (both models)
#   bash scripts/m2_session.sh fastpath   # fast vs naive on 20 dev items, with the Falcon gate adapter
#   (MICRO=1 before any stage: gradient accumulation in pieces of 1; needed on the naive path)
#   (GRAD_CKPT=1 before gate or lr: gradient checkpointing, same gradients, less memory; 7B models)
#   bash scripts/m2_session.sh lr         # T22: 3 learning rates x 2 models, 2,000 subset, seed 0
#                                         # (run kernels first: training uses them; eval never does)
#   bash scripts/m2_session.sh eval       # T22: score the best adapter per model on dev
#   bash scripts/m2_session.sh size       # train size: chosen rate on the 4,000 and 8,000 subsets, dev score
#   bash scripts/m2_session.sh adapters   # upload every trained adapter to the private HF model repo
#   bash scripts/m2_session.sh push       # upload logs to the private HF dataset
#   bash scripts/m2_session.sh sync       # adapters + logs to HF, data manifest committed and pushed to git
#   (AUTO_SYNC=1 before gate or lr: sync after the gate runs and after each model's lr runs)
#
# A training run that finished leaves adapters/<version>/<run>/DONE; a rerun of the same
# stage skips it, so after a stopped instance the same command continues.
#
# TRAIN_VERSION (default v1) picks the train set: v1 adds the T4 applies items
# (docs/deviations.md, 2026-11-10); v0 is the first M2 session. Every stage writes to
# $PC_DATA/runs/m2-$TRAIN_VERSION/ (v0: runs/m2/) and prints GPU-hours. Adapters go to
# $PC_DATA/adapters/$TRAIN_VERSION/; the adapters stage uploads them under that folder
# (Rzoro/pocket-counsel-adapters, private).
set -euo pipefail
: "${PC_DATA:?export PC_DATA first}"
# SESSION_MODELS (space-separated model IDs) replaces the default pair, e.g. for the M3
# gate and lr runs of the other sizes (docs/m2-go-no-go.md, session A).
if [ -n "${SESSION_MODELS:-}" ]; then read -ra MODELS <<< "$SESSION_MODELS"
else MODELS=("facebook/MobileLLM-R1-140M" "tiiuae/Falcon-H1-1.5B-Instruct"); fi
LRS=(1e-4 2e-4 5e-4)
# Prebuilt wheels for torch 2.8, CUDA 12, Python 3.11 (the instance has no CUDA compiler,
# and the earlier pins 2.2.6.post3 / 1.5.3.post1 have no torch 2.8 wheels).
CC_WHEEL=https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.2.post1/causal_conv1d-1.6.2.post1+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
MAMBA_WHEEL=https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/mamba_ssm-2.3.2.post1+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
UV="${UV:-$HOME/.local/bin/uv}"   # setup_instance.sh builds .venv with uv, which has no pip
TV="${TRAIN_VERSION:-v1}"
case "$TV" in v0) OUT="$PC_DATA/runs/m2" ;; *) OUT="$PC_DATA/runs/m2-$TV" ;; esac
AD="$PC_DATA/adapters/$TV"
FT="$PC_DATA/finetune"
SUBSETS="$PC_DATA/items/train_subsets_$TV.json"
SECTIONS="$PC_DATA/sections/sections_v0.jsonl"
INDEX="$PC_DATA/index/bge-base-v0"
mkdir -p "$OUT" "$AD"
short() { basename "$1"; }
started=$(date +%s)
done_msg() { python3 -c "import sys; s=int(sys.argv[2]); print(f'== stage {sys.argv[1]} done: {s/60:.0f} min, {s/3600:.2f} GPU-hours')" "$1" "$(( $(date +%s) - started ))"; }

train() {  # model lr subset limit name. A finished run leaves DONE and is skipped on a rerun.
  local name="$5"
  if [ -f "$AD/$name/DONE" ]; then echo "== $name: done before, skipped"; return 0; fi
  python -I scripts/train_lora.py "$1" "$AD/$name" "$FT/train_$TV.jsonl" "$FT/dev_v0.jsonl" "$SUBSETS" "$3" \
    --lr "$2" --seed 0 ${4:+--limit "$4"} ${MICRO:+--micro "$MICRO"} ${GRAD_CKPT:+--grad-ckpt} 2>&1 | tee "$OUT/$name.log"
  cp "$AD/$name/train_log.jsonl" "$OUT/$name.train_log.jsonl"
  touch "$AD/$name/DONE"
}

best_lr_run() {  # model -> name of the lr run with the lowest dev loss
  python -I - "$OUT" "$(short "$1")" <<'EOF'
import json, sys, glob
best = min(((min(json.loads(l)["dev_loss"] for l in open(p)), p) for p in glob.glob(f"{sys.argv[1]}/lr-{sys.argv[2]}-*.train_log.jsonl")))
print(best[1].split("/")[-1].replace(".train_log.jsonl", ""))
EOF
}

score_dev() {  # model run-name: eval the run's adapter on dev, then score it
  python -I scripts/eval_lora.py "$1" "$AD/$2/adapter" "$SECTIONS" "$INDEX" "$OUT" 0 dev \
    "$PC_DATA/items/dev_t2_t5_v0.jsonl" 2>&1 | tee "$OUT/eval-$2.log"
  local run
  run=$(ls -t "$OUT/$(short "$1")"-dev-s0-*.items.jsonl | head -1)
  python -I scripts/score_run.py "$SECTIONS" "$PC_DATA/items/dev_t2_t5_v0.jsonl" "${run%.items.jsonl}.steps.jsonl" "$run" \
    | tee "$OUT/score-$2.txt"
}

sync_all() {  # adapters + logs to HF, data manifest to git. Never stops the session.
  set +e
  echo "== sync: adapters to HF"
  python -I scripts/adapters_hub.py push "$PC_DATA/adapters" "Session adapters ($TV)" | tee -a "$OUT/adapters_push.log"
  local a=${PIPESTATUS[0]}
  echo "== sync: logs to HF"
  python -I scripts/fetch_data.py push "Session logs ($TV)"
  local d=$?
  if [ "$d" -eq 0 ] && ! git diff --quiet -- data_manifest.json; then
    git add data_manifest.json && git commit -q -m "Data manifest: session sync ($TV)" && git pull -q --rebase && git push -q
  fi
  local g=$?
  set -e
  if [ "$a" -ne 0 ] || [ "$d" -ne 0 ] || [ "$g" -ne 0 ]; then
    echo "== sync FAILED (adapters $a, logs $d, git $g): training goes on; run the sync stage again later"
  else
    echo "== sync done"
  fi
}

auto_sync() { if [ "${AUTO_SYNC:-0}" = 1 ]; then sync_all; fi; }

case "${1:-}" in
  gate)
    for m in "${MODELS[@]}"; do train "$m" 2e-4 2000 100 "gate-$(short "$m")"; done
    auto_sync
    python -I - "$OUT" <<'EOF'
import json, sys, glob
for p in sorted(glob.glob(sys.argv[1] + "/gate-*.train_log.jsonl")):
    rows = [json.loads(l) for l in open(p)]
    ok = rows[-1]["train_loss"] < rows[0]["first_loss"]
    print(("PASS" if ok else "FAIL"), p.split("/")[-1], "first", round(rows[0]["first_loss"], 3),
          "last epoch", round(rows[-1]["train_loss"], 3), "peak GB", rows[-1]["peak_gb"])
EOF
    done_msg gate ;;
  kernels)
    : "${VIRTUAL_ENV:?activate .venv first}"
    "$UV" pip install --no-deps "$CC_WHEEL" "$MAMBA_WHEEL" "einops==0.8.1" 2>&1 | tail -4
    python -c "import causal_conv1d, mamba_ssm; print('kernels', causal_conv1d.__version__, mamba_ssm.__version__)"
    done_msg kernels ;;
  fastpath)
    : "${VIRTUAL_ENV:?activate .venv first}"
    python -I scripts/fastpath_check.py tiiuae/Falcon-H1-1.5B-Instruct "$SECTIONS" "$INDEX" "$OUT" \
      "$PC_DATA/items/pilot_v0.jsonl" "$AD/gate-Falcon-H1-1.5B-Instruct/adapter" | tee "$OUT/fastpath.log" || {
        echo "== fast path NOT accepted: removing the kernels, so training and eval use the naive path"
        "$UV" pip uninstall mamba-ssm causal-conv1d; }
    done_msg fastpath ;;
  lr)
    for m in "${MODELS[@]}"; do
      for lr in "${LRS[@]}"; do train "$m" "$lr" 2000 "" "lr-$(short "$m")-$lr-s0"; done
      auto_sync
    done
    done_msg lr ;;
  eval)
    for m in "${MODELS[@]}"; do
      best=$(best_lr_run "$m")
      echo "== $m: best dev loss is $best"
      score_dev "$m" "$best"
    done
    done_msg eval ;;
  size)
    # Train-size choice: each model at its chosen rate on the 4,000 and 8,000 subsets, scored on dev.
    for m in "${MODELS[@]}"; do
      best=$(best_lr_run "$m")
      lr=$(echo "$best" | sed -E 's/.*-([0-9]e-[0-9])-s0$/\1/')
      for n in 4000 8000; do
        name="size-$(short "$m")-$lr-$n-s0"
        echo "== $m: lr $lr (from $best), subset $n"
        train "$m" "$lr" "$n" "" "$name"
        score_dev "$m" "$name"
      done
    done
    done_msg size ;;
  adapters)
    python -I scripts/adapters_hub.py push "$PC_DATA/adapters" "M2 session adapters ($TV)" | tee "$OUT/adapters_push.log"
    echo "Tell Claude the revision above, so it is recorded in docs/decisions.md" ;;
  sync)
    sync_all
    done_msg sync ;;
  push)
    python -I scripts/fetch_data.py push "M2 GPU session logs ($TV)"
    echo "Now: git add data_manifest.json && git commit -m 'Data manifest: M2 session logs' && git push" ;;
  *) sed -n 2,20p "$0"; exit 2 ;;
esac
