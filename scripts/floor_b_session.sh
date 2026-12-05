#!/usr/bin/env bash
# Floor (b) knowledge rerun with no "unknown" option (decisions 2026-11-09): base
# Falcon-H1-3B and MobileLLM-R1-950M, no retrieval, test T2 to T4 only, best-guess prompt.
# Same token limits and batches as the first plain-answer run. Run after the M3 sweep
# (not beside it), from the repo root in tmux, main .venv active, PC_DATA and HF_TOKEN set:
#   bash scripts/floor_b_session.sh
set -euo pipefail
: "${PC_DATA:?export PC_DATA first}"
OUT="$PC_DATA/runs/floor_b_no_unknown"
mkdir -p "$OUT" results/floor_b
I="$PC_DATA/items"
ITEMS="$I/t2_v0.jsonl $I/t2_para_v0.jsonl $I/t3_v0.jsonl $I/t4_all_v0.jsonl"
run() {  # model short batch max_new
  echo "== $1, no unknown option"
  # shellcheck disable=SC2086
  python -I scripts/floor_plain.py --no-unknown "$1" "$OUT/$2.jsonl" "$3" "$4" $ITEMS 2>&1 | tee "$OUT/$2.log"
}
run tiiuae/Falcon-H1-3B-Instruct falcon-h1-3b 1 32
run facebook/MobileLLM-R1-950M mobilellm-r1-950m 32 128
{ tail -n 7 "$OUT/falcon-h1-3b.log"; echo; tail -n 7 "$OUT/mobilellm-r1-950m.log"; } > results/floor_b/no_unknown.txt
cat results/floor_b/no_unknown.txt
echo "== push: logs to HF, table to git"
python -I scripts/fetch_data.py push "Floor (b) no-unknown rerun logs" || echo "== HF push FAILED: run it again later"
git add results/floor_b/no_unknown.txt data_manifest.json
git commit -q -m "Floor (b): no-unknown rerun results" && git pull -q --rebase && git push -q && echo "== pushed to git"
