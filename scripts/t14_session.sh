#!/usr/bin/env bash
# T14: reproduce one published number for the smallest model of each family (GSM8K).
#   MobileLLM-R1-140M: card 4.1 (0-shot pass@1)  -> scripts/t14_gsm8k.py
#   Falcon-H1-0.5B-Instruct: card 68.39 (report: lm-eval-harness, 5-shot, strict match)
# Pass: the published number is inside the run's 95% interval.
# Runs in its own venv (.venv-t14: lm-eval and datasets), so the main .venv is unchanged
# while other jobs use it. Small models: it can share the GPU with a training run.
# Run from the repo root, in tmux, with PC_DATA and HF_TOKEN set:
#   bash scripts/t14_session.sh
set -euo pipefail
: "${PC_DATA:?export PC_DATA first}"
OUT="$PC_DATA/runs/t14"
mkdir -p "$OUT" results/t14
UV="${UV:-$HOME/.local/bin/uv}"
FALCON=tiiuae/Falcon-H1-0.5B-Instruct
FREV=$(python -c "import sys; sys.path.insert(0,'scripts'); from adapters import MODEL_REVISIONS as M; print(M['$FALCON'])")

if [ ! -x .venv-t14/bin/python ]; then
  "$UV" venv --python 3.11 .venv-t14
  "$UV" pip install --python .venv-t14/bin/python -q "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu128
  "$UV" pip install --python .venv-t14/bin/python -q -r requirements.txt "lm_eval==0.4.9"
fi
# requirements.txt pins numpy 1.26.4; the newest pyarrow (pulled in by datasets) needs NumPy 2.
"$UV" pip install --python .venv-t14/bin/python -q "pyarrow==19.0.1"
"$UV" pip freeze --python .venv-t14/bin/python > "$OUT/venv-t14-freeze.txt"
PY=.venv-t14/bin/python

echo "== MobileLLM-R1-140M, GSM8K 0-shot (about 30 min)"
$PY -I scripts/t14_gsm8k.py "$OUT/mobilellm-r1-140m-gsm8k.jsonl" 32 4096 2>&1 | tee "$OUT/mobilellm.log"

echo "== Falcon-H1-0.5B-Instruct, GSM8K 5-shot strict match, lm-eval defaults, batch 1 (2 to 3 h)"
$PY -m lm_eval --model hf \
  --model_args "pretrained=$FALCON,revision=$FREV,dtype=bfloat16" \
  --tasks gsm8k --num_fewshot 5 --batch_size 1 --device cuda:0 \
  --output_path "$OUT/falcon" --log_samples 2>&1 | tee "$OUT/falcon.log"

$PY -I - "$OUT" "$FALCON" "$FREV" <<'EOF'
import glob, json, sys
out, falcon, frev = sys.argv[1:4]
mob = json.loads(open(f"{out}/mobilellm.log").read().strip().splitlines()[-1])
res = json.load(open(sorted(glob.glob(f"{out}/falcon/**/results_*.json", recursive=True))[-1]))
g = res["results"]["gsm8k"]
score, se = 100 * g["exact_match,strict-match"], 100 * g["exact_match_stderr,strict-match"]
lo, hi = score - 1.96 * se, score + 1.96 * se
fal = {"model": falcon, "revision": frev, "score": round(score, 2), "ci95": [round(lo, 2), round(hi, 2)],
       "published": 68.39, "setup": "lm-eval 0.4.9, gsm8k, 5-shot, strict match, defaults, batch 1",
       "verdict": "PASS" if lo <= 68.39 <= hi else "FAIL"}
mob["setup"] = "0-shot, card system prompt, chat template, greedy, last \\boxed{} number"
summary = {"task": "T14 GSM8K reproduction", "mobilellm": mob, "falcon": fal}
open("results/t14/summary.json", "w").write(json.dumps(summary, indent=1) + "\n")
print(json.dumps(summary, indent=1))
EOF

echo "== push: logs to HF, summary to git"
python -I scripts/fetch_data.py push "T14 GSM8K reproduction logs" || echo "== HF push FAILED: run it again later"
git add results/t14/summary.json data_manifest.json
git commit -q -m "T14: GSM8K reproduction results" && git pull -q --rebase && git push -q && echo "== pushed to git"
