#!/usr/bin/env bash
# T07: set up a fresh GPU instance. Run from the repo root, after cloning.
#
# Before cloning, in the shell (VS Code remote points git at a helper that does not exist
# there; the cache keeps the GitHub token in memory for 30 days, never on disk):
#   unset GIT_ASKPASS SSH_ASKPASS VSCODE_GIT_ASKPASS_MAIN VSCODE_GIT_ASKPASS_NODE
#   git config --global credential.helper 'cache --timeout=2592000'
#
#   read -rs HF_TOKEN && export HF_TOKEN     # paste the token, then Enter
#   export PC_DATA=$HOME/pocket-counsel-data # optional; this is the default
#   bash scripts/setup_instance.sh
#
# Tokens stay in memory: HF_TOKEN in the shell, the GitHub token in git's
# credential cache. Do not use `hf auth login` here: a token saved on disk would
# end up inside any snapshot of this instance.
# Do not reinstall CUDA (provider rule). torch comes as a wheel inside the venv.
set -euo pipefail

: "${HF_TOKEN:?set HF_TOKEN first: read -rs HF_TOKEN && export HF_TOKEN}"
export PC_DATA="${PC_DATA:-$HOME/pocket-counsel-data}"
PY=3.11
TORCH=2.8.0

echo "== Git identity (this repo only)"
git config user.name "Mandar Narendra Parab"
git config user.email "mandar4tech@gmail.com"
git config --global credential.helper "cache --timeout=2592000"   # in memory, 30 days

echo "== GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "== Python $PY venv"
python3 -m pip install -q --user uv
export PATH="$HOME/.local/bin:$PATH"
uv venv --python "$PY" .venv
# shellcheck disable=SC1091
source .venv/bin/activate

echo "== Packages (torch $TORCH with CUDA 12.8 wheels, then requirements.txt)"
uv pip install -q "torch==$TORCH" --index-url https://download.pytorch.org/whl/cu128
uv pip install -q -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(), 'torch sees no GPU'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

echo "== Data"
python -I scripts/fetch_data.py fetch

echo "== Tests"
python -m pytest tests -q

echo "== Shell setup: run this in every new session on this instance"
echo "  cd $PWD && source .venv/bin/activate && export PC_DATA=$PC_DATA && unset GIT_ASKPASS SSH_ASKPASS VSCODE_GIT_ASKPASS_MAIN VSCODE_GIT_ASKPASS_NODE"
echo "== Next: python -I scripts/gpu_check.py"
