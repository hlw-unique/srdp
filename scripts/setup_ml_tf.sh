#!/usr/bin/env bash
# Prepare a CUDA environment for the time-frequency detector.
#   bash scripts/setup_ml_tf.sh [python] [torch-index]
set -euo pipefail

PYTHON="${1:-3.12}"
TORCH_INDEX="${2:-https://download.pytorch.org/whl/cu124}"
VENV="${VENV:-.venv}"

export UV_CACHE_DIR="${UV_CACHE_DIR:-$(pwd)/.uvcache}"
echo "UV_CACHE_DIR=$UV_CACHE_DIR"

uv venv "$VENV" --python "$PYTHON"
PY="$VENV/bin/python"
if [ -x "$VENV/Scripts/python.exe" ]; then
  PY="$VENV/Scripts/python.exe"   # Git Bash on Windows
fi

echo "Installing CUDA torch/torchvision from $TORCH_INDEX"
uv pip install --python "$PY" "torch==2.14.0" "torchvision==0.29.0" --index-url "$TORCH_INDEX"

echo "Installing the project in editable mode"
uv pip install --python "$PY" -e ".[mltf]"

"$PY" -c "import torch, torchvision; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('torchvision', torchvision.__version__)"
