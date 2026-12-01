#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$(uname -s)" != Linux ]]; then
  echo 'This setup script is for Ubuntu/Linux only.' >&2
  exit 1
fi
TORCH_BACKEND="${SHOTSENSE_TORCH_BACKEND:-cpu}"
case "$TORCH_BACKEND" in
  cpu|cu128) ;;
  *) echo 'SHOTSENSE_TORCH_BACKEND must be cpu or cu128.' >&2; exit 1 ;;
esac
if [[ -e venv ]]; then
  echo 'venv already exists. Use a fresh extraction; do not reuse a copied Mac environment.' >&2
  exit 1
fi
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$PWD/.local/python}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.local/cache/uv}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PWD/.local/cache/pip}"
if command -v python3.9 >/dev/null 2>&1; then
  python3.9 -m venv venv
elif [[ -x .local/bin/uv ]]; then
  .local/bin/uv venv --python 3.9 --seed venv
elif command -v uv >/dev/null 2>&1; then
  uv venv --python 3.9 --seed venv
else
  echo 'Install Python 3.9 + venv, or uv from https://docs.astral.sh/uv/getting-started/installation/ and rerun.' >&2
  exit 1
fi
venv/bin/python -m pip install --upgrade pip
# Choose the official CUDA 12.8 build explicitly for supported NVIDIA GPUs.
venv/bin/python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url "https://download.pytorch.org/whl/$TORCH_BACKEND"
venv/bin/python -m pip install -r requirements.lock.txt
venv/bin/python -m pip check
venv/bin/python scripts/check_handoff.py
echo 'Start: scripts/run_ubuntu.sh'
