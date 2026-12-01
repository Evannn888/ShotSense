#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$PROJECT_ROOT/venv/bin/python"

fail() {
  printf '%s\n' "$1" "See $PROJECT_ROOT/scripts/setup_ubuntu.sh for environment setup." >&2
  exit 1
}

if [[ "$(uname -s)" != Linux ]]; then
  fail 'This launcher is for Ubuntu/Linux only.'
fi
if [[ ! -x "$PYTHON" ]]; then
  fail 'The project Python environment is missing or cannot run.'
fi
if ! "$PYTHON" -c 'import sys; raise SystemExit(sys.version_info[:2] != (3, 9) or sys.prefix == sys.base_prefix)'; then
  fail 'The project venv must use Python 3.9; recreate copied or incompatible environments.'
fi
if ! "$PYTHON" -c 'import streamlit' >/dev/null 2>&1; then
  fail 'Streamlit is unavailable in the project environment.'
fi
for argument in "$@"; do
  case "$argument" in
    --server.address|--server.address=*|--server.port|--server.port=*)
      fail 'This launcher uses the local address 127.0.0.1 and port 8501.'
      ;;
  esac
done

export SHOTSENSE_DEVICE="${SHOTSENSE_DEVICE:-auto}"
cd -- "$PROJECT_ROOT"
exec "$PYTHON" -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501 "$@"
