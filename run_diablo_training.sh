#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="/home/bit/anaconda3/envs/bit_isaaclab/bin/python"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "找不到可用 Python: $PYTHON_BIN" >&2
  exit 1
fi

cd "$SCRIPT_DIR"
# Isaac Sim 的 PYTHONPATH 会抢先导入它自带的 torch，训练时必须隔离掉。
unset PYTHONPATH
exec "$PYTHON_BIN" src/diablo_actuation_history.py "$@"
