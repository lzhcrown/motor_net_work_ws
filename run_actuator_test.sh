#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="/home/bit/anaconda3/envs/bit_isaaclab/bin/python"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "找不到可用 Python: $PYTHON_BIN" >&2
  exit 1
fi

cd "$SCRIPT_DIR"
# 可选环境变量：
#   ACTUATOR_MODEL_PATH=src/models/actuator_network_epoch_1000.pt
#   ACTUATOR_TEST_DATA_PATH=src/test_data/test_dataset_combined.csv
#   ACTUATOR_TEST_OUTPUT_DIR=src/test_results_epoch_1000
# Isaac Sim 的 PYTHONPATH 会抢先导入它自带的 torch，测试时也必须隔离掉。
unset PYTHONPATH
exec "$PYTHON_BIN" src/test_actuator_model.py "$@"
