#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${PROJECT_ROOT}/configs/env_setup.sh"

PYTHON_BIN="${PYTHON_BIN:-/home/chikaitian/envs/minimax-h3/bin/python}"
if [ ! -x "${PYTHON_BIN}" ]; then
  PYTHON_BIN="/home/chikaitian/envs/sana/bin/python"
fi
export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"

exec "${PYTHON_BIN}" -m minimax_h3_foundry.eval.iterate_optimize "$@"
