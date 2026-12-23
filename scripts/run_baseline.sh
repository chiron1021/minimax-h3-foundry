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

GPUS="${GPUS:-0,1,2,3,4}"
MANIFEST="${MANIFEST:-${PROJECT_ROOT}/configs/eval/prompts_core_30.json}"
RUN_PREFIX="${RUN_PREFIX:-baseline_$(date +%Y%m%d_%H%M%S)}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --manifest)
      MANIFEST="$2"
      shift 2
      ;;
    --run-id)
      RUN_PREFIX="$2"
      shift 2
      ;;
    --gpus)
      GPUS="$2"
      shift 2
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

TEACHER_PROFILE="${PROJECT_ROOT}/configs/deploy/multi_5x4090_pp4_bf16.yaml"
if [ ! -f "${TEACHER_PROFILE}" ]; then
  TEACHER_PROFILE="${PROJECT_ROOT}/configs/deploy/multi_5x4090_usp_bf16.yaml"
fi

echo "[run_baseline] 1/3 Multi-GPU 1+4 Pruned BF16 Teacher (${RUN_PREFIX}_teacher, profile=$(basename "${TEACHER_PROFILE}"))..."
"${PYTHON_BIN}" -m minimax_h3_foundry.eval.benchmark_suite \
  --profile "${TEACHER_PROFILE}" \
  --manifest "${MANIFEST}" \
  --run-id "${RUN_PREFIX}_teacher" \
  --gpus "${GPUS}" \
  "${EXTRA_ARGS[@]}"

TEACHER_REPORT="${PROJECT_ROOT}/outputs/benchmarks/${RUN_PREFIX}_teacher/report.json"

echo "[run_baseline] 2/3 Single-GPU 24GB INT8-ConvRot Baseline (${RUN_PREFIX}_24gb_int8)..."
"${PYTHON_BIN}" -m minimax_h3_foundry.eval.benchmark_suite \
  --profile "${PROJECT_ROOT}/configs/deploy/rtx4090_24gb_int8.yaml" \
  --manifest "${MANIFEST}" \
  --run-id "${RUN_PREFIX}_24gb_int8" \
  --gpus "${GPUS}" \
  --teacher-report "${TEACHER_REPORT}" \
  "${EXTRA_ARGS[@]}"

echo "[run_baseline] 3/3 Guarded 16GB-Sim Baseline (${RUN_PREFIX}_16gb_sim)..."
"${PYTHON_BIN}" -m minimax_h3_foundry.eval.benchmark_suite \
  --profile "${PROJECT_ROOT}/configs/deploy/pc_16gb_sim_w4a8.yaml" \
  --manifest "${MANIFEST}" \
  --run-id "${RUN_PREFIX}_16gb_sim" \
  --gpus "${GPUS}" \
  --teacher-report "${TEACHER_REPORT}" \
  "${EXTRA_ARGS[@]}"
