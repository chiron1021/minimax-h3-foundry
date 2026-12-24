#!/usr/bin/env bash
# ==============================================================================
# minimax-h3-foundry Environment & Domestic Mirror Bootstrap
# Strictly complies with /home/chikaitian/project/GEMINI.md:
#   1. All caches, envs, weights, logs, and temp dirs reside under /home/chikaitian/
#   2. Keep Clash proxy in Rule mode; prefer ModelScope / hf-mirror / TUNA mirrors
#   3. Conda environment at /home/chikaitian/envs/minimax-h3 (Python 3.11)
#   4. Git & gh via /home/chikaitian/bin with /home/chikaitian configs
# ==============================================================================

export PROJECT_ROOT="/home/chikaitian/project/minimax-h3-foundry"

# 1. Redirect HOME, caches, and temp dirs strictly under /home/chikaitian/
export HOME="/home/chikaitian"
export XDG_CACHE_HOME="/home/chikaitian/.cache"
export PIP_CACHE_DIR="/home/chikaitian/.cache/pip"
export CONDA_ENVS_DIRS="/home/chikaitian/envs"
export CONDA_PKGS_DIRS="/home/chikaitian/.cache/conda/pkgs"
export MODELSCOPE_CACHE="/home/chikaitian/.cache/modelscope"
export HF_HOME="/home/chikaitian/.cache/huggingface"
export TORCH_HOME="/home/chikaitian/.cache/torch"
export TRITON_CACHE_DIR="/home/chikaitian/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="/home/chikaitian/.cache/torchinductor"
export CUDA_CACHE_PATH="/home/chikaitian/.cache/nv"
export TMPDIR="/home/chikaitian/tmp"
export TEMP="/home/chikaitian/tmp"
export TMP="/home/chikaitian/tmp"
export PYTEST_DEBUG_TEMPROOT="/home/chikaitian/tmp/pytest"

# 2. Git / GitHub CLI paths & env bin
export PATH="/home/chikaitian/bin:$PATH"
export GIT_CONFIG_GLOBAL="/home/chikaitian/.gitconfig"
export GH_CONFIG_DIR="/home/chikaitian/.config/gh"

# 3. Domestic mirrors (Clash remains in Rule mode; never unset global proxy)
export HF_ENDPOINT="https://hf-mirror.com"
export PIP_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
export PIP_TRUSTED_HOST="pypi.tuna.tsinghua.edu.cn"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# 4. Ensure required directories exist
mkdir -p \
  "${XDG_CACHE_HOME}" \
  "${PIP_CACHE_DIR}" \
  "${CONDA_ENVS_DIRS}" \
  "${CONDA_PKGS_DIRS}" \
  "${MODELSCOPE_CACHE}" \
  "${HF_HOME}" \
  "${TORCH_HOME}" \
  "${TRITON_CACHE_DIR}" \
  "${TORCHINDUCTOR_CACHE_DIR}" \
  "${CUDA_CACHE_PATH}" \
  "${TMPDIR}" \
  "${PYTEST_DEBUG_TEMPROOT}" \
  "${PROJECT_ROOT}/models" \
  "${PROJECT_ROOT}/outputs" \
  "${PROJECT_ROOT}/logs" \
  "${PROJECT_ROOT}/caches"
