#!/usr/bin/env bash
# ==============================================================================
# MiniMax-H3 PC 部署项目环境与国内源配置模板
# 严格遵循 /home/chikaitian/project/GEMINI.md 四项红线规范：
#   1. 所有缓存、环境、临时文件均置于 /home/chikaitian/，严禁写入 /root 或 /tmp
#   2. 保持代理规则模式不变；模型/依赖优先走 ModelScope / hf-mirror / 清华 TUNA 直连
#   3. Conda 独立环境创建于 /home/chikaitian/envs/minimax-h3
#   4. Git/GH 使用 /home/chikaitian/bin 下的二进制与独立配置目录
# ==============================================================================

export PROJECT_ROOT="/home/chikaitian/project/minimax-h3-deploy"

# 1. 存储与缓存路径重定向至 /home/chikaitian/
export XDG_CACHE_HOME="/home/chikaitian/.cache"
export PIP_CACHE_DIR="/home/chikaitian/.cache/pip"
export CONDA_ENVS_DIRS="/home/chikaitian/envs"
export CONDA_PKGS_DIRS="/home/chikaitian/.cache/conda/pkgs"
export MODELSCOPE_CACHE="/home/chikaitian/.cache/modelscope"
export HF_HOME="/home/chikaitian/.cache/huggingface"
export TORCH_HOME="/home/chikaitian/.cache/torch"
export TMPDIR="/home/chikaitian/tmp"

# 2. Git / GitHub CLI 配置路径
export PATH="/home/chikaitian/bin:$PATH"
export GIT_CONFIG_GLOBAL="/home/chikaitian/.gitconfig"
export GH_CONFIG_DIR="/home/chikaitian/.config/gh"

# 3. 国内镜像源配置（不关闭全局/规则模式代理，仅对国内域名优先直连）
export HF_ENDPOINT="https://hf-mirror.com"
export PIP_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
export PIP_TRUSTED_HOST="pypi.tuna.tsinghua.edu.cn"

# 确保目录存在
mkdir -p \
  "${XDG_CACHE_HOME}" \
  "${PIP_CACHE_DIR}" \
  "${CONDA_ENVS_DIRS}" \
  "${CONDA_PKGS_DIRS}" \
  "${MODELSCOPE_CACHE}" \
  "${HF_HOME}" \
  "${TORCH_HOME}" \
  "${TMPDIR}" \
  "${PROJECT_ROOT}/models" \
  "${PROJECT_ROOT}/outputs" \
  "${PROJECT_ROOT}/logs"

echo "[env_setup] PROJECT_ROOT=${PROJECT_ROOT}"
echo "[env_setup] HF_ENDPOINT=${HF_ENDPOINT}"
echo "[env_setup] MODELSCOPE_CACHE=${MODELSCOPE_CACHE}"
echo "[env_setup] CONDA_ENVS_DIRS=${CONDA_ENVS_DIRS}"
echo "[env_setup] 提示：后续创建独立环境请使用："
echo "  conda create -y -p /home/chikaitian/envs/minimax-h3 python=3.11"
echo "  conda activate /home/chikaitian/envs/minimax-h3"
