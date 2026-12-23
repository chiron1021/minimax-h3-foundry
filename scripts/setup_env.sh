#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${PROJECT_ROOT}/configs/env_setup.sh"

ENV_PREFIX="/home/chikaitian/envs/minimax-h3"
TUNA_PIP="https://pypi.tuna.tsinghua.edu.cn/simple"
SJTU_CU130="https://mirror.sjtu.edu.cn/pytorch-wheels/cu130"
ALIYUN_CU124="https://mirrors.aliyun.com/pytorch-wheels/cu124"

if [ ! -d "${ENV_PREFIX}" ]; then
  echo "[setup_env] Creating Conda environment at ${ENV_PREFIX} (Python 3.11)..."
  conda create -y -p "${ENV_PREFIX}" \
    --override-channels \
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main \
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge \
    python=3.11 pip wheel setuptools ninja cmake ffmpeg git
fi

PIP_BIN="${ENV_PREFIX}/bin/pip"
PY_BIN="${ENV_PREFIX}/bin/python"

echo "[setup_env] Installing PyTorch stack..."
if ! "${PIP_BIN}" install --index-url "${SJTU_CU130}/" --extra-index-url "${TUNA_PIP}" \
  --trusted-host mirror.sjtu.edu.cn --trusted-host pypi.tuna.tsinghua.edu.cn \
  "torch==2.9.1+cu130" "torchvision==0.24.1+cu130" "torchaudio==2.9.1+cu130"; then
  echo "[setup_env] cu130 wheel stack unavailable, falling back to PyTorch 2.6.0+cu124..."
  "${PIP_BIN}" install -i "${TUNA_PIP}" -f "${ALIYUN_CU124}/" \
    --trusted-host mirrors.aliyun.com --trusted-host pypi.tuna.tsinghua.edu.cn \
    "torch==2.6.0+cu124" "torchvision==0.21.0+cu124" "torchaudio==2.6.0+cu124"
fi

echo "[setup_env] Installing MiniMax-H3 foundry dependencies from TUNA PyPI..."
"${PIP_BIN}" install -i "${TUNA_PIP}" --trusted-host pypi.tuna.tsinghua.edu.cn \
  "diffusers>=0.43.0" "transformers>=5.27.1" "accelerate>=1.16.0" "peft" "safetensors" \
  "modelscope>=1.40.0" "bitsandbytes" "torchao==0.14.1" "triton" "sageattention" \
  "librosa" "soundfile" "scipy" "lpips" "pyiqa" "timm" "open_clip_torch" \
  "av" "imageio[ffmpeg]" "pytest" "pyyaml" "toml" "nvidia-cuda-nvcc==13.0.88"

echo "[setup_env] Installing minimax-h3-foundry in editable mode..."
cd "${PROJECT_ROOT}"
"${PIP_BIN}" install -e . --no-build-isolation --no-deps

echo "[setup_env] Verification:"
"${PY_BIN}" -c "import torch, diffusers, transformers, modelscope; print('torch=', torch.__version__, 'cuda=', torch.version.cuda, 'diffusers=', diffusers.__version__, 'transformers=', transformers.__version__, 'modelscope=', modelscope.__version__)"
