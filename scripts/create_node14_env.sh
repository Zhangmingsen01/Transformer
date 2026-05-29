#!/usr/bin/env bash
# 功能概述：
# - 在 `node14` 上克隆一个已经验证可用的 CUDA/PyTorch 环境，并补装本实验额外依赖。
# - 默认将 `ViT` 克隆为 `Transformer`。
#
# 输入输出说明：
# - 输入：
#   - 环境变量 `TARGET_ENV`：目标环境名，默认 `Transformer`
#   - 环境变量 `SOURCE_ENV`：源环境名，默认 `ViT`
# - 输出：
#   - 成功时创建或更新一个可运行本项目代码的 conda 环境。
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_ENV="${TARGET_ENV:-Transformer}"
SOURCE_ENV="${SOURCE_ENV:-ViT}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found in PATH" >&2
  exit 1
fi

if ! conda env list | awk 'NR>2 {print $1}' | grep -qx "${TARGET_ENV}"; then
  echo "Cloning ${SOURCE_ENV} -> ${TARGET_ENV}"
  CONDA_NO_PLUGINS=true conda create -n "${TARGET_ENV}" --clone "${SOURCE_ENV}" -y
else
  echo "Environment ${TARGET_ENV} already exists, reuse it."
fi

CONDA_BASE="$(conda info --base)"
set +u
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${TARGET_ENV}"
set -u

python -m pip install --upgrade pip
python -m pip install -r "${PROJECT_ROOT}/requirements-node14.txt"

python - <<'PY'
import torch
import importlib.util as u
print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
print("cuda_version:", torch.version.cuda)
print("streamlit_installed:", bool(u.find_spec("streamlit")))
print("sentencepiece_installed:", bool(u.find_spec("sentencepiece")))
PY
