#!/usr/bin/env bash
# 功能概述：
# - 在 `node14` 上激活环境、自动选择空闲 GPU，并启动指定方向的 Transformer 训练或续训。
#
# 输入输出说明：
# - 输入：
#   - 环境变量 `ENV_NAME`、`DIRECTION`、`RUN_NAME`、`EPOCHS`、`BATCH_SIZE` 等。
#   - 额外命令行参数会透传给 `train.py`。
# - 输出：
#   - `outputs/<RUN_NAME>/` 下的 checkpoint、指标文件、日志与预测结果。
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${ENV_NAME:-Transformer}"
DIRECTION="${DIRECTION:-zh2en}"
DATA_PROFILE="${DATA_PROFILE:-formal}"
RUN_NAME="${RUN_NAME:-${DIRECTION}_run1}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-8}"
BEAM_SIZE="${BEAM_SIZE:-4}"
LENGTH_PENALTY="${LENGTH_PENALTY:-0.6}"
OUTPUT_DIR="${PROJECT_ROOT}/outputs/${RUN_NAME}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found in PATH" >&2
  exit 1
fi

CONDA_BASE="$(conda info --base)"
set +u
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"
set -u

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found, cannot start GPU training on node14" >&2
  exit 1
fi

if [[ "${DATA_PROFILE}" == "interactive" ]]; then
  DATA_METADATA_PATH="${PROJECT_ROOT}/data/processed/interactive/${DIRECTION}/metadata.json"
else
  DATA_METADATA_PATH="${PROJECT_ROOT}/data/processed/${DIRECTION}/metadata.json"
fi

if [[ ! -f "${DATA_METADATA_PATH}" ]]; then
  echo "Prepared data missing for ${DATA_PROFILE}/${DIRECTION}, running prepare_data.py first."
  python "${PROJECT_ROOT}/prepare_data.py" --data-root "${PROJECT_ROOT}/data" --cache-dir "${PROJECT_ROOT}/.cache" --data-profile "${DATA_PROFILE}"
fi

SELECTED_GPU=""
SELECTED_MEMORY=999999
SELECTED_UTIL=999
FALLBACK_GPU=""
FALLBACK_MEMORY=999999

while IFS=',' read -r gpu_index memory_used utilization; do
  gpu_index="$(echo "${gpu_index}" | xargs)"
  memory_used="$(echo "${memory_used}" | xargs)"
  utilization="$(echo "${utilization}" | xargs)"

  if [[ "${memory_used}" -lt "${FALLBACK_MEMORY}" ]]; then
    FALLBACK_GPU="${gpu_index}"
    FALLBACK_MEMORY="${memory_used}"
  fi

  if [[ "${memory_used}" -le 1024 && "${utilization}" -le 10 ]]; then
    if [[ -z "${SELECTED_GPU}" || "${memory_used}" -lt "${SELECTED_MEMORY}" || ( "${memory_used}" -eq "${SELECTED_MEMORY}" && "${utilization}" -lt "${SELECTED_UTIL}" ) ]]; then
      SELECTED_GPU="${gpu_index}"
      SELECTED_MEMORY="${memory_used}"
      SELECTED_UTIL="${utilization}"
    fi
  fi
done < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits)

if [[ -z "${SELECTED_GPU}" ]]; then
  SELECTED_GPU="${FALLBACK_GPU}"
fi

export CUDA_VISIBLE_DEVICES="${SELECTED_GPU}"

mkdir -p "${OUTPUT_DIR}"
echo "Project root: ${PROJECT_ROOT}"
echo "Conda env: ${ENV_NAME}"
echo "Direction: ${DIRECTION}"
echo "Data profile: ${DATA_PROFILE}"
echo "Selected physical GPU: ${SELECTED_GPU}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

python "${PROJECT_ROOT}/train.py" \
  --direction "${DIRECTION}" \
  --data-root "${PROJECT_ROOT}/data" \
  --data-profile "${DATA_PROFILE}" \
  --output-dir "${OUTPUT_DIR}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --beam-size "${BEAM_SIZE}" \
  --length-penalty "${LENGTH_PENALTY}" \
  --device auto \
  "$@"

