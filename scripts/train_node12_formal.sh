#!/usr/bin/env bash
# 功能概述：
# - 在 `node12` 上激活 `Transformer` 环境，选择当前最空闲 GPU，并按 formal 口径启动或恢复训练。
#
# 输入输出说明：
# - 输入：
#   - 环境变量 `DIRECTION`：`zh2en` 或 `en2zh`
#   - 环境变量 `RUN_NAME`：运行目录名；默认使用本次 node12 重跑命名
#   - 环境变量 `TUNED`：设为 `1` 时启用 zh2en 兜底超参
#   - 环境变量 `RESUME_FROM`：存在时以该 checkpoint 断点恢复
#   - 环境变量 `BACKGROUND`：默认 `1`，用 `nohup` 后台运行；设为 `0` 时前台运行
# - 输出：
#   - `outputs/<RUN_NAME>/` 下的日志、checkpoint、评测结果和 PID 文件。
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${ENV_NAME:-Transformer}"
DIRECTION="${DIRECTION:-zh2en}"
TUNED="${TUNED:-0}"
BACKGROUND="${BACKGROUND:-1}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
CACHE_DIR="${CACHE_DIR:-${PROJECT_ROOT}/.cache}"
NUM_WORKERS="${NUM_WORKERS:-8}"
BEAM_SIZE="${BEAM_SIZE:-4}"
LENGTH_PENALTY="${LENGTH_PENALTY:-0.6}"
MAX_LEN="${MAX_LEN:-80}"
PATIENCE="${PATIENCE:-4}"
SEED="${SEED:-42}"
RESUME_FROM="${RESUME_FROM:-}"

if [[ "${DIRECTION}" != "zh2en" && "${DIRECTION}" != "en2zh" ]]; then
  echo "Unsupported direction: ${DIRECTION}" >&2
  exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found in PATH" >&2
  exit 1
fi

CONDA_BASE="$(conda info --base)"
set +u
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"
set -u

cd "${PROJECT_ROOT}"

select_gpu() {
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | \
  awk -F, 'BEGIN{best="";bestMem=1e9;bestUtil=1e9;fb="";fbMem=1e9}
  {
    g=$1+0; m=$2+0; u=$3+0;
    if (m < fbMem) { fb=g; fbMem=m }
    if (m <= 1024 && u <= 10 && (best=="" || m < bestMem || (m==bestMem && u < bestUtil))) {
      best=g; bestMem=m; bestUtil=u
    }
  }
  END{ print(best=="" ? fb : best) }'
}

default_run_name() {
  if [[ "${TUNED}" == "1" ]]; then
    echo "zh2en_rerun_node12_20260521_tuned"
    return
  fi
  if [[ "${DIRECTION}" == "zh2en" ]]; then
    echo "zh2en_rerun_node12_20260521"
  else
    echo "en2zh_rerun_node12_20260521"
  fi
}

default_batch_size() {
  if [[ "${TUNED}" == "1" ]]; then
    echo "64"
  elif [[ "${DIRECTION}" == "zh2en" ]]; then
    echo "128"
  else
    echo "64"
  fi
}

default_epochs() {
  if [[ "${TUNED}" == "1" ]]; then
    echo "25"
  else
    echo "20"
  fi
}

default_d_model() {
  if [[ "${TUNED}" == "1" ]]; then
    echo "384"
  else
    echo "256"
  fi
}

default_ffn() {
  if [[ "${TUNED}" == "1" ]]; then
    echo "1536"
  else
    echo "1024"
  fi
}

RUN_NAME="${RUN_NAME:-$(default_run_name)}"
OUTPUT_DIR="${PROJECT_ROOT}/outputs/${RUN_NAME}"
BATCH_SIZE="${BATCH_SIZE:-$(default_batch_size)}"
EPOCHS="${EPOCHS:-$(default_epochs)}"
D_MODEL="${D_MODEL:-$(default_d_model)}"
DIM_FEEDFORWARD="${DIM_FEEDFORWARD:-$(default_ffn)}"
NHEAD="${NHEAD:-8}"
NUM_ENCODER_LAYERS="${NUM_ENCODER_LAYERS:-4}"
NUM_DECODER_LAYERS="${NUM_DECODER_LAYERS:-4}"
DROPOUT="${DROPOUT:-0.1}"
WARMUP_STEPS="${WARMUP_STEPS:-4000}"
LABEL_SMOOTHING="${LABEL_SMOOTHING:-0.1}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"

mkdir -p "${OUTPUT_DIR}"

if [[ ! -f "${DATA_ROOT}/processed/zh2en/metadata.json" || ! -f "${DATA_ROOT}/processed/en2zh/metadata.json" ]]; then
  echo "Prepared formal data missing, running prepare_data.py first."
  python "${PROJECT_ROOT}/prepare_data.py" --data-root "${DATA_ROOT}" --cache-dir "${CACHE_DIR}"
fi

GPU_ID="$(select_gpu)"
if [[ -z "${GPU_ID}" ]]; then
  echo "Failed to select an idle GPU on node12." >&2
  exit 1
fi

{
  echo "Started: $(date '+%F %T %Z')"
  echo "Direction: ${DIRECTION}"
  echo "Run name: ${RUN_NAME}"
  echo "Selected GPU: ${GPU_ID}"
  echo "CUDA_VISIBLE_DEVICES=${GPU_ID}"
  echo "Tuned: ${TUNED}"
  echo "Resume from: ${RESUME_FROM:-<none>}"
} > "${OUTPUT_DIR}/launch_context.txt"
nvidia-smi > "${OUTPUT_DIR}/gpu_snapshot.txt"

cmd=(
  python "${PROJECT_ROOT}/train.py"
  --direction "${DIRECTION}"
  --data-root "${DATA_ROOT}"
  --data-profile formal
  --output-dir "${OUTPUT_DIR}"
  --epochs "${EPOCHS}"
  --batch-size "${BATCH_SIZE}"
  --num-workers "${NUM_WORKERS}"
  --device auto
  --seed "${SEED}"
  --d-model "${D_MODEL}"
  --nhead "${NHEAD}"
  --num-encoder-layers "${NUM_ENCODER_LAYERS}"
  --num-decoder-layers "${NUM_DECODER_LAYERS}"
  --dim-feedforward "${DIM_FEEDFORWARD}"
  --dropout "${DROPOUT}"
  --warmup-steps "${WARMUP_STEPS}"
  --label-smoothing "${LABEL_SMOOTHING}"
  --grad-clip "${GRAD_CLIP}"
  --beam-size "${BEAM_SIZE}"
  --length-penalty "${LENGTH_PENALTY}"
  --max-len "${MAX_LEN}"
  --patience "${PATIENCE}"
)

if [[ -n "${RESUME_FROM}" ]]; then
  cmd+=(--resume "${RESUME_FROM}")
fi

if [[ "${BACKGROUND}" == "1" ]]; then
  nohup env CUDA_VISIBLE_DEVICES="${GPU_ID}" "${cmd[@]}" > "${OUTPUT_DIR}/launcher.log" 2>&1 &
  echo $! > "${OUTPUT_DIR}/launcher.pid"
  echo "Launched ${RUN_NAME} in background on GPU ${GPU_ID} (pid $(cat "${OUTPUT_DIR}/launcher.pid"))."
else
  env CUDA_VISIBLE_DEVICES="${GPU_ID}" "${cmd[@]}"
fi
