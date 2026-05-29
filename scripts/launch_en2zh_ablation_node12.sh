#!/usr/bin/env bash
# 功能概述：
# - 在 `node12` 的空闲 GPU 上启动两组 en2zh 对比实验，用于分析不同模型容量对英译中 BLEU 和训练耗时的影响。
#
# 输入输出说明：
# - 输入：
#   - 环境变量 `SMALL_GPU`、`LARGE_GPU`：两组对比实验使用的物理 GPU 编号
# - 输出：
#   - `outputs/en2zh_ablation_small_node12_20260521/`
#   - `outputs/en2zh_ablation_large_node12_20260521/`
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${ENV_NAME:-Transformer}"
SMALL_GPU="${SMALL_GPU:-1}"
LARGE_GPU="${LARGE_GPU:-3}"
SMALL_RUN="${SMALL_RUN:-en2zh_ablation_small_node12_20260521}"
LARGE_RUN="${LARGE_RUN:-en2zh_ablation_large_node12_20260521}"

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

launch_run() {
  local gpu_id="$1"
  local run_name="$2"
  shift 2
  local output_dir="${PROJECT_ROOT}/outputs/${run_name}"
  mkdir -p "${output_dir}"
  {
    echo "Started: $(date '+%F %T %Z')"
    echo "Run name: ${run_name}"
    echo "Physical GPU: ${gpu_id}"
    echo "CUDA_VISIBLE_DEVICES=${gpu_id}"
    echo "Command args: $*"
  } > "${output_dir}/launch_context.txt"
  nvidia-smi > "${output_dir}/gpu_snapshot.txt"
  nohup env CUDA_VISIBLE_DEVICES="${gpu_id}" python "${PROJECT_ROOT}/train.py" \
    --direction en2zh \
    --data-root "${PROJECT_ROOT}/data" \
    --data-profile formal \
    --output-dir "${output_dir}" \
    "$@" > "${output_dir}/launcher.log" 2>&1 &
  echo $! > "${output_dir}/launcher.pid"
  echo "Launched ${run_name} on GPU ${gpu_id} (pid $(cat "${output_dir}/launcher.pid"))."
}

launch_run "${SMALL_GPU}" "${SMALL_RUN}" \
  --epochs 12 \
  --batch-size 64 \
  --num-workers 8 \
  --device auto \
  --seed 42 \
  --d-model 128 \
  --nhead 4 \
  --num-encoder-layers 3 \
  --num-decoder-layers 3 \
  --dim-feedforward 512 \
  --dropout 0.1 \
  --warmup-steps 2000 \
  --label-smoothing 0.1 \
  --grad-clip 1.0 \
  --beam-size 4 \
  --length-penalty 0.6 \
  --max-len 80 \
  --patience 3

launch_run "${LARGE_GPU}" "${LARGE_RUN}" \
  --epochs 12 \
  --batch-size 48 \
  --num-workers 8 \
  --device auto \
  --seed 42 \
  --d-model 384 \
  --nhead 8 \
  --num-encoder-layers 4 \
  --num-decoder-layers 4 \
  --dim-feedforward 1536 \
  --dropout 0.1 \
  --warmup-steps 4000 \
  --label-smoothing 0.1 \
  --grad-clip 1.0 \
  --beam-size 4 \
  --length-penalty 0.6 \
  --max-len 80 \
  --patience 3
