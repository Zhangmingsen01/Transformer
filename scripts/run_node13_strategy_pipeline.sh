#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${ENV_NAME:-Transformer}"
RUN_DATE="${RUN_DATE:-$(date '+%Y%m%d')}"
GPU_BASE="${GPU_BASE:-1}"
GPU_NO_LS="${GPU_NO_LS:-2}"
GPU_WARMUP="${GPU_WARMUP:-3}"

PIPELINE_OUTPUT_DIR="${PROJECT_ROOT}/outputs/node13_strategy_pipeline_${RUN_DATE}"
FIGURE_OUTPUT_DIR="${PROJECT_ROOT}/docs/report_figures_strategy_node13"
STATUS_FILE="${PROJECT_ROOT}/docs/node13_strategy_status.md"

ZH_BASE_RUN="zh2en_strategy_base_node13_${RUN_DATE}"
ZH_NO_LS_RUN="zh2en_strategy_no_ls_node13_${RUN_DATE}"
ZH_WARMUP_RUN="zh2en_strategy_warmup2000_node13_${RUN_DATE}"
EN_BASE_RUN="en2zh_strategy_base_node13_${RUN_DATE}"
EN_NO_LS_RUN="en2zh_strategy_no_ls_node13_${RUN_DATE}"
EN_WARMUP_RUN="en2zh_strategy_warmup2000_node13_${RUN_DATE}"

mkdir -p "${PIPELINE_OUTPUT_DIR}" "${FIGURE_OUTPUT_DIR}"
exec > >(tee -a "${PIPELINE_OUTPUT_DIR}/pipeline.log") 2>&1

declare -a WAVE_PIDS=()
declare -a WAVE_RUNS=()

activate_env() {
  if ! command -v conda >/dev/null 2>&1; then
    echo "conda not found in PATH" >&2
    exit 1
  fi
  local conda_base
  conda_base="$(conda info --base)"
  set +u
  source "${conda_base}/etc/profile.d/conda.sh"
  conda activate "${ENV_NAME}"
  set -u
}

run_dir_for() {
  local run_name="$1"
  echo "${PROJECT_ROOT}/outputs/${run_name}"
}

is_run_complete() {
  local run_name="$1"
  local run_dir
  run_dir="$(run_dir_for "${run_name}")"
  local required_files=(
    "best.pt"
    "last.pt"
    "metrics.json"
    "eval_metrics.json"
    "train.log"
    "loss_curves.png"
    "bleu_curves.png"
    "test_predictions.txt"
    "sample_translations.json"
  )
  local file_name
  for file_name in "${required_files[@]}"; do
    if [[ ! -f "${run_dir}/${file_name}" ]]; then
      return 1
    fi
  done
  return 0
}

run_state() {
  local run_name="$1"
  local run_dir
  run_dir="$(run_dir_for "${run_name}")"
  if is_run_complete "${run_name}"; then
    echo "completed"
  elif [[ -f "${run_dir}/launcher.pid" ]]; then
    echo "running_or_interrupted"
  elif [[ -f "${run_dir}/last.pt" ]]; then
    echo "resumable"
  else
    echo "pending"
  fi
}

write_status() {
  local phase="$1"
  cat > "${STATUS_FILE}" <<STATUS
# node13 Strategy Experiment Status

- Timestamp: $(date '+%F %T %Z')
- Phase: ${phase}
- Run date: ${RUN_DATE}
- Pipeline output dir: ${PIPELINE_OUTPUT_DIR}
- Figure output dir: ${FIGURE_OUTPUT_DIR}

## Wave 1: zh2en

| Run | GPU | State |
| --- | ---: | --- |
| ${ZH_BASE_RUN} | ${GPU_BASE} | $(run_state "${ZH_BASE_RUN}") |
| ${ZH_NO_LS_RUN} | ${GPU_NO_LS} | $(run_state "${ZH_NO_LS_RUN}") |
| ${ZH_WARMUP_RUN} | ${GPU_WARMUP} | $(run_state "${ZH_WARMUP_RUN}") |

## Wave 2: en2zh

| Run | GPU | State |
| --- | ---: | --- |
| ${EN_BASE_RUN} | ${GPU_BASE} | $(run_state "${EN_BASE_RUN}") |
| ${EN_NO_LS_RUN} | ${GPU_NO_LS} | $(run_state "${EN_NO_LS_RUN}") |
| ${EN_WARMUP_RUN} | ${GPU_WARMUP} | $(run_state "${EN_WARMUP_RUN}") |

## Generated Assets

- Summary CSV: ${FIGURE_OUTPUT_DIR}/strategy_summary.csv
- Case JSON: ${FIGURE_OUTPUT_DIR}/strategy_case_examples.json
- Final report: ${PROJECT_ROOT}/docs/实验报告.md
STATUS
}

prepare_launch_context() {
  local output_dir="$1"
  local gpu_id="$2"
  local direction="$3"
  shift 3
  mkdir -p "${output_dir}"
  {
    echo "Started: $(date '+%F %T %Z')"
    echo "Output dir: ${output_dir}"
    echo "Physical GPU: ${gpu_id}"
    echo "Direction: ${direction}"
    echo "CUDA_VISIBLE_DEVICES=${gpu_id}"
    echo "Command args: $*"
  } > "${output_dir}/launch_context.txt"
  nvidia-smi > "${output_dir}/gpu_snapshot.txt"
}

launch_or_resume_run() {
  local gpu_id="$1"
  local run_name="$2"
  local direction="$3"
  local batch_size="$4"
  local warmup_steps="$5"
  local label_smoothing="$6"
  local output_dir
  output_dir="$(run_dir_for "${run_name}")"

  if is_run_complete "${run_name}"; then
    echo "Skipping completed run: ${run_name}"
    return 0
  fi

  local common_args=(
    --direction "${direction}"
    --data-root "${PROJECT_ROOT}/data"
    --data-profile formal
    --output-dir "${output_dir}"
    --epochs 20
    --batch-size "${batch_size}"
    --num-workers 8
    --device auto
    --seed 42
    --d-model 256
    --nhead 8
    --num-encoder-layers 4
    --num-decoder-layers 4
    --dim-feedforward 1024
    --dropout 0.1
    --warmup-steps "${warmup_steps}"
    --label-smoothing "${label_smoothing}"
    --grad-clip 1.0
    --beam-size 4
    --length-penalty 0.6
    --max-len 80
    --patience 4
  )

  if [[ -f "${output_dir}/last.pt" ]]; then
    local resume_path="${output_dir}/last.pt"
    prepare_launch_context "${output_dir}" "${gpu_id}" "${direction}" "${common_args[@]}" --resume "${resume_path}"
    echo "Launching ${run_name} on GPU ${gpu_id} with resume ${resume_path}"
    env CUDA_VISIBLE_DEVICES="${gpu_id}" python "${PROJECT_ROOT}/train.py" \
      "${common_args[@]}" \
      --resume "${resume_path}" > "${output_dir}/launcher.log" 2>&1 &
  else
    prepare_launch_context "${output_dir}" "${gpu_id}" "${direction}" "${common_args[@]}"
    echo "Launching ${run_name} on GPU ${gpu_id}"
    env CUDA_VISIBLE_DEVICES="${gpu_id}" python "${PROJECT_ROOT}/train.py" \
      "${common_args[@]}" > "${output_dir}/launcher.log" 2>&1 &
  fi
  local pid=$!
  echo "${pid}" > "${output_dir}/launcher.pid"
  WAVE_PIDS+=("${pid}")
  WAVE_RUNS+=("${run_name}")
}

post_run_checks() {
  local run_name="$1"
  local run_dir
  run_dir="$(run_dir_for "${run_name}")"
  python "${PROJECT_ROOT}/plot_metrics.py" --metrics "${run_dir}/metrics.json" --output-dir "${run_dir}"
  if ! is_run_complete "${run_name}"; then
    echo "Run ${run_name} finished but required artifacts are still missing." >&2
    return 1
  fi
}

wait_for_wave() {
  local wave_name="$1"
  local failed=0
  local index
  echo "Waiting for ${wave_name} to finish..."
  for index in "${!WAVE_PIDS[@]}"; do
    local pid="${WAVE_PIDS[$index]}"
    local run_name="${WAVE_RUNS[$index]}"
    if wait "${pid}"; then
      echo "Run completed: ${run_name}"
      if ! post_run_checks "${run_name}"; then
        failed=1
      fi
    else
      echo "Run failed: ${run_name}" >&2
      failed=1
    fi
  done
  WAVE_PIDS=()
  WAVE_RUNS=()
  if [[ "${failed}" -ne 0 ]]; then
    return 1
  fi
}

run_wave_zh2en() {
  write_status "wave1_launching"
  launch_or_resume_run "${GPU_BASE}" "${ZH_BASE_RUN}" "zh2en" "128" "4000" "0.1"
  launch_or_resume_run "${GPU_NO_LS}" "${ZH_NO_LS_RUN}" "zh2en" "128" "4000" "0.0"
  launch_or_resume_run "${GPU_WARMUP}" "${ZH_WARMUP_RUN}" "zh2en" "128" "2000" "0.1"
  wait_for_wave "wave1_zh2en"
  write_status "wave1_completed"
}

run_wave_en2zh() {
  write_status "wave2_launching"
  launch_or_resume_run "${GPU_BASE}" "${EN_BASE_RUN}" "en2zh" "64" "4000" "0.1"
  launch_or_resume_run "${GPU_NO_LS}" "${EN_NO_LS_RUN}" "en2zh" "64" "4000" "0.0"
  launch_or_resume_run "${GPU_WARMUP}" "${EN_WARMUP_RUN}" "en2zh" "64" "2000" "0.1"
  wait_for_wave "wave2_en2zh"
  write_status "wave2_completed"
}

generate_report_assets() {
  write_status "postprocess_running"
  python "${PROJECT_ROOT}/scripts/generate_strategy_report_figures.py" \
    --zh-run "baseline=$(run_dir_for "${ZH_BASE_RUN}")" \
    --zh-run "no_ls=$(run_dir_for "${ZH_NO_LS_RUN}")" \
    --zh-run "warmup2000=$(run_dir_for "${ZH_WARMUP_RUN}")" \
    --en-run "baseline=$(run_dir_for "${EN_BASE_RUN}")" \
    --en-run "no_ls=$(run_dir_for "${EN_NO_LS_RUN}")" \
    --en-run "warmup2000=$(run_dir_for "${EN_WARMUP_RUN}")" \
    --output-dir "${FIGURE_OUTPUT_DIR}"

  python "${PROJECT_ROOT}/scripts/render_strategy_report.py" \
    --zh-run "baseline=$(run_dir_for "${ZH_BASE_RUN}")" \
    --zh-run "no_ls=$(run_dir_for "${ZH_NO_LS_RUN}")" \
    --zh-run "warmup2000=$(run_dir_for "${ZH_WARMUP_RUN}")" \
    --en-run "baseline=$(run_dir_for "${EN_BASE_RUN}")" \
    --en-run "no_ls=$(run_dir_for "${EN_NO_LS_RUN}")" \
    --en-run "warmup2000=$(run_dir_for "${EN_WARMUP_RUN}")" \
    --figure-dir "${FIGURE_OUTPUT_DIR}" \
    --summary-csv "${FIGURE_OUTPUT_DIR}/strategy_summary.csv" \
    --case-json "${FIGURE_OUTPUT_DIR}/strategy_case_examples.json" \
    --output "${PROJECT_ROOT}/docs/实验报告.md"
  write_status "completed"
}

main() {
  echo "Starting node13 strategy pipeline at $(date '+%F %T %Z')"
  activate_env
  cd "${PROJECT_ROOT}"
  write_status "initializing"
  run_wave_zh2en
  run_wave_en2zh
  generate_report_assets
  echo "Pipeline finished successfully at $(date '+%F %T %Z')"
}

main "$@"
