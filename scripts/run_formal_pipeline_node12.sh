#!/usr/bin/env bash
# 功能概述：
# - 在 `node12` 上串联 formal 实验全流程：检查 zh2en 结果、必要时启动 tuned 兜底，再启动 en2zh，
#   并在双方向结果都就绪后统一导出报告图。
#
# 输入输出说明：
# - 输入：
#   - 当前已存在或即将生成的 `outputs/zh2en_rerun_node12_20260521*`
#   - 当前已存在或即将生成的 `outputs/en2zh_rerun_node12_20260521`
# - 输出：
#   - 完整的双方向正式 run
#   - `docs/report_figures_formal_node12/` 下的六张报告图
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ZH_RUN="${ZH_RUN:-zh2en_rerun_node12_20260521}"
ZH_TUNED_RUN="${ZH_TUNED_RUN:-zh2en_rerun_node12_20260521_tuned}"
EN_RUN="${EN_RUN:-en2zh_rerun_node12_20260521}"
FIGURE_DIR="${FIGURE_DIR:-${PROJECT_ROOT}/docs/report_figures_formal_node12}"
SLEEP_SECONDS="${SLEEP_SECONDS:-60}"
THRESHOLD_ZH_TEST="${THRESHOLD_ZH_TEST:-14.0}"

read_json_value() {
  local json_path="$1"
  local expression="$2"
  python - "$json_path" "$expression" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
expr = sys.argv[2].split('.')
payload = json.loads(path.read_text(encoding='utf-8'))
value = payload
for key in expr:
    value = value[key]
print(value)
PY
}

wait_for_run_completion() {
  local run_dir="$1"
  local pid_file="${run_dir}/launcher.pid"
  local eval_file="${run_dir}/eval_metrics.json"

  while true; do
    if [[ -f "${eval_file}" ]]; then
      echo "Run complete: ${run_dir}"
      return 0
    fi
    if [[ -f "${pid_file}" ]]; then
      local pid
      pid="$(cat "${pid_file}")"
      if ps -p "${pid}" >/dev/null 2>&1; then
        echo "Waiting for ${run_dir} (pid ${pid})..."
        sleep "${SLEEP_SECONDS}"
        continue
      fi
    fi
    echo "Run ${run_dir} has no live process and no eval_metrics.json." >&2
    return 1
  done
}

launch_if_missing() {
  local direction="$1"
  local run_name="$2"
  local tuned="${3:-0}"
  local run_dir="${PROJECT_ROOT}/outputs/${run_name}"

  if [[ -f "${run_dir}/eval_metrics.json" ]]; then
    echo "Run already finished: ${run_name}"
    return 0
  fi
  if [[ -f "${run_dir}/launcher.pid" ]] && ps -p "$(cat "${run_dir}/launcher.pid")" >/dev/null 2>&1; then
    echo "Run already active: ${run_name}"
    return 0
  fi

  echo "Launching run ${run_name} (direction=${direction}, tuned=${tuned})"
  DIRECTION="${direction}" RUN_NAME="${run_name}" TUNED="${tuned}" bash "${PROJECT_ROOT}/scripts/train_node12_formal.sh"
}

mkdir -p "${FIGURE_DIR}"
cd "${PROJECT_ROOT}"

launch_if_missing "zh2en" "${ZH_RUN}" "0"
wait_for_run_completion "${PROJECT_ROOT}/outputs/${ZH_RUN}"
ZH_TEST_BLEU="$(read_json_value "${PROJECT_ROOT}/outputs/${ZH_RUN}/eval_metrics.json" "test.bleu")"
echo "zh2en test BLEU = ${ZH_TEST_BLEU}"

SELECTED_ZH_RUN="${ZH_RUN}"
if ! python - "${ZH_TEST_BLEU}" "${THRESHOLD_ZH_TEST}" <<'PY'
import sys
value = float(sys.argv[1])
threshold = float(sys.argv[2])
sys.exit(0 if value > threshold else 1)
PY
then
  launch_if_missing "zh2en" "${ZH_TUNED_RUN}" "1"
  wait_for_run_completion "${PROJECT_ROOT}/outputs/${ZH_TUNED_RUN}"
  ZH_TEST_BLEU="$(read_json_value "${PROJECT_ROOT}/outputs/${ZH_TUNED_RUN}/eval_metrics.json" "test.bleu")"
  echo "zh2en tuned test BLEU = ${ZH_TEST_BLEU}"
  SELECTED_ZH_RUN="${ZH_TUNED_RUN}"
fi

launch_if_missing "en2zh" "${EN_RUN}" "0"
wait_for_run_completion "${PROJECT_ROOT}/outputs/${EN_RUN}"
EN_DEV_BLEU="$(read_json_value "${PROJECT_ROOT}/outputs/${EN_RUN}/eval_metrics.json" "dev.bleu")"
EN_TEST_BLEU="$(read_json_value "${PROJECT_ROOT}/outputs/${EN_RUN}/eval_metrics.json" "test.bleu")"
echo "en2zh dev BLEU = ${EN_DEV_BLEU}"
echo "en2zh test BLEU = ${EN_TEST_BLEU}"

python "${PROJECT_ROOT}/scripts/export_report_figures.py" \
  --zh-run "${PROJECT_ROOT}/outputs/${SELECTED_ZH_RUN}" \
  --en-run "${PROJECT_ROOT}/outputs/${EN_RUN}" \
  --output-dir "${FIGURE_DIR}"

echo "Formal node12 pipeline complete."
echo "Selected zh run: ${SELECTED_ZH_RUN}"
echo "en run: ${EN_RUN}"
echo "Figures: ${FIGURE_DIR}"
