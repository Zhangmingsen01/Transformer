#!/usr/bin/env bash
# 功能概述：
# - 在 `node14` 上顺序执行 `zh2en` 与 `en2zh` 两个方向的训练，避免输出目录互相覆盖。
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ZH_RUN_NAME="${ZH_RUN_NAME:-zh2en_run1}"
EN_RUN_NAME="${EN_RUN_NAME:-en2zh_run1}"

cd "${PROJECT_ROOT}"
DIRECTION="zh2en" RUN_NAME="${ZH_RUN_NAME}" bash "${PROJECT_ROOT}/scripts/train_node14.sh" "$@"
DIRECTION="en2zh" RUN_NAME="${EN_RUN_NAME}" bash "${PROJECT_ROOT}/scripts/train_node14.sh" "$@"

