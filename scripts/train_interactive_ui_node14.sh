#!/usr/bin/env bash
# 功能概述：
# - 在 `node14` 上顺序执行交互优化版 `zh2en` 与 `en2zh` 训练，使用 SentencePiece interactive 数据档。
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ZH_RUN_NAME="${ZH_RUN_NAME:-zh2en_ui_spm_run1}"
EN_RUN_NAME="${EN_RUN_NAME:-en2zh_ui_spm_run1}"

cd "${PROJECT_ROOT}"
DATA_PROFILE="interactive" DIRECTION="zh2en" RUN_NAME="${ZH_RUN_NAME}" BATCH_SIZE="${ZH_BATCH_SIZE:-128}" bash "${PROJECT_ROOT}/scripts/train_node14.sh" "$@"
DATA_PROFILE="interactive" DIRECTION="en2zh" RUN_NAME="${EN_RUN_NAME}" BATCH_SIZE="${EN_BATCH_SIZE:-96}" bash "${PROJECT_ROOT}/scripts/train_node14.sh" "$@"
