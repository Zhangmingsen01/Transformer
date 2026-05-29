#!/usr/bin/env bash
# 功能概述：
# - 激活 Transformer 项目环境，并启动 Streamlit 交互翻译页面。
#
# 输入输出说明：
# - 输入：
#   - 环境变量 `ENV_NAME`：默认 `Transformer`
#   - 环境变量 `APP_HOST` 或 `STREAMLIT_HOST`：默认 `127.0.0.1`
#   - 环境变量 `PORT`：默认 `8501`
# - 输出：
#   - 在指定 host/port 启动一个可选择权重和方向的翻译交互页面。
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${ENV_NAME:-Transformer}"
RAW_APP_HOST="${APP_HOST:-${STREAMLIT_HOST:-}}"
APP_HOST="${RAW_APP_HOST:-127.0.0.1}"
PORT="${PORT:-8501}"
export APP_HOST PORT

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

if ! python -c "import streamlit" >/dev/null 2>&1; then
  echo "streamlit not found in ${ENV_NAME}, installing UI dependencies..." >&2
  python -m pip install -r "${PROJECT_ROOT}/requirements-node14.txt"
fi

# `bash` 会自动设置 `HOST` 为当前机器名；这里显式忽略它，避免把不可解析的主机名误传给 Streamlit。
if [[ -n "${HOST:-}" && -z "${RAW_APP_HOST:-}" ]]; then
  echo "Ignoring shell HOST=${HOST}; binding Streamlit to 127.0.0.1. Use APP_HOST or STREAMLIT_HOST to override." >&2
fi

python - <<'PY'
import os
import socket
import sys

host = os.environ["APP_HOST"]
port = os.environ["PORT"]
try:
    socket.getaddrinfo(host, int(port), 0, socket.SOCK_STREAM)
except OSError as error:
    print(f"Invalid APP_HOST/PORT combination: {host}:{port} ({error})", file=sys.stderr)
    sys.exit(1)
PY

python -m streamlit run app.py --server.address "${APP_HOST}" --server.port "${PORT}"
