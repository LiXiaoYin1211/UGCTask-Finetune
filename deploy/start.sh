#!/usr/bin/env bash
# start.sh — 一键启动推理服务
# 用法：bash start.sh [--port 8765] [--no-constrained] [--adapter <path>]
#
# 注意：
#   1. 必须在 tmux / screen 中运行，否则 SSH 断连后服务退出。
#   2. 首次启动约需 30s 加载模型（bf16 2B + LoRA adapter）。
#   3. 日志文件：ServerFiles/deploy/logs/server.log

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

PY="${ROOT_DIR}/finetune_env312/bin/python"
LOG_DIR="${SCRIPT_DIR}/logs"
LOG_FILE="${LOG_DIR}/server.log"
PID_FILE="${LOG_DIR}/server.pid"

mkdir -p "$LOG_DIR"

# ── 解析可选参数（覆盖 config.py 默认值）────────────────────────────────────
PORT=""
ADAPTER=""
NO_CONSTRAINED=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --port)       PORT="$2";    shift 2 ;;
        --adapter)    ADAPTER="$2"; shift 2 ;;
        --no-constrained) NO_CONSTRAINED=1; shift ;;
        *) echo "[WARN] Unknown arg: $1"; shift ;;
    esac
done

# ── 检查 python 解释器 ────────────────────────────────────────────────────────
if [[ ! -f "$PY" ]]; then
    echo "[ERROR] Python not found at $PY"
    echo "  Please rebuild the venv: bash finetune/src/train/setup_env.sh"
    exit 1
fi

# ── 检查 FastAPI / uvicorn ────────────────────────────────────────────────────
if ! "$PY" -c "import fastapi, uvicorn" 2>/dev/null; then
    echo "[INFO] fastapi/uvicorn not found, installing..."
    "$PY" -m pip install fastapi uvicorn --quiet
    echo "[INFO] Install done."
fi

# ── 动态写入临时 config 覆盖（若有命令行参数）──────────────────────────────
EXTRA_ARGS=""
if [[ -n "$PORT" ]]; then
    EXTRA_ARGS="$EXTRA_ARGS PORT=$PORT"
fi
if [[ -n "$ADAPTER" ]]; then
    EXTRA_ARGS="$EXTRA_ARGS ADAPTER_PATH='${ADAPTER}'"
fi
if [[ "$NO_CONSTRAINED" -eq 1 ]]; then
    EXTRA_ARGS="$EXTRA_ARGS CONSTRAINED=False"
fi

# ── 检查端口是否已被占用 ──────────────────────────────────────────────────────
LISTEN_PORT="${PORT:-8765}"
if ss -tlnp 2>/dev/null | grep -q ":${LISTEN_PORT} "; then
    echo "[WARN] Port ${LISTEN_PORT} is already in use."
    echo "  Run: kill \$(lsof -ti tcp:${LISTEN_PORT}) or use --port to pick another port."
fi

# ── 启动服务 ──────────────────────────────────────────────────────────────────
echo "[INFO] Starting server on port ${LISTEN_PORT}"
echo "[INFO] Log: ${LOG_FILE}"
echo "[INFO] PID will be saved to: ${PID_FILE}"
echo ""
echo "  Waiting for model to load (~30s)..."
echo "  Then test with:"
echo "    curl http://localhost:${LISTEN_PORT}/health"
echo ""

cd "$SCRIPT_DIR"

# 若有覆盖参数，用环境变量注入（server.py 会通过 config.py 读取模块级变量，
# 这里用 inline python patch 覆盖 config 常量）
if [[ -n "$EXTRA_ARGS" ]]; then
    PATCH_CODE=""
    [[ -n "$PORT" ]]          && PATCH_CODE+="import config; config.PORT=${PORT}; "
    [[ -n "$ADAPTER" ]]       && PATCH_CODE+="import config; config.ADAPTER_PATH='${ADAPTER}'; "
    [[ "$NO_CONSTRAINED" -eq 1 ]] && PATCH_CODE+="import config; config.CONSTRAINED=False; "
    # 通过 PYTHONSTARTUP 机制无法 patch module-level，改为写临时 override 文件
    OVERRIDE_FILE="${SCRIPT_DIR}/_config_override.py"
    {
        [[ -n "$PORT" ]]          && echo "PORT = ${PORT}"
        [[ -n "$ADAPTER" ]]       && echo "ADAPTER_PATH = '${ADAPTER}'"
        [[ "$NO_CONSTRAINED" -eq 1 ]] && echo "CONSTRAINED = False"
    } > "$OVERRIDE_FILE"
    export _DEPLOY_CONFIG_OVERRIDE="$OVERRIDE_FILE"
fi

nohup "$PY" server.py \
    >> "$LOG_FILE" 2>&1 &

SERVER_PID=$!
echo "$SERVER_PID" > "$PID_FILE"
echo "[INFO] Server PID: ${SERVER_PID}  (saved to ${PID_FILE})"
echo "[INFO] To stop: bash stop.sh  or  kill ${SERVER_PID}"
echo ""
echo "[INFO] Tailing log (Ctrl+C to detach, server keeps running):"
sleep 2
tail -f "$LOG_FILE"
