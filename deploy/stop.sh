#!/usr/bin/env bash
# stop.sh — 停止推理服务

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="${SCRIPT_DIR}/logs/server.pid"

if [[ ! -f "$PID_FILE" ]]; then
    echo "[INFO] No PID file found at ${PID_FILE}. Server may not be running."
    exit 0
fi

PID=$(cat "$PID_FILE")
if kill -0 "$PID" 2>/dev/null; then
    echo "[INFO] Stopping server (PID: ${PID})..."
    kill "$PID"
    sleep 1
    if kill -0 "$PID" 2>/dev/null; then
        echo "[WARN] Process still alive, sending SIGKILL..."
        kill -9 "$PID"
    fi
    echo "[INFO] Server stopped."
else
    echo "[INFO] Process ${PID} is not running."
fi

rm -f "$PID_FILE"
