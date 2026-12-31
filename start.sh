#!/bin/bash
set -e

echo "=== J.A.R.V.I.S. Railway Deployment ==="
OLLAMA_MODEL="${OLLAMA_MODEL:-qwen2.5:0.5b}"
export OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
export JARVIS_DATA_DIR="${JARVIS_DATA_DIR:-data}"
mkdir -p "${JARVIS_DATA_DIR}"

# Start Ollama in background. The model pull also runs in the background:
# /health must answer fast for Railway's healthcheck/domain attach, and a
# first-boot model download must never block the web server from starting.
echo "Starting Ollama (model pull in background)..."
ollama serve &
(
    for i in $(seq 1 60); do
        if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
            echo "Ollama ready; registering ${OLLAMA_MODEL} in background..."
            ollama pull "${OLLAMA_MODEL}" 2>/dev/null \
                || echo "Model registration skipped or already available"
            exit 0
        fi
        sleep 1
    done
    echo "Ollama did not come up within 60s; JARVIS still starting."
) &

# Start JARVIS server immediately (do not wait for Ollama or the pull).
echo "Starting JARVIS server on port ${PORT:-7777}..."
exec python server.py
