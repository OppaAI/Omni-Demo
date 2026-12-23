#!/usr/bin/env bash
# launch.sh — start brain (Gemma :18061) + her voice (Irodori :18089) + relay (:8092).
# Ctrl-C stops everything it started.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
set -a; [ -f "$ROOT/.env" ] && . "$ROOT/.env"; set +a

LLAMA_SERVER="${LLAMA_SERVER:-$HOME/llama.cpp-upstream/build/bin/llama-server}"
GEMMA_DIR="${GEMMA_DIR:-$HOME/Downloads/models/gemma-4-e4b}"
SPEECH_DIR="${SPEECH_DIR:-$HOME/speech-cpp}"
PORT="${PORT:-8092}"

PIDS=()
cleanup() {
    trap - EXIT INT TERM
    for pid in "${PIDS[@]:-}"; do kill "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT INT TERM

wait_health() {  # url, name
    for _ in $(seq 1 30); do
        curl -s -m 2 "$1" >/dev/null && return 0
        sleep 2
    done
    echo "timed out waiting for $2 ($1)" >&2; exit 1
}

echo "starting Gemma 4 E4B brain (:18061)..."
"$LLAMA_SERVER" \
    -m "$GEMMA_DIR/gemma-4-E4B-it-Q4_0.gguf" \
    --mmproj "$GEMMA_DIR/mmproj-gemma-4-E4B-it-Q8_0.gguf" \
    -ngl 99 -c 8192 --flash-attn on --jinja \
    --cache-type-k q8_0 --cache-type-v q8_0 \
    --port 18061 --host 127.0.0.1 > /tmp/omni-gemma.log 2>&1 &
PIDS+=($!)
wait_health "http://127.0.0.1:18061/health" gemma

echo "starting her voice (Irodori PDD4 :18089)..."
"$SPEECH_DIR/bin/speech" serve \
    "$SPEECH_DIR/models/Irodori-TTS-1.3B-PDD-4step-v5-Q4_K.gguf" \
    --add-voice rei="$SPEECH_DIR/models/rei.voice.gguf" \
    --port 18089 --host 127.0.0.1 > /tmp/omni-tts.log 2>&1 &
PIDS+=($!)
wait_health "http://127.0.0.1:18089/health" irodori

echo "starting relay (http://localhost:$PORT)..."
cd "$ROOT"
./.venv/bin/python relay.py --port "$PORT" &
PIDS+=($!)
wait_health "http://127.0.0.1:$PORT/" relay

echo "ready: http://localhost:$PORT  (Ctrl-C to stop)"
wait
