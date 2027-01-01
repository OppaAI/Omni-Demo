#!/usr/bin/env bash
# launch.sh — start OmniRice, embeddings, optional reranking, and relay.
# Everything lives under this repo's models/ and bin/ (see setup.sh).
# Ctrl-C stops everything it started.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${AIKO_CONFIG:-$ROOT/.env}"
if [ -n "${AIKO_CONFIG:-}" ] && [ ! -f "$CONFIG_FILE" ]; then
    echo "config file not found: $CONFIG_FILE" >&2; exit 1
fi
set -a; [ -f "$CONFIG_FILE" ] && . "$CONFIG_FILE"; set +a

MODELS="${MODELS:-$ROOT/models}"
BIN="${BIN:-$ROOT/bin}"
LLAMA_SERVER="${LLAMA_SERVER:-$BIN/llama/llama-server}"
LLAMA_DEVICE="${LLAMA_DEVICE:-Vulkan1}"
OMNIRICE_BIN="${OMNIRICE_BIN:-$HOME/OmniRice.cpp/build-native/bin/omnirice}"
OMNIRICE_DEVICE="${OMNIRICE_DEVICE:-CUDA0}"
# By default, load the bundle from Omni Demo's own model/ directory.
OMNIRICE_MODEL_DIR="$ROOT/model"
OMNIRICE_BUNDLE="${OMNIRICE_BUNDLE:-$OMNIRICE_MODEL_DIR/omnirice-0.1-e4b-i1-q4_k_m.gguf}"
EMBED_DIR="$MODELS/voyage-4-nano"
PORT="${PORT:-8092}"

PIDS=()
cleanup() {
    trap - EXIT INT TERM
    for pid in "${PIDS[@]:-}"; do kill "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT INT TERM

wait_health() {  # url, name, optional child pid and log path
    local url="$1" name="$2" pid="${3:-}" log="${4:-}"
    for _ in $(seq 1 60); do
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
            echo "$name exited before it became ready." >&2
            if [ -n "$log" ] && [ -f "$log" ]; then
                echo "Last lines of $log:" >&2
                tail -n 15 "$log" >&2
            fi
            exit 1
        fi
        curl -fs -m 2 "$url" >/dev/null 2>&1 && return 0
        sleep 2
    done
    echo "timed out waiting for $name ($url)${log:+; see $log}" >&2
    exit 1
}

if [ ! -x "$OMNIRICE_BIN" ]; then
    echo "OmniRice runtime not found or not executable: $OMNIRICE_BIN" >&2
    exit 1
fi
if [ ! -f "$OMNIRICE_BUNDLE" ]; then
    echo "OmniRice model bundle not found: $OMNIRICE_BUNDLE" >&2
    exit 1
fi
echo "using OmniRice.cpp on $OMNIRICE_DEVICE with bundled Gemma, SenseVoice, and Irodori: $OMNIRICE_BUNDLE"

echo "starting embeddings (Voyage 4 Nano :18062)..."
"$LLAMA_SERVER" \
    -m "$EMBED_DIR/voyage-4-nano-Q8_0.gguf" \
    --embedding --pooling mean -ngl 99 --device "$LLAMA_DEVICE" -c 4096 \
    --port 18062 --host 127.0.0.1 > /tmp/omni-embed.log 2>&1 &
PIDS+=($!)
wait_health "http://127.0.0.1:18062/health" embeddings "${PIDS[-1]}" /tmp/omni-embed.log

RERANKER_DIR="$MODELS/qwen3-reranker"
if [ -f "$RERANKER_DIR/qwen3-reranker-0.6b-q8_0.gguf" ]; then
    echo "starting reranker (Qwen3-Reranker 0.6B :18063)..."
    # Served as a plain chat model: the pair scoring (yes/no logprobs)
    # is done client-side in rerank.py — llama-server's --reranking
    # endpoint builds the wrong prompt for this model family.
    "$LLAMA_SERVER" \
        -m "$RERANKER_DIR/qwen3-reranker-0.6b-q8_0.gguf" \
        -a qwen3-reranker -ngl 99 --device "$LLAMA_DEVICE" -c 4096 -np 8 --jinja \
        --port 18063 --host 127.0.0.1 > /tmp/omni-rerank.log 2>&1 &
    PIDS+=($!)
    wait_health "http://127.0.0.1:18063/health" reranker "${PIDS[-1]}" /tmp/omni-rerank.log
fi

echo "starting relay (http://localhost:$PORT)..."
cd "$ROOT"
./.venv/bin/python relay.py --port "$PORT" &
PIDS+=($!)
wait_health "http://127.0.0.1:$PORT/" relay "${PIDS[-1]}"

echo "ready: http://localhost:$PORT  (Ctrl-C to stop)"
wait
