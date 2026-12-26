#!/usr/bin/env bash
# launch.sh — start brain (Gemma 4 12B :18061) + embeddings (Voyage :18062)
# + her voice (ZONOS3 or Irodori :18089) + relay (:8092).
# Everything lives under this repo's models/ and bin/ (see setup.sh).
# Ctrl-C stops everything it started.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
set -a; [ -f "$ROOT/.env" ] && . "$ROOT/.env"; set +a

MODELS="${MODELS:-$ROOT/models}"
BIN="${BIN:-$ROOT/bin}"
LLAMA_SERVER="${LLAMA_SERVER:-$BIN/llama/llama-server}"
LLAMA_DEVICE="${LLAMA_DEVICE:-CUDA1}"
SPEECH_DEVICE="${SPEECH_DEVICE:-Vulkan1}"
GEMMA_DIR="${GEMMA_DIR:-$MODELS/gemma-4-12b-uncensored}"
EMBED_DIR="$MODELS/voyage-4-nano"
IRODORI_DIR="$MODELS/irodori"
ZONOS_DIR="$MODELS/zonos3/gguf"
ZONOS_SRC="${ZONOS_SRC:-$(dirname "$ROOT")/zonos3-src}"
ZONOS_SERVER="${ZONOS_SERVER:-$ZONOS_SRC/servers/ggml/build-cuda/zonos3-server}"
ZONOS_CUDA_VISIBLE_DEVICES="${ZONOS3_CUDA_VISIBLE_DEVICES:-1}"
TTS_BACKEND="${TTS_BACKEND:-zonos3}"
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

GEMMA_EXTERNAL="${GEMMA_EXTERNAL:-0}"
GEMMA_HEALTH_URL="${GEMMA_URL:-http://127.0.0.1:18061}/health"
if [ "$GEMMA_EXTERNAL" = "1" ]; then
    echo "using external Gemma brain ($GEMMA_URL)..."
    wait_health "$GEMMA_HEALTH_URL" gemma
else
    echo "starting Gemma 4 12B uncensored brain (:18061)..."
    "$LLAMA_SERVER" \
        -m "$GEMMA_DIR/gemma-4-12B-it-uncensored-Q4_K_M.gguf" \
        --mmproj "$GEMMA_DIR/mmproj-BF16.gguf" \
        -ngl 99 -c 8192 --flash-attn on --jinja \
        --cache-type-k q8_0 --cache-type-v q8_0 \
        --port 18061 --host 127.0.0.1 > /tmp/omni-gemma.log 2>&1 &
    PIDS+=($!)
    wait_health "http://127.0.0.1:18061/health" gemma "${PIDS[-1]}" /tmp/omni-gemma.log
fi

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

if [ "$TTS_BACKEND" = "zonos3" ]; then
    echo "starting ZONOS3 TTS with steering (:18089)..."
    ZONOS_GGML_DIR="$(dirname "$ZONOS_SERVER")/ggml/src"
    LD_LIBRARY_PATH="$ZONOS_GGML_DIR:$ZONOS_GGML_DIR/ggml-cuda${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    CUDA_VISIBLE_DEVICES="$ZONOS_CUDA_VISIBLE_DEVICES" \
        "$ZONOS_SERVER" "$ZONOS_DIR/backbone-ptq.gguf" \
        --gpu --steer "$ZONOS_DIR/steer.gguf" \
        --port 18089 --host 127.0.0.1 > /tmp/omni-tts.log 2>&1 &
    TTS_HEALTH_URL="http://127.0.0.1:18089/v2/health"
elif [ "$TTS_BACKEND" = "irodori" ]; then
    echo "starting her voice (Irodori v5 :18089)..."
    LD_LIBRARY_PATH="$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        "$BIN/speech" serve \
        "$IRODORI_DIR/Irodori-TTS-1.3B-v5-Q8_0.gguf" \
        --add-voice aiko="$IRODORI_DIR/aiko.voice.gguf" \
        --device "$SPEECH_DEVICE" \
        --port 18089 --host 127.0.0.1 > /tmp/omni-tts.log 2>&1 &
    TTS_HEALTH_URL="http://127.0.0.1:18089/health"
else
    echo "unsupported TTS_BACKEND=$TTS_BACKEND (use zonos3 or irodori)" >&2
    exit 1
fi
PIDS+=($!)
wait_health "$TTS_HEALTH_URL" "$TTS_BACKEND TTS" "${PIDS[-1]}" /tmp/omni-tts.log

echo "starting relay (http://localhost:$PORT)..."
cd "$ROOT"
./.venv/bin/python relay.py --port "$PORT" &
PIDS+=($!)
wait_health "http://127.0.0.1:$PORT/" relay "${PIDS[-1]}"

echo "ready: http://localhost:$PORT  (Ctrl-C to stop)"
wait
