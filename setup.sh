#!/usr/bin/env bash
# setup.sh — download models, install speech.cpp, build her voice, write .env.
# Idempotent: existing files are kept. Paths overridable via env vars.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEMMA_DIR="${GEMMA_DIR:-$HOME/Downloads/models/gemma-4-e4b}"
SPEECH_DIR="${SPEECH_DIR:-$HOME/speech-cpp}"
REI_WAV="${REI_WAV:-$HOME/Aiko-chan/assets/rei.wav}"

for tool in python3 ffmpeg curl hf unzip; do
    command -v "$tool" >/dev/null || { echo "missing prerequisite: $tool" >&2; exit 1; }
done

# --- brain models (Gemma 4 E4B) ---
mkdir -p "$GEMMA_DIR"
if [ ! -f "$GEMMA_DIR/gemma-4-E4B-it-Q4_0.gguf" ]; then
    hf download ggml-org/gemma-4-E4B-it-GGUF \
        gemma-4-E4B-it-Q4_0.gguf mmproj-gemma-4-E4B-it-Q8_0.gguf \
        --local-dir "$GEMMA_DIR"
fi

# --- TTS: speech.cpp binary + PDD4 model ---
mkdir -p "$SPEECH_DIR/bin" "$SPEECH_DIR/models"
if [ ! -x "$SPEECH_DIR/bin/speech" ]; then
    curl -sL -o /tmp/speech-vulkan.zip \
        "https://github.com/nyosegawa/speech.cpp/releases/download/v0.20.0/speech-0.20.0-linux-x64-vulkan.zip"
    unzip -o -q /tmp/speech-vulkan.zip -d "$SPEECH_DIR/bin"
fi
if [ ! -f "$SPEECH_DIR/models/Irodori-TTS-1.3B-PDD-4step-v5-Q4_K.gguf" ]; then
    hf download sakasegawa/Irodori-TTS-v5-Small-PDD-4step-GGUF \
        Irodori-TTS-1.3B-PDD-4step-v5-Q4_K.gguf \
        --local-dir "$SPEECH_DIR/models"
fi

# --- her voice (<=120 s reference; original file never modified) ---
if [ ! -f "$SPEECH_DIR/models/rei.voice.gguf" ]; then
    [ -f "$REI_WAV" ] || { echo "reference voice not found: $REI_WAV" >&2; exit 1; }
    DUR="$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$REI_WAV")"
    SRC="$REI_WAV"
    if awk -v d="$DUR" 'BEGIN{exit !(d>120)}'; then
        SRC="$SPEECH_DIR/models/rei_trim.wav"
        ffmpeg -y -v error -i "$REI_WAV" -t 100 "$SRC"
        echo "reference is ${DUR}s > 120s cap - using a 100s trimmed copy (original untouched)"
    fi
    "$SPEECH_DIR/bin/speech" voice irodori-tts-v5-pdd4 "$SRC" \
        "$SPEECH_DIR/models/rei.voice.gguf"
fi

# --- python env ---
if [ ! -x "$ROOT/.venv/bin/python" ]; then
    python3 -m venv "$ROOT/.venv"
    "$ROOT/.venv/bin/pip" install -q -r "$ROOT/requirements.txt" faster-whisper
fi

# --- .env defaults ---
if [ ! -f "$ROOT/.env" ]; then
    cat > "$ROOT/.env" <<'EOF'
BRAIN=gemma
GEMMA_URL=http://127.0.0.1:18061
TTS=irodori
IRODORI_URL=http://127.0.0.1:18089
IRODORI_VOICE=rei
MIOTTS_URL=http://127.0.0.1:18089
MIOTTS_REF=aiko
PORT=8092
EOF
    echo "wrote $ROOT/.env"
fi

echo "setup complete. Run ./launch.sh"
