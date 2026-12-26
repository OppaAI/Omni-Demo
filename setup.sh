#!/usr/bin/env bash
# setup.sh — install every dependency and put everything under this repo:
#   models/  brain (Gemma 4 12B), embeddings (Voyage 4 Nano), voice
#            (Irodori v5 Q8 + ZONOS3), voice profile (aiko.voice.gguf), ASR
#            (SenseVoice) and the voice reference wav
#   bin/     llama-server, speech (speech.cpp), sense-voice-main
#   ../zonos3-src/ ZONOS3 source/build checkout (kept outside this repo)
# Idempotent: existing files are kept. Overridable via env vars:
#   MODELS, BIN, ZONOS_SRC, REF_WAV, SPEECH_VERSION, LLAMA_RELEASE,
#   GEMMA_DIR, EMBED_DIR.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS="${MODELS:-$ROOT/models}"
BIN="${BIN:-$ROOT/bin}"
GEMMA_DIR="${GEMMA_DIR:-$MODELS/gemma-4-12b-uncensored}"
EMBED_DIR="${EMBED_DIR:-$MODELS/voyage-4-nano}"
IRODORI_DIR="$MODELS/irodori"
SENSEVOICE_DIR="$MODELS/sensevoice"
ZONOS_DIR="$MODELS/zonos3"
ZONOS_SRC="${ZONOS_SRC:-$(dirname "$ROOT")/zonos3-src}"
REF_WAV="${REF_WAV:-$MODELS/aiko.wav}"
SPEECH_VERSION="${SPEECH_VERSION:-0.20.0}"
LLAMA_RELEASE="${LLAMA_RELEASE:-b13708}"
ZONOS_CUDA_ARCH="${ZONOS_CUDA_ARCH:-86}"

# --- system prerequisites (install via apt when missing) ----------------
missing=()
need_cmd() {
    local cmd="$1" pkg="$2"
    command -v "$cmd" >/dev/null 2>&1 || missing+=("$pkg")
}
need_cmd python3 python3
need_cmd curl curl
need_cmd unzip unzip
need_cmd git git
need_cmd cmake cmake
need_cmd make make
need_cmd g++ g++
need_cmd cargo cargo
need_cmd ffmpeg ffmpeg
need_cmd ffprobe ffmpeg
if ! python3 -c 'import venv' >/dev/null 2>&1; then
    missing+=("python3-venv")
fi
if [ "${#missing[@]}" -gt 0 ]; then
    mapfile -t pkgs < <(printf '%s\n' "${missing[@]}" | sort -u)
    if command -v apt-get >/dev/null 2>&1; then
        SUDO=""
        [ "$(id -u)" -ne 0 ] && SUDO="sudo"
        echo "installing system packages: ${pkgs[*]}"
        $SUDO apt-get update -qq
        $SUDO apt-get install -y -qq "${pkgs[@]}"
    else
        echo "missing prerequisites: ${pkgs[*]} (install them with your package manager)" >&2
        exit 1
    fi
fi

# --- python env (relay + huggingface downloader) ------------------------
if [ ! -x "$ROOT/.venv/bin/python" ]; then
    python3 -m venv "$ROOT/.venv"
fi
"$ROOT/.venv/bin/python" -m pip install -q --upgrade pip >/dev/null 2>&1 || true
"$ROOT/.venv/bin/python" -m pip install -q -r "$ROOT/requirements.txt"
if ! "$ROOT/.venv/bin/python" -m pip show huggingface_hub >/dev/null 2>&1; then
    "$ROOT/.venv/bin/python" -m pip install -q huggingface_hub
fi
HF="$ROOT/.venv/bin/hf"
if [ ! -x "$HF" ]; then
    echo "hf CLI not found in .venv (huggingface_hub install failed?)" >&2
    exit 1
fi

# Memory/knowledge index uses Python's stdlib sqlite3 (FTS5) plus the
# sqlite-vec extension (installed from requirements.txt) for vector KNN.
"$ROOT/.venv/bin/python" - <<'PY'
import sqlite3
import sqlite_vec
db = sqlite3.connect(":memory:")
db.enable_load_extension(True)
sqlite_vec.load(db)
db.enable_load_extension(False)
db.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
db.execute("CREATE VIRTUAL TABLE v USING vec0(e float[2] distance_metric=cosine)")
print(f"memory/knowledge: sqlite {sqlite3.sqlite_version} + FTS5 + "
      f"sqlite-vec {db.execute('select vec_version()').fetchone()[0]}")
PY

# --- brain models: Gemma 4 12B uncensored -------------------------------
mkdir -p "$GEMMA_DIR"
if [ ! -f "$GEMMA_DIR/gemma-4-12B-it-uncensored-Q4_K_M.gguf" ]; then
    "$HF" download TrevorJS/gemma-4-12B-it-uncensored-GGUF \
        gemma-4-12B-it-uncensored-Q4_K_M.gguf \
        --local-dir "$GEMMA_DIR"
fi
# The TrevorJS quant repo does not publish an mmproj. Use the compatible
# Gemma 4 12B vision projector from Unsloth's original instruct GGUF repo.
if [ ! -f "$GEMMA_DIR/mmproj-BF16.gguf" ]; then
    "$HF" download unsloth/gemma-4-12b-it-GGUF mmproj-BF16.gguf \
        --local-dir "$GEMMA_DIR"
fi

# --- embedding model: Voyage 4 Nano (local, for memory + knowledge) ------
mkdir -p "$EMBED_DIR"
if [ ! -f "$EMBED_DIR/voyage-4-nano-Q8_0.gguf" ]; then
    "$HF" download MongoDB/voyage-4-nano-GGUF \
        voyage-4-nano-Q8_0.gguf --local-dir "$EMBED_DIR"
fi

# --- reranker: Qwen3-Reranker 0.6B Q8 (local, for memory + knowledge) -----
RERANKER_DIR="$MODELS/qwen3-reranker"
mkdir -p "$RERANKER_DIR"
if [ ! -f "$RERANKER_DIR/qwen3-reranker-0.6b-q8_0.gguf" ]; then
    "$HF" download dean2155/Qwen3-Reranker-0.6B-Q8_0-GGUF \
        qwen3-reranker-0.6b-q8_0.gguf --local-dir "$RERANKER_DIR"
fi

# --- TTS: speech.cpp binary + Irodori v5 Q8_0 ----------------------------
mkdir -p "$BIN" "$IRODORI_DIR" "$SENSEVOICE_DIR"
if [ ! -x "$BIN/speech" ]; then
    tmp="$(mktemp -d)"
    curl -fsSL -o "$tmp/speech.zip" \
        "https://github.com/nyosegawa/speech.cpp/releases/download/v${SPEECH_VERSION}/speech-${SPEECH_VERSION}-linux-x64-vulkan.zip"
    unzip -o -q "$tmp/speech.zip" -d "$BIN"
    rm -rf "$tmp"
fi
if [ ! -f "$IRODORI_DIR/Irodori-TTS-1.3B-v5-Q8_0.gguf" ]; then
    "$HF" download sakasegawa/Irodori-TTS-v5-Small-GGUF \
        Irodori-TTS-1.3B-v5-Q8_0.gguf \
        --local-dir "$IRODORI_DIR"
fi

# --- her voice profile (built once from a <=120 s reference recording) --
if [ ! -f "$IRODORI_DIR/aiko.voice.gguf" ]; then
    if [ ! -f "$REF_WAV" ]; then
        echo "voice reference not found: $REF_WAV" >&2
        echo "put her reference recording there or run: REF_WAV=/path/to/recording.wav ./setup.sh" >&2
        exit 1
    fi
    DUR="$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$REF_WAV")"
    SRC="$REF_WAV"
    if awk -v d="$DUR" 'BEGIN{exit !(d>120)}'; then
        SRC="$IRODORI_DIR/aiko_trim.wav"
        ffmpeg -y -v error -i "$REF_WAV" -t 100 "$SRC"
        echo "reference is ${DUR}s > 120s cap - using a 100s trimmed copy (original untouched)"
    fi
    LD_LIBRARY_PATH="$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        "$BIN/speech" voice "$IRODORI_DIR/Irodori-TTS-1.3B-v5-Q8_0.gguf" \
        "$SRC" "$IRODORI_DIR/aiko.voice.gguf"
fi

# --- ASR: SenseVoice binary + model (local, for user transcripts) --------
if [ ! -x "$BIN/sense-voice-main" ]; then
    src="$ROOT/build/SenseVoice.cpp"
    if [ ! -d "$src/.git" ]; then
        mkdir -p "$ROOT/build"
        git clone --depth 1 https://github.com/lovemefan/SenseVoice.cpp.git "$src"
    fi
    git -C "$src" submodule update --init --recursive --depth 1
    cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$src/build" -j "$(nproc)"
    built="$(find "$src/build" -type f -name sense-voice-main | head -n 1)"
    install -m 0755 "$built" "$BIN/sense-voice-main"
fi
if [ ! -f "$SENSEVOICE_DIR/sense-voice-small-q8_0.gguf" ]; then
    "$HF" download lovemefan/sense-voice-gguf \
        sense-voice-small-q8_0.gguf --local-dir "$SENSEVOICE_DIR"
fi

# --- brain runtime: llama-server ----------------------------------------
if [ ! -x "$BIN/llama/llama-server" ]; then
    if [ -x "$HOME/llama.cpp-upstream/build/bin/llama-server" ]; then
        ln -sfn "$HOME/llama.cpp-upstream/build/bin" "$BIN/llama"
    else
        mkdir -p "$BIN/llama"
        curl -fsSL \
            "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_RELEASE}/llama-${LLAMA_RELEASE}-bin-ubuntu-vulkan-x64.tar.gz" \
            | tar xz -C "$BIN/llama" --strip-components=1
    fi
fi

# --- ZONOS3 native TTS runtime with voice/emotion steering ---------------
ZONOS_BUILD="$ZONOS_SRC/servers/ggml/build-cuda"
ZONOS_SERVER="$ZONOS_BUILD/zonos3-server"
if [ ! -x "$ZONOS_SERVER" ]; then
    if [ ! -d "$ZONOS_SRC/.git" ]; then
        git clone --depth 1 https://github.com/Zyphra/ZONOS3-Mini.git \
            "$ZONOS_SRC"
    fi
    git -C "$ZONOS_SRC" submodule update --init \
        servers/ggml/ggml third_party/zyphra-textnorm
    cmake -S "$ZONOS_SRC/servers/ggml" -B "$ZONOS_BUILD" \
        -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="$ZONOS_CUDA_ARCH"
    cmake --build "$ZONOS_BUILD" --target zonos3-server -j 2
fi
mkdir -p "$ZONOS_DIR"
for file in gguf/backbone-ptq.gguf gguf/zac-keep2.gguf \
            gguf/spk-encoder.gguf gguf/steer.gguf; do
    if [ ! -f "$ZONOS_DIR/$file" ]; then
        "$HF" download Zyphra/ZONOS3-Mini "$file" \
            --local-dir "$ZONOS_DIR"
    fi
done

# --- .env defaults (do not overwrite an existing .env) -------------------
if [ ! -f "$ROOT/.env" ]; then
    cat > "$ROOT/.env" <<EOF
BRAIN=gemma
GEMMA_URL=http://127.0.0.1:18061
TTS_BACKEND=zonos3
ZONOS3_URL=http://127.0.0.1:18089
ZONOS3_REFERENCE_WAV=$REF_WAV
ZONOS3_LANGUAGE=en_us
ZONOS3_CONTROLS=
ZONOS3_CUDA_VISIBLE_DEVICES=1
IRODORI_URL=http://127.0.0.1:18089
IRODORI_VOICE=aiko
EMBED_URL=http://127.0.0.1:18062
EMBED_MODEL=voyage-4-nano
RERANK_URL=http://127.0.0.1:18063
RERANK_MODEL=qwen3-reranker
PORT=8092
SOUL_FILE=$ROOT/SOUL.md
KNOWLEDGE_DIR=$ROOT/knowledge
KNOWLEDGE_DB=$ROOT/knowledge.db
# Background memory extraction reuses the local Gemma server.
MEMORY_EXTRACT_URL=http://127.0.0.1:18061
MEMORY_EXTRACT_MODEL=gemma-4-12B-it-uncensored
MEMORY_EXTRACT_MAX_TOKENS=512
EOF
    echo "wrote $ROOT/.env"
fi

echo "setup complete (models in $MODELS, binaries in $BIN). Run ./launch.sh"
