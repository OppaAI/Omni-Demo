#!/usr/bin/env bash
# setup.sh — install every dependency and put everything under this repo:
#   models/  optional legacy Gemma, embeddings, and reranker models
#   model/   the single OmniRice bundle, containing Gemma, vision,
#            SenseVoice, Irodori, and the bundled Aiko voice
#   bin/     llama-server and the speech.cpp runtime library
# Idempotent: existing files are kept. Overridable via env vars:
#   MODELS, BIN, LLAMA_RELEASE, GEMMA_DIR, EMBED_DIR.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS="${MODELS:-$ROOT/models}"
BIN="${BIN:-$ROOT/bin}"
GEMMA_DIR="${GEMMA_DIR:-$MODELS/gemma-4-12b-uncensored}"
EMBED_DIR="${EMBED_DIR:-$MODELS/voyage-4-nano}"
LLAMA_RELEASE="${LLAMA_RELEASE:-b13708}"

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

# --- speech.cpp runtime library used in-process by OmniRice -------------
mkdir -p "$BIN"
if [ ! -f "$BIN/libspeech.so.4" ]; then
    tmp="$(mktemp -d)"
    curl -fsSL -o "$tmp/speech.zip"         "https://github.com/nyosegawa/speech.cpp/releases/download/v0.20.0/speech-0.20.0-linux-x64-vulkan.zip"
    unzip -o -q "$tmp/speech.zip" -d "$BIN"
    rm -rf "$tmp"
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

# --- .env defaults (do not overwrite an existing .env) -------------------
if [ ! -f "$ROOT/.env" ]; then
    cat > "$ROOT/.env" <<EOF
BRAIN=gemma
GEMMA_URL=http://127.0.0.1:18061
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
MCP_EMAIL_ENABLED=0
IMAP_HOST=
IMAP_PORT=993
IMAP_USERNAME=
IMAP_PASSWORD=
IMAP_FOLDER=INBOX
EOF
    echo "wrote $ROOT/.env"
fi

echo "setup complete (models in $MODELS, binaries in $BIN). Run ./launch.sh"
