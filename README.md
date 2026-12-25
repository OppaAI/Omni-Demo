# Omni Demo — Aiko, local voice companion (no cloud APIs)

Browser mic → relay → **Gemma 4 E4B** (llama.cpp, audio in, tools)
→ **Irodori-TTS PDD4** (speech.cpp C++, Vulkan) her voice → browser.

```
Browser mic --(WS /ws)--> relay.py --(HTTP input_audio)--> Gemma 4 E4B :18061 (llama-server)
                             relay.py <--(text reply)------ tools: check_time, get_weather
                             relay.py --(HTTP /v1/audio/speech)--> Irodori PDD4 :18089 (speech serve)
                             <--(WS: transcript + WAV)----- browser
```

She replies in the language you speak (English/Japanese), with live
time/weather via local tools. Voice reply latency ~1–4s; transcript
streams as she thinks, audio follows per sentence.

## Layout

- `relay.py` — serves the page on :8092, relays mic PCM to the brain,
  speaks the reply with Irodori cloning her recorded voice (`rei`).
  Persona from the system prompt in `load_system_prompt`.
- `index.html` — hold-to-talk page + Three.js avatar (`Aiko.vrm`).
- `mic-worklet.js` — 24 kHz 16-bit mono PCM chunks.
- `setup.sh` — downloads models + builds the voice file, writes `.env`.
- `launch.sh` — starts brain + TTS + relay, Ctrl-C stops all three.
- `run.sh` — relay only (assumes brain/TTS already running).
- `voices/` (local only, gitignored) — Piper test voice for headless tests.

## Installation

Prerequisites: Python 3.12, `ffmpeg`, `curl`, Hugging Face CLI (`hf`),
a llama.cpp build with Vulkan/CUDA (for the brain) — see
[llama.cpp](https://github.com/ggml-org/llama.cpp).

```bash
./setup.sh        # downloads models, speech.cpp binary, her voice; writes .env
./launch.sh       # brain + TTS + relay
```

Or manually:

```bash
# 1. Brain models (Gemma 4 E4B, Q4_0 + mmproj)
hf download ggml-org/gemma-4-E4B-it-GGUF \
  gemma-4-E4B-it-Q4_0.gguf mmproj-gemma-4-E4B-it-Q8_0.gguf \
  --local-dir ~/Downloads/models/gemma-4-e4b

# 2. TTS: speech.cpp binary (release zip) + PDD4 GGUF
hf download sakasegawa/Irodori-TTS-v5-Small-PDD-4step-GGUF \
  Irodori-TTS-1.3B-PDD-4step-v5-Q4_K.gguf \
  --local-dir ~/speech-cpp/models

# 3. Her voice from a reference recording (<=120 s; trimmed copy if needed)
speech voice irodori-tts-v5-pdd4 ~/Aiko-chan/assets/rei.wav rei.voice.gguf

# 4. Python env for the relay
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt faster-whisper
```

## Run

```bash
./launch.sh       # starts all three, prints http://localhost:8092
```

Manual:

```bash
# 1. brain
~/llama.cpp-upstream/build/bin/llama-server \
  -m ~/Downloads/models/gemma-4-e4b/gemma-4-E4B-it-Q4_0.gguf \
  --mmproj ~/Downloads/models/gemma-4-e4b/mmproj-gemma-4-E4B-it-Q8_0.gguf \
  -ngl 99 -c 8192 --flash-attn on --jinja \
  --cache-type-k q8_0 --cache-type-v q8_0 --port 18061 --host 127.0.0.1

# 2. her voice (Irodori C++)
~/speech-cpp/bin/speech serve \
  ~/speech-cpp/models/Irodori-TTS-1.3B-PDD-4step-v5-Q4_K.gguf \
  --add-voice rei=~/speech-cpp/models/rei.voice.gguf \
  --port 18089 --host 127.0.0.1

# 3. relay
cd ~/omni-demo && ./.venv/bin/python relay.py --port 8092
```

Open http://localhost:8092, hold the mic button, talk, release.

## Memory

`memory.py` adds local layered memory (SQLite `memory.db`, gitignored):
working (last 7 chunks), episodic, semantic (facts/preferences), entity
graph, procedural (skills), prospective (reminders). Recall follows
the Aiko-chan shape, kept light: vector + FTS5/BM25 keyword +
entity-graph spreading passes fused with reciprocal-rank fusion (plus
emotion/salience and recency), then a temporal rerank that pulls
strong hits newest-first; top 5 injected before the brain replies,
each turn saved after the reply. No cross-encoder is required (an
optional reranker callable can be injected into `MemoryStore`). Embeddings use
voyage-4-nano when `voyageai` + `VOYAGE_API_KEY` are present, else a
local hashing embedding (stdlib only, nothing leaves the machine).
Disable with `MEMORY_ENABLED=0`, move with `MEMORY_DB=path` in `.env`.
Nightly consolidation (episodic -> semantic):
`python3 memory.py --consolidate`. Tests: `python3 -m pytest tests/`.

Optional background LLM extraction (off by default): set
`MEMORY_EXTRACT_URL` + `MEMORY_EXTRACT_MODEL` in `.env` to a local
OpenAI-compatible endpoint (the brain's llama-server works, or a small
model). Each turn is queued after the reply and extracted on a worker
thread during/after TTS, never blocking the reply: facts/preferences
-> semantic, people/things -> entity graph, how-to -> procedural,
reminders -> prospective, with emotion/salience scores. Episodic stays
the raw immutable source; duplicates are ignored, failures are logged
and leave the turn unextracted.

## TTS backend note

The current voice path is **Irodori-TTS v5 PDD4 via speech.cpp**
(C++ ggml, Vulkan/CPU — no PyTorch). The relay also keeps a 

## Credits / thanks

- **Google DeepMind** — Gemma 4 models (weights under the Gemma Terms of Use).
- **Aratako** — [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) (MIT code; see model cards for weight terms) and the Semantic-DACVAE codec.
- **nyosegawa** — [speech.cpp](https://github.com/nyosegawa/speech.cpp) (MIT), the C++/ggml Irodori runtime used here.
- **DeNA** — PDD distilled Irodori v5 checkpoints.
- **ggml-org** — [llama.cpp](https://github.com/ggml-org/llama.cpp) brain runtime.
- **mmnga** — [mio-tts-cpp](https://github.com/mmnga/mio-tts-cpp) (MIT), the previous voice path.

This relay code is released under the Apache License 2.0 (see `LICENSE`).
Model weights are **not** in this repo and remain under their own terms.
