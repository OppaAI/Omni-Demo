# Omni Demo — Aiko, local voice companion (no cloud APIs)

Browser mic → relay → **Gemma 4 E4B** (llama.cpp, audio in, tools)
→ **Irodori-TTS v5** (speech.cpp C++, Vulkan) her voice → browser.
Speech input is transcribed locally with **SenseVoice** so every turn shows
what you said next to Aiko's reply.

```
Browser mic --(WS /ws)--> relay.py --(HTTP input_audio)--> Gemma 4 E4B :18061 (llama-server)
                             ├─ SenseVoice (local ASR) -> user transcript bubble + language/tool routing
                             ├─ memory.py (SQLite FTS5/graph) + knowledge.py (Markdown/Obsidian)
                             ├─ tools: check_time, get_weather, search_knowledge
                             └─(HTTP /v1/audio/speech)--> Irodori v5 :18089 (speech serve)
                             <--(WS: heard + transcript + WAV)--- browser
```

She replies in the language you speak (Japanese/English), with live
time/weather via local tools and company/visitor answers from her local
knowledge base. Transcript streams as she thinks, audio follows per sentence.

## Layout

- `relay.py` — serves the page on :8092, transcribes the mic with
  SenseVoice, relays audio to Gemma, speaks the reply with Irodori using the
  `aiko` voice profile, runs tools/memory/knowledge.
- `SOUL.md` — her persona and delivery-tag menu (loaded from the repo;
  `USER_NAME` is substituted from `.env`).
- `memory.py` — local layered memory (SQLite, stdlib only).
- `knowledge.py` — local Markdown/Obsidian knowledge base (stdlib only).
- `knowledge/` — drop Markdown notes here, or point `KNOWLEDGE_DIR` in `.env`
  at an Obsidian vault.
- `index.html` — hold-to-talk page + Three.js avatar (`Aiko.vrm`). Your
  transcript appears in a blue bubble, Aiko's reply in a purple one.
- `mic-worklet.js` — 24 kHz 16-bit mono PCM chunks.
- `setup.sh` — installs system/Python dependencies, downloads all weights
  into `models/`, puts binaries in `bin/`, builds the `aiko` voice profile,
  writes `.env`.
- `launch.sh` — starts brain + TTS + relay, Ctrl-C stops all three.
- `run.sh` — relay only (assumes brain/TTS already running).
- `models/`, `bin/`, `.venv/`, `.env`, `memory.db` — local only, gitignored.

## Installation

Prerequisites (installed automatically via apt when missing): Python 3.12 +
venv, `ffmpeg`, `curl`, `unzip`, `git`, `cmake`, `make`, `g++`.

```bash
./setup.sh        # installs deps, downloads models to models/, builds bin/, writes .env
./launch.sh       # brain + TTS + relay
```

Everything needed at runtime lives inside this repo:

```
models/gemma-4-e4b/gemma-4-E4B-it-Q4_0.gguf
models/gemma-4-e4b/mmproj-gemma-4-E4B-it-Q8_0.gguf
models/irodori/Irodori-TTS-1.3B-v5-Q8_0.gguf
models/irodori/aiko.voice.gguf
models/sensevoice/sense-voice-small-q8_0.gguf
models/aiko.wav                 # reference recording (not in git)
bin/llama/llama-server
bin/speech (+ libspeech.so)
bin/sense-voice-main
```

The voice profile is built from a reference recording at `models/aiko.wav`
(<=120 s; a trimmed copy is used if longer). To use a different recording:

```bash
REF_WAV=/path/to/recording.wav ./setup.sh
```

## Run

```bash
./launch.sh       # starts all three, prints http://localhost:8092
```

Manual:

```bash
# 1. brain
./bin/llama/llama-server \
  -m models/gemma-4-e4b/gemma-4-E4B-it-Q4_0.gguf \
  --mmproj models/gemma-4-e4b/mmproj-gemma-4-E4B-it-Q8_0.gguf \
  -ngl 99 -c 8192 --flash-attn on --jinja \
  --cache-type-k q8_0 --cache-type-v q8_0 --port 18061 --host 127.0.0.1

# 2. her voice (Irodori v5, speech.cpp)
LD_LIBRARY_PATH=bin ./bin/speech serve \
  models/irodori/Irodori-TTS-1.3B-v5-Q8_0.gguf \
  --add-voice aiko=models/irodori/aiko.voice.gguf \
  --port 18089 --host 127.0.0.1

# 3. relay
./.venv/bin/python relay.py --port 8092
```

Open http://localhost:8092, hold the mic button, talk, release. Your words
appear via SenseVoice in the right-hand bubble; Aiko answers in the left one.

## Memory

`memory.py` adds local layered memory (SQLite `memory.db`, gitignored):
working (last 7 chunks), episodic, semantic (facts/preferences), entity
graph, procedural (skills), prospective (reminders). Recall follows the
Aiko-chan shape, kept light: vector + FTS5/BM25 keyword + entity-graph
spreading passes fused with reciprocal-rank fusion (plus emotion/salience
and recency), then a temporal rerank that pulls strong hits newest-first;
top 5 injected before the brain replies, each turn saved after the reply.

**Dependencies:** none beyond Python's stdlib — SQLite with FTS5 ships with
Python 3.12, and embeddings are a local hashing embedder (no cloud, no
model download, no pip package). `setup.sh` checks FTS5 support at install
time. Disable with `MEMORY_ENABLED=0`, move with `MEMORY_DB=path` in `.env`.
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

## Knowledge base

`knowledge.py` indexes Markdown notes locally (an Obsidian vault works
as-is: frontmatter, `[[wikilinks]]`, nested folders; `.obsidian/` is
ignored). Put notes in `knowledge/` or set `KNOWLEDGE_DIR=/path/to/vault`
in `.env`. Notes can be English or Japanese, one topic per file or heading:

```markdown
---
title: Visitor Info
tags: [hours, parking]
---

# Opening hours
Monday to Friday, 9:00-18:00.

# Parking
Free visitor parking behind the building.
```

- Every turn automatically injects the top matching excerpts into her
  prompt, and Gemma can also call the `search_knowledge` tool for company,
  visitor, hours, or policy questions. She is told to answer only from the
  results and say when the knowledge doesn't cover something.
- Add or edit notes while running — the index notices file changes and
  reloads automatically (no restart needed).
- Try retrieval from the CLI:
  `./.venv/bin/python knowledge.py "visitor parking"`
- Disable with `KNOWLEDGE_ENABLED=0`. No extra packages are required
  (stdlib only, works in English and Japanese).

## TTS backend note

The current voice path is **Irodori-TTS v5 Q8_0 via speech.cpp**
(C++ ggml, Vulkan/CPU — no PyTorch), full 40-step sampling for stable
voice identity, `aiko` voice cloned from her reference recording.

## Credits / thanks

- **Google DeepMind** — Gemma 4 models (weights under the Gemma Terms of Use).
- **Aratako** — [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) (MIT code; see model cards for weight terms) and the Semantic-DACVAE codec.
- **nyosegawa** — [speech.cpp](https://github.com/nyosegawa/speech.cpp) (MIT), the C++/ggml Irodori runtime used here.
- **ggml-org** — [llama.cpp](https://github.com/ggml-org/llama.cpp) brain runtime.
- **lovemefan** — [SenseVoice.cpp](https://github.com/lovemefan/SenseVoice.cpp) and the GGUF conversions used for local ASR (SenseVoice model by FunAudioLLM/Alibaba).

This relay code is released under the Apache License 2.0 (see `LICENSE`).
Model weights are **not** in this repo and remain under their own terms.
