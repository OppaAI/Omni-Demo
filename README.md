# Omni Demo — Aiko, local voice companion (no cloud APIs)

Browser mic → relay → **OmniRice E4B** (OmniRice.cpp, local text and vision, tools)
→ **Irodori TTS** her voice → browser.
Speech input is transcribed locally with **SenseVoice** so every turn shows
what you said next to Aiko's reply.

```
Browser mic --(WS /ws)--> relay.py --(persistent local worker)--> OmniRice.cpp (OmniRice E4B)
                             ├─ SenseVoice (local ASR) -> user transcript bubble + language/tool routing
                             ├─ memory.py (memory.db: SQLite FTS5/graph) + knowledge.py (knowledge.db: Obsidian Markdown)
                             ├─ embeddings.py --> Voyage 4 Nano :18062 (llama-server, 2048-dim)
                             ├─ rerank.py --> Qwen3-Reranker 0.6B Q8 :18063 (llama-server, yes/no logprob scoring)
                             ├─ tools: check_time, get_weather, search_knowledge
                             └─ Irodori TTS :18089
                             <--(WS: heard + transcript + WAV)--- browser
```

She replies in the language you speak (Japanese/English), with live
time/weather via local tools and company/visitor answers from her local
knowledge base. Transcript streams as she thinks, audio follows per sentence.

## Layout

- `relay.py` — serves the page on :8092, transcribes the mic with
  SenseVoice, relays audio to Gemma, speaks the reply with the selected TTS
  backend, runs tools/memory/knowledge.
- `SOUL.md` — her persona and delivery-tag menu (loaded from the repo;
  `USER_NAME` is substituted from `.env`).
- `USER.md` — optional local profile for facts and preferences about you;
  loaded alongside `SOUL.md` at startup and gitignored. Set `USER_FILE` in
  `.env` to use a different profile. Restart the relay after editing it.
- `memory.py` — local layered personal memory (`memory.db`, SQLite + FTS5).
- `embeddings.py` — shared local embedder: Voyage 4 Nano via `EMBED_URL`,
  with hashing fallback when the embedding server is down.
- `rerank.py` — optional local cross-encoder client for memory/KB recall
  (Qwen3-Reranker 0.6B Q8 via `RERANK_URL`; graceful fallback when down).
- `knowledge.py` — curated Markdown/Obsidian archive (`knowledge.db`,
  SQLite + FTS5 + sqlite-vec, same embedding stack as memory).
- `knowledge/` — drop Markdown notes here, or point `KNOWLEDGE_DIR` in `.env`
  at an Obsidian vault.
- `index.html` — hands-free conversation page + Three.js avatar (`Aiko.vrm`). Your
  transcript appears in a blue bubble, Aiko's reply in a purple one.
- `mic-worklet.js` — 24 kHz 16-bit mono PCM chunks.
- `emotion.mjs` — maps Aiko's reply emojis and delivery tags to her VRM
  expressions, blending them with her existing blinking and lip sync.
- `setup.sh` — installs system/Python dependencies, downloads all weights
  into `models/`, puts binaries in `bin/`, builds the `aiko` voice profile,
  and writes `.env`.
- `launch.sh` — starts brain + embeddings + TTS + relay, Ctrl-C stops all.
- `run.sh` — relay only (assumes brain/embeddings/TTS already running).
- `models/`, `bin/`, `.venv/`, `.env`, `memory.db`, `knowledge.db` — local
  only, gitignored.

## Installation

Prerequisites (installed automatically via apt when missing): Python 3.12 +
venv, `ffmpeg`, `curl`, `unzip`, `git`, `cmake`, `make`, `g++`.

```bash
./setup.sh        # installs deps, downloads models to models/, builds bin/, writes .env
./launch.sh       # brain + embeddings + TTS + relay
```

Models and app binaries live inside this repo:

```
models/gemma-4-12b-uncensored/gemma-4-12B-it-uncensored-Q4_K_M.gguf
models/gemma-4-12b-uncensored/mmproj-BF16.gguf
models/voyage-4-nano/voyage-4-nano-Q8_0.gguf
models/qwen3-reranker/qwen3-reranker-0.6b-q8_0.gguf
models/irodori/Irodori-TTS-1.3B-v5-Q8_0.gguf
models/irodori/aiko.voice.gguf
models/sensevoice/sense-voice-small-q8_0.gguf
models/aiko.wav                 # reference recording (not in git)
bin/llama/llama-server
bin/speech (+ libspeech.so)
bin/sense-voice-main
```

The uncensored GGUF repository does not include an image projector. Setup
downloads `mmproj-BF16.gguf` from Unsloth's Gemma 4 12B Instruct GGUF repo;
the projector is compatible with the uncensored text weights. Use a
llama.cpp build from 2026-06-04 or newer for Gemma 4 Unified support.

Set `AIKO_TIMEZONE=America/Vancouver` in `.env` to use Vancouver's local time
for date and time questions, including daylight saving time. If unset, Aiko
uses the computer's local timezone. Restart the relay after changing it.

Set `ASR_LANGUAGE=en` in `.env` to recognize English, `ja` for Japanese,
or `auto` to detect the spoken language. Your existing `.env` takes precedence;
restart the relay after changing it. Auto detection can misidentify short or
noisy speech, so use the language selector in the conversation controls to
choose English or Japanese for the next turn. “Default” uses `.env`; “Auto”
attempts detection. The selector does not alter the transcript or `.env`.
The terminal reports the configured and detected language for each turn without
logging the transcript. If SenseVoice fails, its error is printed there.

After Aiko bows, the demo starts the conversation automatically, requests microphone permission, and greets you. If the browser blocks automatic audio, click the microphone icon (**Enable microphone and sound**) and grant permission. A microphone control appears while she is listening. Pause for about 2.5 seconds to send a turn. Speaking during
a reply stops its playback and starts a new turn. Click the microphone icon to mute voice input; click it again to resume. The browser is asked to enable echo cancellation,
noise suppression and automatic gain control; actual support depends on your
browser and audio device. Headphones can reduce false interruptions from speakers.
The simple level-based speech detector can be affected by background noise.
Reload the page after updating the app so the browser loads the new worklet.
Type in **Message Aiko** and press Enter or Send to chat without speech recognition. Typed messages share the conversation history and interrupt an ongoing reply. The microphone can be muted while you type; if the camera is on, a current frame is also shared with each typed message.

**Proactive** is on by default and lets Aiko offer one short follow-up after 30 seconds of quiet. She waits until playback finishes, allows at most one follow-up until you speak again, and keeps at least 60 seconds between follow-ups. Speak to interrupt her. You can turn it off with the **Proactive** button; it works only during a conversation. If the camera is on, a current frame is also sent with each proactive follow-up; frames are not retained in conversation history.

Click **Turn camera on** during a conversation to attach one current camera frame to each spoken turn. The camera preview is hidden from the page, while the highlighted camera button shows when it is on. Aiko uses the speech transcript with that frame; this is sampled vision, not continuous video. Click **Turn camera off** to release the camera. Live frames are sent to the local model for that turn and are not retained in conversation history.

Irodori supports delivery tags, but the relay sends plain English to avoid
mispronunciations observed during testing. Japanese square-bracket emotion tags are retained, but angle-bracket tags are removed to keep Aiko’s voice consistent.

The voice profile is built from a reference recording at `models/aiko.wav`
(<=120 s; a trimmed copy is used if longer). To use a different recording:

```bash
REF_WAV=/path/to/recording.wav ./setup.sh
```

## Run

```bash
./launch.sh       # starts brain + embeddings + TTS + relay, prints http://localhost:8092
```

By default `launch.sh` runs the OmniRice E4B bundle through OmniRice.cpp. The
bundle belongs at `model/omnirice-0.1-e4b-i1-q4_k_m.gguf`; that directory is
Git-ignored. `OMNIRICE_BIN` can point to the built runtime executable, while
`OMNIRICE_DEVICE=CUDA0` selects a GPU and `OMNIRICE_GPU_LAYERS` sets partial
offload when no single GPU is selected. Without either setting, inference runs
on CPU. The runtime needs compatible llama.cpp libraries as described in the
[OmniRice.cpp build instructions](../OmniRice.cpp/README.md).

To use the previous llama.cpp HTTP backend instead, set `GEMMA_BACKEND=llama-server`
in `.env`; the normal local server and Docker examples below still apply:

```bash
docker run -d --name omni-gemma --gpus "device=1" \
  --env CUDA_VISIBLE_DEVICES=0 -p 127.0.0.1:18061:8080 \
  -v "$PWD/models:/models:ro" --restart unless-stopped \
  ghcr.io/ggml-org/llama.cpp:server-cuda \
  -m /models/gemma-4-12b-uncensored/gemma-4-12B-it-uncensored-Q4_K_M.gguf \
  --mmproj /models/gemma-4-12b-uncensored/mmproj-BF16.gguf \
  -a gemma-4-12B-it-uncensored -ngl 99 -c 8192 --flash-attn on --jinja \
  --cache-type-k q8_0 --cache-type-v q8_0 --port 8080 --host 0.0.0.0
```

Manual:

```bash
# 1. brain
./bin/llama/llama-server \
  -m models/gemma-4-12b-uncensored/gemma-4-12B-it-uncensored-Q4_K_M.gguf \
  --mmproj models/gemma-4-12b-uncensored/mmproj-BF16.gguf \
  -ngl 99 -c 8192 --flash-attn on --jinja \
  --cache-type-k q8_0 --cache-type-v q8_0 --port 18061 --host 127.0.0.1

# 2. embeddings (Voyage 4 Nano)
./bin/llama/llama-server \
  -m models/voyage-4-nano/voyage-4-nano-Q8_0.gguf \
  --embedding --pooling mean -ngl 99 -c 4096 --port 18062 --host 127.0.0.1

# 3. her voice (Irodori v5, speech.cpp)
LD_LIBRARY_PATH=bin ./bin/speech serve \
  models/irodori/Irodori-TTS-1.3B-v5-Q8_0.gguf \
  --add-voice aiko=models/irodori/aiko.voice.gguf \
  --port 18089 --host 127.0.0.1

# 4. relay
./.venv/bin/python relay.py --port 8092
```

Open http://localhost:8092 and Aiko starts after her bow. Your words and Aiko's
replies appear in the chat panel.

## Memory

Persistent memory is enabled in this local installation with `MEMORY_ENABLED=1`.
The software default remains off; enable it only for a trusted single-user deployment: the memory database is shared by
all connections and has no user or tenant isolation. Conversation history is
separate for each WebSocket connection and is lost when it disconnects. This
app has no authentication or document-level access control; do not expose it
to untrusted users or use it for confidential multi-user workloads.

`memory.py` adds local layered memory (SQLite `memory.db`, gitignored):
working (last 7 chunks), episodic, semantic (facts/preferences),
observation (synthesized user profile), entity graph (with aliases and
Voyage embeddings), procedural (skills), prospective (reminders).
Recall follows the Aiko-chan shape, kept light: sqlite-vec cosine KNN
(per-layer `vec0` tables, Python cosine fallback) + FTS5/BM25 keyword +
entity-graph spreading passes fused with reciprocal-rank fusion (plus
emotion/salience and recency), then a temporal rerank that pulls strong
hits newest-first; top 5 injected before the brain replies, each turn
saved after the reply. When `RERANK_URL` is set, an optional local
Qwen3-Reranker 0.6B Q8 cross-encoder reorders a wider recall pool for
both memory and knowledge search; Japanese queries keep the Voyage
cross-lingual ranking because the reranker's JA→EN scoring is weaker,
and failures silently keep the fused order.

Memory lifecycle (single-user, local):

- **Forgetting** — Ebbinghaus-style decay like Aiko-chan:
  `score = (1 + log1p(access_count)) * 0.5 ** (days_since_access / H_eff)`,
  with `H_eff` stretched by salience and distinct recall days. Rows past
  a 35-day grace period below the threshold are soft-archived
  (`status='archived'`, kept on disk and excluded from recall/FTS);
  recall refreshes `access_count`/`last_access`/`access_days`. Identity/
  safety facts are protected. Tune with `FORGET_HALF_LIFE_DAYS=21`,
  `FORGET_GRACE_PERIOD_DAYS=35`, `FORGET_CLEANUP_THRESHOLD=0.02`.
- **Superseding** — extraction sees existing facts and marks a
  corrected/contradicted fact `status='superseded'` via
  `superseded_by`; the old row stays for lineage but leaves recall.
  Restating an archived fact reactivates it.
- **Aliases** — entities merge by name or alias (e.g. `Louis` / `ルイ`),
  keeping one canonical row, link graph and embedding.
- **Reminders** — open prospective items due within 24h (or overdue) are
  surfaced in the prompt context even when no memory matches the query.
- **Reflect (fact hygiene)** — same-Gemma background maintenance finds
  semantically similar fact pairs and merges duplicates or supersedes
  contradictions using reversible `superseded` rows; a fact change then
  refreshes the observation profile. Disable with `MEMORY_REFLECT=0`.
- **Observations (profile synthesis)** — Hindsight-style background
  profile: when semantic facts change, maintenance asks the same local
  Gemma for a short observation list grounded only in those facts and
  replaces stale observations. Disable with `MEMORY_OBSERVATIONS=0`.
- **Maintenance** — the relay runs `consolidate` + stale-embedding repair
  + `forget()` + reflect + observation synthesis at startup and every
  `MEMORY_MAINTENANCE_INTERVAL_H` (default 12h); manual CLI:
  `python3 memory.py --maintenance`, or `--forget --dry-run`,
  `--reembed`, `--consolidate`.

**Dependencies:** Python's stdlib SQLite with FTS5, plus the local
Voyage 4 Nano embedding server (`EMBED_URL=http://127.0.0.1:18062`,
started by `launch.sh`). If the embedding server is unavailable the shared
embedder falls back to a local hashing embedding, so memory and the
knowledge base keep working. `sqlite-vec` (in `requirements.txt`) is
installed by `setup.sh`, which also checks FTS5 and `vec0` loading; both
memory (`<layer>_vec` tables) and the knowledge base use it for cosine
KNN when available, with an automatic in-memory fallback. The optional
reranker uses `RERANK_URL=http://127.0.0.1:18063` and
`RERANK_MODEL=qwen3-reranker`; unset `RERANK_URL` to disable it.
Enable memory with `MEMORY_ENABLED=1`, move it with `MEMORY_DB=path` in `.env`.
Tests: `python3 -m pytest tests/`.

Background LLM extraction reuses the **same local Gemma 4 12B server**:

```bash
MEMORY_EXTRACT_URL=http://127.0.0.1:18061
MEMORY_EXTRACT_MODEL=gemma-4-12B-it-uncensored
MEMORY_EXTRACT_MAX_TOKENS=512
```

Each turn is queued after the reply and extracted on a worker thread
during/after TTS, never blocking the reply; thinking is disabled and the
current date is supplied so relative dates become `YYYY-MM-DD`. It writes
facts/preferences -> semantic, people/things/links -> entity graph,
reusable how-to -> procedural, reminders/appointments -> prospective,
with emotion/salience scores. Episodic stays the raw immutable source;
duplicates are ignored, failures are logged and leave the turn
unextracted. `MEMORY_EXTRACT_DISABLE_THINKING=0` keeps model thinking on
for endpoints that need it.

## Web search

Aiko can search through the existing local SearXNG service. For example, say
“Search the web for the latest ROS 2 release.” Search snippets are sent to the
model, and source links appear below the answer in chat; Aiko does not read the
full pages in this first version. Search terms go to SearXNG and its configured
search providers. For follow-up searches that refer to an earlier topic, Aiko may include recent user messages in the search query so the service has context. Set `SEARXNG_URL` in `.env` to change the default
`http://127.0.0.1:8888`, or `WEB_SEARCH_ENABLED=0` to disable search. Restart
the relay after changes. The fictional industry demos disable web search.

## Read-only email through the demo's local MCP server

The optional `MCP_EMAIL_ENABLED=1` setting starts this repo's own small MCP
server over stdio. It connects directly to an IMAP mailbox using Python's
standard library; it does not need Aiko-chan, its virtual environment, or its
social MCP server. Configure `IMAP_HOST`, `IMAP_PORT` (usually `993`),
`IMAP_USERNAME`, `IMAP_PASSWORD`, and optionally `IMAP_FOLDER` in this repo's
`.env`. Use an app password when your mail provider requires one. Ask Aiko to
check or read email to use it. Lists default to headers; reading a body requires
a message ID. Only `read_email` is exposed, with read-only mailbox selection;
sending, deleting and social posting are not connected. Email replies are not
saved to persistent memory or subsequent conversation history, and web
search/weather are disabled during an email turn. Email content remains
untrusted, and the model may still misunderstand a request or summary. Industry
demos force email MCP off. Set `MCP_EMAIL_ENABLED=0` and restart to disable it.

## Fictional industry demonstrations

Three example deployments are provided in `examples/industrial/`:

- **Manufacturing visitor guide**: reception, parking, deliveries, and site access.
- **Hotel guest guide**: check-in, breakfast, Wi-Fi, and front-desk requests.
- **Workplace facilities guide**: meeting rooms, lost property, and accessibility.

These are fictional demonstrations. To try one, stop the current launcher and run:

```bash
./launch-demo.sh manufacturing  # or hotel / facilities
```

Each demo selects its own persona and Markdown knowledge folder, stores its
index separately in `examples/.runtime/`, and disables personal memory, web search, and email MCP. It
uses a generic visitor profile instead of your personal `USER.md`. Stop the
demo and run `./launch.sh` to return to your normal setup. Example questions:
“Where do visitors park?”, “When is check-out?”, and “Where are meeting rooms?”
Try asking about an unknown policy too: Aiko should say she doesn't know.
Each scenario has multiple fictional Markdown guides covering common questions,
where to request help, and details the guide does not provide. For example,
ask the hotel about room types or amenities, manufacturing about deliveries or
safety questions, and facilities about meeting rooms or maintenance requests.
Aiko can explain these guides but cannot make bookings, issue access, send
messages, dispatch staff, or check live status in these demos.

These are local prototypes, not production-ready deployments: authentication,
access control, data isolation, operational integrations and evaluation are
not implemented by the demos. Replace the fictional content with approved,
current organization-specific material before any real use.

## Knowledge base (Obsidian archive / "second brain")

The knowledge base is the **curated reference archive** — company/visitor
info, policies, FAQs — kept as Markdown notes (an Obsidian vault works
as-is: frontmatter, `[[wikilinks]]`, nested folders; `.obsidian/` is
ignored). Put notes in `knowledge/` or point `KNOWLEDGE_DIR` in `.env` at
an Obsidian vault. Notes can be English or Japanese, one topic per file or
heading:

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

`knowledge.py` uses the **same mechanism as memory**: the shared Voyage 4
Nano embeddings (`embeddings.py`), a persistent SQLite index
(`knowledge.db`) with FTS5/BM25 keyword search, and sqlite-vec cosine KNN
(falling back to an in-memory cosine scan if the extension is missing).
The Markdown vault stays the source of truth: files are the archive you
edit in Obsidian, and only changed notes are re-embedded.

Memory vs knowledge base: `memory.db` is Aiko's personal/conversational
memory (what was said, facts about you, entity graph); `knowledge.db` is
the company/visitor document archive. They are separate stores, but both can contribute to the same prompt; this is
not access control or tenant isolation. Think of the KB as the curated "second brain" /
front-desk handbook rather than a second copy of her memories.

- Every turn automatically injects the top matching excerpts into her
  prompt, and Gemma can also call the `search_knowledge` tool for company,
  visitor, hours, or policy questions. She is told to answer only from the
  results and say when the knowledge doesn't cover something.
- Add or edit notes while running — the index notices file changes and
  reloads automatically (no restart needed).
- Try retrieval from the CLI:
  `./.venv/bin/python knowledge.py "visitor parking"`
- Disable with `KNOWLEDGE_ENABLED=0`, move the index with
  `KNOWLEDGE_DB=path` in `.env`.

## TTS backend note


## Credits / thanks

- **Google DeepMind** — Gemma 4 models (weights under the Gemma Terms of Use).
- **Aratako** — [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) (MIT code; see model cards for weight terms) and the Semantic-DACVAE codec.
- **nyosegawa** — [speech.cpp](https://github.com/nyosegawa/speech.cpp) (MIT), the C++/ggml Irodori runtime used here.
- **ggml-org** — [llama.cpp](https://github.com/ggml-org/llama.cpp) brain and embedding runtime.
- **MongoDB / Voyage AI** — Voyage 4 Nano embedding model (Apache-2.0).
- **lovemefan** — [SenseVoice.cpp](https://github.com/lovemefan/SenseVoice.cpp) and the GGUF conversions used for local ASR (SenseVoice model by FunAudioLLM/Alibaba).
- **asg017** — [sqlite-vec](https://github.com/asg017/sqlite-vec) vector search extension (MIT/Apache-2.0).

This relay code is released under the Apache License 2.0 (see `LICENSE`).
Model weights are **not** in this repo and remain under their own terms.
