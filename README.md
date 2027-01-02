# Omni Demo

[![OmniRice demo video](https://img.youtube.com/vi/JI9FKbH8m30/maxresdefault.jpg)](https://www.youtube.com/watch?v=JI9FKbH8m30)

▶ **Demo video (11 min):** [OmniRice 0.1 — Ears, Brain and Mouth in One GGUF File](https://www.youtube.com/watch?v=JI9FKbH8m30)  
Aiko in this app: Japanese + English voice conversation, live tool call, running locally. Voice in → voice out, one GGUF file through [OmniRice.cpp](https://github.com/OppaAI/omnirice.cpp).

Omni Demo is a local voice and vision assistant named Aiko. The browser
connects to a Python relay, which transcribes speech with SenseVoice, sends
text and optional camera images to the OmniRice E4B model through the
persistent OmniRice.cpp worker, and plays generated speech with Irodori-TTS.
The relay also provides local tools, memory, knowledge retrieval, and optional
web search.

```text
Browser ── WebSocket ──> Python relay
                           ├── OmniRice.cpp worker: Gemma 4 E4B text and vision
                           │                      SenseVoice recognition
                           │                      Irodori-TTS speech synthesis
                           ├── Tools, conversation memory, and knowledge retrieval
                           └── Voyage embeddings and optional reranking
Browser <── transcript, reply text, and audio ──┘
```

The demo supports English and Japanese, typed messages, sampled camera frames,
and local tool calls for time, weather, and knowledge-base searches. Model
inference, speech recognition, and speech synthesis run locally. Web search,
email access, and explicitly configured external services make network
requests.

## Layout

- `relay.py` — WebSocket and static-file server, request routing, tool
  execution, and model integration.
- `launch.sh` — starts the OmniRice worker, embedding and reranking services,
  and the relay. Press Ctrl-C to stop them.
- `setup.sh` — installs Python dependencies and downloads auxiliary models
  and binaries used by the demo.
- `model/` — local OmniRice E4B bundle; Git-ignored.
- `models/` and `bin/` — local auxiliary models and service binaries;
  Git-ignored.
- `memory.py`, `embeddings.py`, `rerank.py`, and `knowledge.py` — local
  conversation memory, vector search, reranking, and Markdown retrieval.
- `index.html`, `mic-worklet.js`, and `emotion.mjs` — browser interface,
  microphone capture, and avatar expression mapping.
- `SOUL.md` — assistant persona and response style.
- `USER.md` — optional local profile; Git-ignored. Set `USER_FILE` in `.env`
  to load it from another path.
- `.env`, `.venv/`, `memory.db`, and `knowledge.db` — local configuration,
  dependencies, and runtime data; Git-ignored.

## Installation

Prerequisites: Python 3.12, CMake, a C++ toolchain, and `curl`.
`setup.sh` installs Python and system dependencies supported by the local
distribution.

```bash
./setup.sh        # installs dependencies and downloads auxiliary demo assets
./launch.sh       # starts the model worker, services, and browser relay
```

Place the OmniRice bundle at:

```text
model/omnirice-0.1-e4b-i1-q4_k_m.gguf
```

Download it from the
[OmniRice model repository](https://huggingface.co/OppaAI/OmniRice-0.1-E4B-GGUF).
Three bundle variants are published (IQ4_XS, Q4_K_M, Q6_K — only the Gemma
brain quantization differs); any variant works, place it at the path above
or point the launcher at your chosen file.
The `model/` directory is excluded from Git. The worker executable defaults to
`~/OmniRice.cpp/build-native/bin/omnirice`; set `OMNIRICE_BIN` in `.env` to use
another build. The runtime requires shared libraries built from a compatible
llama.cpp revision. See the [OmniRice.cpp build guide](https://github.com/OppaAI/omnirice.cpp).

`setup.sh` provisions these auxiliary assets:

```
models/voyage-4-nano/voyage-4-nano-Q8_0.gguf
models/qwen3-reranker/qwen3-reranker-0.6b-q8_0.gguf
bin/llama/llama-server
bin/libspeech.so.4 (in-process Irodori runtime)
```

The OmniRice bundle supplies Gemma 4, its vision projector, SenseVoice,
Irodori-TTS, and Aiko's reference voice. The demo does not download or load
separate ASR/TTS model files. Build OmniRice.cpp with the speech.cpp runtime
and SenseVoice.cpp source dependencies enabled as described in its build guide.

The `llama-server` binary is used by the embedding and reranking services.
Gemma inference, transcription, and speech synthesis run through OmniRice.cpp.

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
logging the transcript. SenseVoice runs in the persistent OmniRice worker.

After Aiko bows, the demo starts the conversation automatically, requests microphone permission, and greets you. If the browser blocks automatic audio, click the microphone icon (**Enable microphone and sound**) and grant permission. A microphone control appears while she is listening. Pause for about 2.5 seconds to send a turn; use the pause selector to change this to 1.5, 4, or 6 seconds. During longer utterances, tentative transcript previews may appear when the worker is available. These previews can change and are not sent to the model or tools; Aiko transcribes the completed turn again before responding. Preview recognition shares the worker, so it can occasionally delay the final transcript. Speaking during
a reply stops its playback and starts a new turn. Click the microphone icon to mute voice input; click it again to resume. The browser is asked to enable echo cancellation,
noise suppression and automatic gain control; actual support depends on your
browser and audio device. Headphones can reduce false interruptions from speakers.
For speaker setups with persistent echo, add `?echoFilter` to the page URL to enable
the additional experimental echo filter; it may also suppress spoken interruptions.
The simple level-based speech detector can be affected by background noise.
Reload the page after updating the app so the browser loads the new worklet.
Type in **Message Aiko** and press Enter or Send to chat without speech recognition. Typed messages share the conversation history and interrupt an ongoing reply. The microphone can be muted while you type; if the camera is on, a current frame is also shared with each typed message.

**Proactive** is on by default and lets Aiko offer one short follow-up after 30 seconds of quiet. She waits until playback finishes, allows at most one follow-up until you speak again, and keeps at least 60 seconds between follow-ups. Speak to interrupt her. You can turn it off with the **Proactive** button; it works only during a conversation. If the camera is on, a current frame is also sent with each proactive follow-up; frames are not retained in conversation history.

Click **Turn camera on** during a conversation to attach one current camera frame to each spoken turn. The camera preview is hidden from the page, while the highlighted camera button shows when it is on. Aiko uses the speech transcript with that frame; this is sampled vision, not continuous video. Click **Turn camera off** to release the camera. Live frames are sent to the local model for that turn and are not retained in conversation history.

Irodori supports delivery tags, but the relay sends plain English to avoid
mispronunciations observed during testing. Japanese square-bracket emotion tags are retained, but angle-bracket tags are removed to keep Aiko’s voice consistent.


## Run

```bash
./launch.sh       # starts brain + embeddings + TTS + relay, prints http://localhost:8092
```

By default `launch.sh` runs the OmniRice E4B bundle through OmniRice.cpp. The
bundle belongs at `model/omnirice-0.1-e4b-i1-q4_k_m.gguf`; that directory is
Git-ignored. `OMNIRICE_BIN` can point to the built runtime executable, while
`OMNIRICE_DEVICE` defaults to `CUDA0`, placing Gemma and SenseVoice on the
first GPU. Irodori selects the last GPU exposed by speech.cpp, which assigns
it to the second 3060 when both cards are visible. The runtime needs CUDA
libraries built from the compatible llama.cpp revision as described in the
[OmniRice.cpp build instructions](https://github.com/OppaAI/omnirice.cpp).

The launch script starts only the local embedding and optional reranking
services beside the OmniRice worker. It does not start a standalone Gemma,
SenseVoice, or Irodori server.

An experimental ASR-only process can transcribe independently of the main
OmniRice worker. Run `bash build-asr-bridge.sh` and `bash build-omnirice-no-asr.sh`,
add `SEPARATE_ASR=1` to `.env`, and restart `launch.sh`. This uses the bundled
SenseVoice weights and skips loading a second copy in the main worker. The
separate process can still compete with the main worker for GPU resources. If
the separate process fails to start, the relay falls back to the shared worker.
Remove the setting or use `SEPARATE_ASR=0` to disable it.
The default build paths assume `~/OmniRice.cpp` and `~/llama.cpp-gemma4`; the
build script accepts `OMNIRICE_SOURCE`, `LLAMA_SOURCE`, and `LLAMA_LIB` overrides.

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
- **Reflect (fact hygiene)** — background LLM maintenance finds
  semantically similar fact pairs and merges duplicates or supersedes
  contradictions using reversible `superseded` rows; a fact change then
  refreshes the observation profile. Disable with `MEMORY_REFLECT=0`.
- **Observations (profile synthesis)** — background profile synthesis:
  when semantic facts change, maintenance asks the configured local
  extraction model for a short observation list grounded only in those facts and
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

Background LLM extraction uses the endpoint configured by
`MEMORY_EXTRACT_URL` (disabled by default in the local setup):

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

- Every turn automatically injects the top matching excerpts into the
  prompt. OmniRice can also call the `search_knowledge` tool for company,
  visitor, hours, or policy questions and is instructed to answer from the
  retrieved material.
- Add or edit notes while running — the index notices file changes and
  reloads automatically (no restart needed).
- Try retrieval from the CLI:
  `./.venv/bin/python knowledge.py "visitor parking"`
- Disable with `KNOWLEDGE_ENABLED=0`, move the index with
  `KNOWLEDGE_DB=path` in `.env`.

## Speech recognition and synthesis

OmniRice.cpp loads SenseVoice and Irodori-TTS directly from the same GGUF
bundle used by Gemma. The relay sends microphone audio and reply text to the
persistent OmniRice worker; `launch.sh` starts no separate ASR or TTS server.
The demo selects the embedded reference with `IRODORI_VOICE=bundled`; the
`Aiko` persona name stays in the demo layer. The engine also accepts `aiva`
as a compatibility alias for the bundled recording.
To use your own reference recording, set `OMNIRICE_VOICE_REF` to its WAV path
and set `IRODORI_VOICE=custom` in `.env`. The worker loads it once at startup
and makes it available as the `custom` voice. For example:

```dotenv
OMNIRICE_VOICE_REF="/home/oppa-ai/voices/my-reference.wav"
IRODORI_VOICE=custom
```

## Credits and licenses

- **OppaAI** — Omni Demo, the OmniRice.cpp runtime, and OmniRice model
  packaging and integration.
- **Google DeepMind** — Gemma 4, the base model used by OmniRice. Gemma 4 is
  released under Apache License 2.0.
- **ggml-org** — [llama.cpp](https://github.com/ggml-org/llama.cpp), used for
  model inference, embeddings, and reranking.
- **Aratako** — [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) and the
  Semantic-DACVAE codec; see their model cards for weight licenses.
- **nyosegawa** — [speech.cpp](https://github.com/nyosegawa/speech.cpp), the
  C++/ggml runtime used for Irodori-TTS.
- **MongoDB and Voyage AI** — the Voyage 4 Nano embedding model.
- **lovemefan** — [SenseVoice.cpp](https://github.com/lovemefan/SenseVoice.cpp)
  and its GGUF conversions; the underlying SenseVoice model is by
  FunAudioLLM/Alibaba.
- **asg017** — [sqlite-vec](https://github.com/asg017/sqlite-vec), the SQLite
  vector-search extension.

The application code in this repository is licensed under Apache License 2.0;
see [LICENSE](LICENSE). Model weights and other third-party assets retain
their respective licenses. See the
[OmniRice model card](https://huggingface.co/OppaAI/OmniRice-0.1-E4B-GGUF)
for model provenance and weight licensing.

## Citation

If you use Omni-Demo, please cite it:

```bibtex
@misc{oppaai2026omnidemo,
  title  = {Omni-Demo: Local Voice and Vision Assistant (Aiko)},
  author = {OppaAI},
  year   = {2026},
  url    = {https://github.com/OppaAI/Omni-Demo}
}
```
