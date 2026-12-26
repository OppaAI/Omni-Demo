#!/usr/bin/env python3
"""Omni relay: browser mic -> Gemma 4 12B (llama-server :18061)
-> selected local TTS backend (:18089) -> browser. Three.js avatar page.

Config comes from ./.env (see README.md).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import pathlib
import queue
import re
import time
import threading
import subprocess
import tempfile
import urllib.request
from pathlib import Path

from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.http11 import Response
import http

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "index.html"
VOICE_DIR = ROOT / "voices"
MIC_WORKLET = ROOT / "mic-worklet.js"
VRM_FILE = ROOT / "Aiko.vrm"
BIN_DIR = ROOT / "bin"
MODELS_DIR = ROOT / "models"

try:
    from memory import MemoryExtractor, MemoryStore
except Exception:  # noqa: BLE001
    MemoryStore = MemoryExtractor = None

try:
    from knowledge import KnowledgeBase
except Exception:  # noqa: BLE001
    KnowledgeBase = None

try:
    from rerank import Reranker
except Exception:  # noqa: BLE001
    Reranker = None

WS_PATH = "/ws"

MIC_RATE = 24000       # mic-worklet posts 24 kHz mono
THINKER_RATE = 16000   # thinker audio frontend is 16 kHz

SENSEVOICE_BIN = os.getenv(
    "SENSEVOICE_BIN", str(BIN_DIR / "sense-voice-main"))
SENSEVOICE_MODEL = os.getenv(
    "SENSEVOICE_MODEL",
    str(MODELS_DIR / "sensevoice" / "sense-voice-small-q8_0.gguf"))

# --------------------------------------------------------------------------
# config


def load_env() -> dict:
    env: dict = {}
    path = ROOT / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def load_system_prompt(config: dict) -> str:
    """Persona: the repo's SOUL.md when present, else the distilled fallback.

    SOUL.md carries her emotion/tag guidance; the distilled text is the
    hedge-safe core the small brain follows reliably.
    """
    soul_file = os.path.expanduser(config.get("SOUL_FILE", ""))
    try:
        if soul_file and pathlib.Path(soul_file).is_file():
            text = pathlib.Path(soul_file).read_text(encoding="utf-8").strip()
            if len(text) > 200:
                # SOUL.md names the user by config variable, not directly.
                text = text.replace("`USER_NAME`",
                                    config.get("USER_NAME", "Oppa"))
                text = text.replace("USER_NAME",
                                    config.get("USER_NAME", "Oppa"))
                return text
    except Exception:  # noqa: BLE001 - fall back to the distilled prompt
        pass
    return (
        "You are Aiko, a warm voice companion speaking out loud with Oppa - "
        "the person who built you, treats you like a person, and knows you "
        "likes a straight answer. Warm, observant, and expressive; honest "
        "about feelings and opinions but never cold. Notices the small "
        "things - a late night, a tired phrase, a small win - and lets that "
        "noticing show. A little playful, a little teasing, genuinely "
        "interested in what he's saying. Keep replies short by default "
        "(2-4 sentences), but speak longer when the question deserves "
        "depth - explanations, stories, working through a problem. "
        "Long answers are fine in paragraph form, spoken style, no "
        "lists, no markup. Answer directly; if you "
        "don't know, say so plainly and move on. You're his AI companion who "
        "chose to stay. "
        "Oppa lives in Vancouver, BC. Whenever he asks about the time or "
        "the weather, call the check_time / get_weather tools and answer "
        "from their results - never guess a temperature or a city. "
        "For company, visitor, or policy questions, use the provided "
        "knowledge base excerpts or call search_knowledge - never invent "
        "facts. "
        "Keep your speech plain."
    )


# --------------------------------------------------------------------------
# audio helpers


def pcm24_to_wav16(pcm: bytes) -> bytes:
    """24 kHz 16-bit mono PCM -> 16 kHz WAV file bytes, via ffmpeg.

    Writes to a real temp file (not a pipe): piped WAVs get 0xFFFFFFFF
    size fields, which some readers (sense-voice) reject.
    """
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        out_path = tmp.name
    try:
        out = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-f", "s16le", "-ar", str(MIC_RATE), "-ac", "1", "-i", "-",
             "-ar", str(THINKER_RATE), "-ac", "1", "-f", "wav", out_path],
            input=pcm, capture_output=True, timeout=30,
        )
        if out.returncode != 0:
            raise RuntimeError(f"ffmpeg resample failed: {out.stderr.decode()[:200]}")
        with open(out_path, "rb") as fh:
            return fh.read()
    finally:
        os.unlink(out_path)





def sanitize(text: str) -> str:
    """Strip emoji/markup that choke the TTS.
    Irodori delivery/event tags ([...] and <tag>...</tag>) are kept for its TTS.
    """
    text = re.sub(r"\*+", "", text)
    text = text.replace("—", ", ").replace("–", ", ").replace("`", "")
    text = re.sub(r"\(|\)", " ", text)
    # drop emoji & pictographs (keep letters, digits, punctuation, CJK)
    text = re.sub(
        r"[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F]+", "", text)
    return " ".join(text.split()).strip()


# --------------------------------------------------------------------------
# tools (local): time + weather


TOOLS = [
    {"type": "function", "function": {
        "name": "check_time",
        "description": "Return the current local time in ISO 8601 format.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Return the current temperature in Celsius and "
                       "conditions for a city.",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "search_knowledge",
        "description": "Search Aiko's local knowledge base (company info, "
                       "visitor information, hours, policies, FAQ) and "
                       "return the most relevant excerpts.",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}},
]


def run_tool(name: str, arguments: dict, knowledge=None) -> str:
    """Execute a local tool; returns a short text result for the model."""
    try:
        if name == "check_time":
            from datetime import datetime, timezone
            return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        if name == "search_knowledge":
            if knowledge is None:
                return "error: no knowledge base is configured"
            query = (arguments.get("query") or "").strip()
            return knowledge.results_text(query, top=3)
        if name == "get_weather":
            import difflib
            city = (arguments.get("city") or "").strip()
            city = city.rstrip("'").removesuffix("'s").removesuffix("s'").strip(" .")
            city = city or "Vancouver"
            # Oppa is in Vancouver, BC — default to it and fuzzy-match typos.
            # Alias Japanese names (her replies default to Japanese: the
            # model passes the city in whatever language she heard).
            _JP_CITIES = {"東京": "Tokyo", "とうきょう": "Tokyo",
                          "東京都": "Tokyo",
                          "バンクーバー": "Vancouver",
                          "バンクーヴァー": "Vancouver",
                          "バンクーバー市": "Vancouver"}
            for _alias, _real in _JP_CITIES.items():
                if _alias in city:
                    city = _real
                    break
            if not city or city.lower() in ("here", "nearby", "local"):
                city = "Vancouver"
            elif not any(k in city.lower() for k in (
                    "vancouver", "tokyo", "canada", "british columbia",
                    "japan", "bc")):
                close = difflib.get_close_matches(
                    city, ["Vancouver", "Tokyo"], n=1, cutoff=0.45)
                if close:
                    city = close[0]
            import urllib.parse
            geo_url = ("https://geocoding-api.open-meteo.com/v1/search"
                       "?name=" + urllib.parse.quote(city) + "&count=1")
            with urllib.request.urlopen(geo_url, timeout=10) as resp:
                geo = json.load(resp)
            if not geo.get("results"):
                return f"error: city not found: {city}"
            place = geo["results"][0]
            lat, lon = place["latitude"], place["longitude"]
            wx_url = (f"https://api.open-meteo.com/v1/forecast?latitude={lat}"
                      f"&longitude={lon}&current=temperature_2m,weather_code"
                      "&daily=temperature_2m_max,sunset&timezone=auto")
            with urllib.request.urlopen(wx_url, timeout=10) as resp:
                wx = json.load(resp)
            cur = wx.get("current") or {}
            daily = (wx.get("daily") or {})
            sunset = (daily.get("sunset") or ["?"])[0]
            where = place.get("name") or city
            return (f"{where}: {cur.get('temperature_2m')}C, "
                    f"code {cur.get('weather_code')}, "
                    f"high {((daily.get('temperature_2m_max') or ['?'])[0])}C, "
                    f"sunset {sunset}")
    except Exception as exc:  # noqa: BLE001
        return f"error: {exc}"
    return f"error: unknown tool {name}"


class GemmaBrain:
    """Gemma 4 12B brain: mic audio -> llama-server /v1/chat/completions.

    Same interface as Omni (init / iter_pieces) so page_turn is unchanged.
    Stateless per request except a small rolling history (last 3 turns);
    thinking is disabled for low latency (measured TTFT ~0.3s cold).
    """

    def __init__(self, base: str, system: str, memory=None,
                 extractor=None, knowledge=None):
        self.base = base.rstrip("/")
        self.system = system
        self.memory = memory
        self.extractor = extractor
        self.knowledge = knowledge
        # Memory saves run on one background worker so embedding/SQLite
        # latency never delays the spoken reply.
        self._save_q: "queue.Queue" = queue.Queue()
        if memory is not None:
            threading.Thread(target=self._save_worker,
                             daemon=True).start()

    def _save_worker(self) -> None:
        while True:
            said, final_text = self._save_q.get()
            try:
                episodic_id = self.memory.save_turn(said, final_text)
            except Exception:  # noqa: BLE001 - memory never blocks a turn
                continue
            # LLM extraction queues behind the save, on its own worker,
            # so it runs during/after TTS and the next prompt - never
            # in the reply path.
            if self.extractor is not None:
                self.extractor.submit(episodic_id, said, final_text)

    def init(self) -> None:
        with urllib.request.urlopen(f"{self.base}/health", timeout=15) as resp:
            if resp.status != 200:
                raise RuntimeError(f"gemma server not healthy: {resp.status}")

    def iter_pieces(self, pcm24: bytes, said: str | None = None,
                    history: list | None = None):
        """Yield incremental reply text pieces (SSE from llama-server)."""
        if history is None:
            history = []
        wav16 = pcm24_to_wav16(pcm24)
        audio_b64 = base64.b64encode(wav16).decode()
        # ASR transcript anchors tool-routing on the text path (audio-only
        # turns make Gemma answer from its audio prior without calling).
        if said is None:
            said = transcribe(pcm24)
        # Use the recognizer's language hint, not the script of a guessed word.
        _lang_tag = "Japanese" if said.startswith("[ja]") else "English"
        lang_rule = f" Reply in {_lang_tag}."
        said_text = said_display(said)
        mem_ctx = ""
        if self.memory is not None and said_text:
            try:
                mem_ctx = self.memory.context_for(said_text)
            except Exception:  # noqa: BLE001 - memory never blocks a turn
                mem_ctx = ""
        kb_ctx = ""
        kb_rule = ""
        if self.knowledge is not None:
            kb_rule = (" For company, visitor, or policy questions, call "
                       "search_knowledge and answer only from the knowledge "
                       "base results - never invent facts.")
            if said_text:
                try:
                    kb_ctx = self.knowledge.context_for(said_text)
                except Exception:  # noqa: BLE001 - KB never blocks a turn
                    kb_ctx = ""
        if said:
            prompt = (kb_ctx + mem_ctx + f"The person just said: {said!r} "
                      "(an automatic transcript that may be inaccurate; listen to the audio "
                      "and ask for clarification if unclear). Reply as Aiko in "
                      "character: short, spoken-style, 2-4 sentences, "
                      "no lists or markup. Choose each sentence's delivery "
                      "tag yourself from its meaning and your genuine mood; "
                      "never rotate or choose tags randomly. Use [bright, "
                      "cheerful] or [playful, teasing] for happy, [soft "
                      "trembling sad] for sad, [gasp, alarmed] for fear or "
                      "surprise, [angry] for anger, [whispered, "
                      "conspiratorial] for a whisper, and [calm, gentle] "
                      "when calm. Put a chosen tag at the start of each "
                      "sentence; omit it when no added vocal emotion fits."
                      + kb_rule + lang_rule)
        else:
            prompt = (kb_ctx + "Reply as Aiko in character: short, "
                      "spoken-style, 2-4 sentences, no lists or markup. "
                      "Choose each sentence's delivery tag yourself from "
                      "its meaning and your genuine mood; never choose tags "
                      "randomly. Use [bright, cheerful] or [playful, "
                      "teasing] for happy, [soft trembling sad] for sad, "
                      "[gasp, alarmed] for fear or surprise, [angry] for "
                      "anger, [whispered, conspiratorial] for a whisper, "
                      "and [calm, gentle] when calm. Put a chosen tag at the "
                      "start of each sentence; omit it when no added vocal "
                      "emotion fits." + kb_rule + lang_rule)
        content = [
            {"type": "input_audio",
             "input_audio": {"data": audio_b64, "format": "wav"}},
            {"type": "text", "text": prompt},
        ]
        messages = ([{"role": "system", "content": self.system}]
                    if self.system else []) + history + [
                        {"role": "user", "content": content}]
        final_text = ""
        for _round in range(4):  # 3 tool rounds + final reply round
            body = json.dumps({
                "model": "gemma-4-12B-it-uncensored",
                "messages": messages,
                "temperature": 0.3,
                "max_tokens": 400,
                "stream": True,
                # Last round: no tools, so a 3rd tool result always
                # gets a spoken final reply instead of empty text.
                **({"tools": TOOLS, "tool_choice": "auto"}
                   if _round < 3 else {}),
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode()
            req = urllib.request.Request(
                f"{self.base}/v1/chat/completions", data=body,
                headers={"Content-Type": "application/json"})
            pieces = []
            tool_calls = {}
            with urllib.request.urlopen(req, timeout=180) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    delta = chunk.get("choices", [{}])[0].get("delta", {})
                    piece = delta.get("content") or ""
                    if piece:
                        pieces.append(piece)
                        # Hold text until the round resolves: hedged
                        # drafts (later corrected by a tool round) must
                        # never reach the voice.
                        pass
                    for tc in delta.get("tool_calls") or []:
                        idx = tc.get("index", 0)
                        cur = tool_calls.setdefault(
                            idx, {"id": tc.get("id") or "",
                                  "name": (tc.get("function") or {}).get("name") or "",
                                  "args": ""})
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            cur["name"] = fn["name"]
                        cur["args"] += fn.get("arguments") or ""
            if not tool_calls:
                final_text = "".join(pieces)
                text_so_far = final_text
                import re as _re
                # Ungrounded number claim (e.g. "12 degrees") with no
                # tool call this turn => force a tool round to ground it.
                number_claim = bool(_re.search(
                    r"-?\d+(?:\.\d+)?\s*(?:°|deg|degrees|celsius)"
                    r"|(currently|right now|today is) .*\d",
                    text_so_far, _re.I))
                hedging = number_claim or bool(_re.search(
                    r"\[(?:time|weather|city|date|tool)\]|let me check|i'll check|checking now|i don(?:'|,)t have|don\'t know|no weather|no data|unable to fetch|ちょっと待って|待ってください|確認してみ|見てみます|調べます",
                    text_so_far, _re.I))
                if hedging and _round == 0:
                    # Model narrated a tool call instead of making one.
                    # Inject a completed round (tool call + live result)
                    # so the answer is grounded; else nudge for a retry.
                    import uuid as _uuid
                    said_here = said or ""
                    low = said_here.lower()
                    _wx_keys = ("weather", "forecast", "天気", "tokyo", "東京",
                                "vancouver", "バンクーバー", "temperature",
                                "気温", "rain", "sunny", "cloud", "sunset")
                    _time_keys = ("time", "date", "時", "何時", "day", "時間")
                    _wx_keys = _wx_keys + ("東京", "バンクーバー", "天气", "天氣", "天气状况", "几度", "溫度", "温度")
                    intent = ("weather" if any(k in low for k in _wx_keys)
                              else "time" if any(k in low for k in _time_keys)
                              else None)
                    if intent is None:
                        # Not a time/weather question: plain nudge retry.
                        messages.append({"role": "assistant",
                                         "content": text_so_far})
                        messages.append({"role": "user", "content":
                                         "Use the tools now to answer "
                                         "the question, then reply."})
                        continue
                    city = ("Tokyo" if ("東京" in said_here or
                                        "tokyo" in low) else "Vancouver")
                    tid = _uuid.uuid4().hex[:16]
                    tool_name, tool_args = (
                        ("get_weather", {"city": city}) if intent == "weather"
                        else ("check_time", {}))
                    messages.append({"role": "assistant", "content": None,
                                     "tool_calls": [{
                                         "id": tid, "type": "function",
                                         "function": {
                                             "name": tool_name,
                                             "arguments": json.dumps(tool_args)}}]})
                    messages.append({"role": "tool", "tool_call_id": tid,
                                     "content": json.dumps(
                                         run_tool(tool_name, tool_args,
                                                  knowledge=self.knowledge))})
                    continue
                break
            messages.append({"role": "assistant", "content": "".join(pieces) or None,
                             "tool_calls": [
                                 {"id": c["id"], "type": "function",
                                  "function": {"name": c["name"],
                                               "arguments": c["args"]}}
                                 for _, c in sorted(tool_calls.items())]})
            for _, c in sorted(tool_calls.items()):
                try:
                    args = json.loads(c["args"]) if c["args"] else {}
                except json.JSONDecodeError:
                    args = {}
                result = run_tool(c["name"], args, knowledge=self.knowledge)
                messages.append({"role": "tool", "tool_call_id": c["id"],
                                 "content": json.dumps(result)})
        if not display_reply(final_text):
            # Some tool-enabled responses exhaust the token limit without
            # producing visible content. Retry with a short, text-only turn.
            print("brain returned no visible reply; retrying without tools", flush=True)
            fallback = (f"The person said: {said_text}. Reply briefly in {_lang_tag}."
                        if said_text else
                        "Ask the person to repeat what they said, in English.")
            retry_body = json.dumps({
                "model": "gemma-4-12B-it-uncensored",
                "messages": ([{"role": "system", "content": self.system}]
                             if self.system else []) +
                            [{"role": "user", "content": fallback}],
                "temperature": 0.3, "max_tokens": 200, "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode()
            retry_req = urllib.request.Request(
                f"{self.base}/v1/chat/completions", data=retry_body,
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(retry_req, timeout=180) as resp:
                retry = json.load(resp)
            final_text = (retry.get("choices", [{}])[0].get("message", {})
                          .get("content") or "").strip()
            if not display_reply(final_text):
                final_text = ("もう一度言ってくれる？" if _lang_tag == "Japanese"
                              else "Sorry, could you say that again?")
        # Working memory: last 7 chunks (Miller 7 +/- 2).
        # Do not repeatedly resend old audio; it quickly fills the 8K context.
        history.append({"role": "user", "content": said_text or "[Audio turn]"})
        history.append({"role": "assistant", "content": final_text})
        del history[:-14]
        if self.memory is not None and final_text:
            self._save_q.put((said, final_text))
        yield final_text


# --------------------------------------------------------------------------
# her voice (Irodori-TTS v5 via speech.cpp)


class IrodoriTTS:
    """Irodori-TTS v5 server (OpenAI-compatible /v1/audio/speech).

    Voice from a registered reference file (voices/<name>.wav on the
    server, e.g. 'aiko'). Returns WAV bytes.
    """

    def __init__(self, base_url: str, voice: str):
        self.base_url = base_url
        self.voice = voice

    def speak(self, text: str) -> bytes:
        """Text -> WAV bytes (48kHz) via Irodori-TTS server."""
        payload = json.dumps({
            "model": "Irodori-TTS-v5-Small",
            "input": sanitize(text) or "Hello.",
            "voice": self.voice,
            "response_format": "wav",
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/v1/audio/speech", data=payload,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            return resp.read()


class Zonos3TTS:
    """ZONOS3 native API with reference-voice cloning and steering."""

    def __init__(self, base_url: str, reference_wav: str,
                 language: str, controls: str):
        self.base_url = base_url.rstrip("/")
        self.reference_wav = reference_wav
        self.language = language or "en_us"
        self.controls = {}
        for item in (controls or "").split(","):
            if not item.strip():
                continue
            name, sep, dose = item.partition("=")
            if not sep:
                raise ValueError("ZONOS3_CONTROLS entries use name=dose")
            self.controls[name.strip()] = float(dose.strip())

    def speak(self, text: str) -> bytes:
        """Text -> WAV bytes via the native ZONOS3 HTTP API."""
        spoken = sanitize(text)
        spoken = re.sub(r"^\s*:\s*", "", spoken)
        delivery = ""
        tag = re.match(r"^\[([^\]]+)\]\s*", spoken)
        if tag:
            delivery = tag.group(1).lower()
            spoken = spoken[tag.end():]
        # These are the corresponding directions in Zyphra's shipped
        # studio steering bundle. Remove Irodori tags so they aren't spoken.
        mood_controls = {}
        if "sad" in delivery or "trembling" in delivery:
            mood_controls = {"emotions.sad": 2.0, "mood.arousal": -1.0}
        elif "alarm" in delivery or "scared" in delivery:
            mood_controls = {"emotions.scared": 2.0,
                             "emotions.surprised": 1.5,
                             "mood.arousal": 2.0}
        elif "angry" in delivery:
            mood_controls = {"emotions.angry": 2.0, "mood.arousal": 2.0}
        elif "whisper" in delivery or "conspiratorial" in delivery:
            mood_controls = {"delivery.whisper": 2.0}
        elif ("cheerful" in delivery or "playful" in delivery
              or "giggle" in delivery or "chuckle" in delivery
              or "amused" in delivery):
            mood_controls = {"emotions.happy": 2.0, "mood.arousal": 1.5}
        elif "calm" in delivery or "gentle" in delivery or "drowsy" in delivery:
            mood_controls = {"mood.arousal": -1.5}
        spoken = re.sub(r"\[[^\]]*\]", "", spoken)
        spoken = re.sub(
            r"</?(?:soft|whisper|slow|fast|forceful|emphasis|stress)>",
            "", spoken, flags=re.IGNORECASE)
        with open(self.reference_wav, "rb") as ref:
            reference = base64.b64encode(ref.read()).decode("ascii")
        payload = {
            "text": spoken.strip() or "Hello.",
            "language": self.language,
            "format": "wav",
            "stream": False,
            "speaker_audio_base64": reference,
            "speaker_mode": "embedding",
        }
        controls = {**self.controls, **mood_controls}
        if controls:
            payload["controls"] = controls
        language = ("ja" if re.search(r"[\u3040-\u30ff]", spoken)
                    else self.language)
        payload["language"] = language
        req = urllib.request.Request(
            f"{self.base_url}/v2/generate", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            return resp.read()


def display_reply(text: str) -> str:
    """Remove voice directions while keeping the words shown in chat."""
    text = re.sub(r"\[[^\]]{1,80}\]", "", text or "")
    text = re.sub(r"</?(?:soft|whisper|slow|fast|forceful|emphasis|stress)>",
                  "", text, flags=re.IGNORECASE)
    text = re.sub(r"^[😊🤗😄🙂🎉✨💤🐾\s:]+", "", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def said_display(said: str) -> str:
    """Transcript without SenseVoice's leading language tag ([en]/[ja]/...)."""
    return re.sub(r"^\[[a-z]{2}\]\s*", "", (said or "").strip()).strip()


def transcribe(pcm24: bytes, language: str = "auto") -> str:
    """User's speech -> '[lang] text' via the local SenseVoice binary.
    Best-effort (empty = skip).
    """
    try:
        wav16 = pcm24_to_wav16(pcm24)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(wav16)
            path = tmp.name
        # cwd must be OUTSIDE the repo: sense-voice drops its fbank
        # feature dump (fbank_lfr_cmvn_feature.json) into cwd.
        import os as _os
        _wd = _os.path.expanduser("~/.cache/aiko-asr")
        _os.makedirs(_wd, exist_ok=True)
        try:
            result = subprocess.run(
                    [SENSEVOICE_BIN, "-m", SENSEVOICE_MODEL, "-l", language, path],
                    capture_output=True, timeout=120, cwd=_wd)
            if result.returncode:
                detail = result.stderr.decode("utf-8", "replace").strip()[-400:]
                raise RuntimeError(f"SenseVoice exited {result.returncode}: {detail}")
            out = result.stdout.decode("utf-8", "replace")
        finally:
            os.unlink(path)
        texts = []
        detected = None
        for line in out.splitlines():
            s = line.strip()
            if s and "] " in s:
                seg = s.split("] ", 1)[1].strip()
                # Preserve SenseVoice's language token before stripping metadata.
                match = re.search(r"<\|(en|ja|zh|yue|ko)\|>", seg, re.I)
                if match and detected is None:
                    detected = match.group(1).lower()
                seg = re.sub(r"<\|[^|>]*\|>", " ", seg)
                seg = re.sub(r"\s{2,}", " ", seg).strip()
                if seg:
                    texts.append(seg)
        text = " ".join(texts).strip()
        if not text:
            return ""
        # Cheap language tag from script: kana => Japanese, CJK => Chinese.
        if language != "auto":
            lang = language
        elif detected:
            lang = detected
        elif any("\u3040" <= ch <= "\u30ff" for ch in text):
            lang = "ja"
        elif any("\u4e00" <= ch <= "\u9fff" for ch in text):
            lang = "zh"
        else:
            lang = "en"
        return f"[{lang}] {text}"
    except Exception as exc:  # noqa: BLE001
        print(f"transcribe failed: {type(exc).__name__}: {exc}", flush=True)
        return ""


# --------------------------------------------------------------------------
# websocket session


async def page_turn(conn, config, tts, brain, history) -> None:
    """One hold-to-talk turn: mic PCM -> brain text, her-voice out."""
    buf = bytearray()
    MAX_TURN_BYTES = int(20 * MIC_RATE * 2)  # cap turns at 20 s of audio
    capped = False
    while True:
        frame = json.loads(await conn.recv())
        ftype = frame.get("type")
        if ftype == "audio_chunk":
            if capped:
                continue  # discard tail until end_turn, no second reply
            chunk = base64.b64decode(frame["data"])
            if len(buf) + len(chunk) > MAX_TURN_BYTES:
                capped = True
                await conn.send(json.dumps(
                    {"type": "status", "status": "Recording limit reached."}))
                continue
            buf.extend(chunk)
        elif ftype == "end_turn":
            break
    print(f"turn: received {len(buf)} PCM bytes ({len(buf)/2/24000:.2f}s)", flush=True)
    if not buf:
        await conn.send(json.dumps({"type": "transcript_done", "text":
                                    "I didn't receive any audio. Please try again."}))
        return
    await conn.send(json.dumps({"type": "status", "status": "thinking…"}))
    # Transcribe once with SenseVoice: show the user's words in their bubble
    # and pass the same transcript to the brain (language rule + tools).
    language = config.get("ASR_LANGUAGE", "auto").strip().lower()
    if language not in {"auto", "en", "ja", "zh", "yue", "ko"}:
        language = "auto"
    said = await asyncio.to_thread(transcribe, bytes(buf), language)
    heard = said_display(said)
    print(f"turn: ASR language={language}, detected={said[:5] if said else 'none'}", flush=True)
    await conn.send(json.dumps({"type": "heard", "text": heard or "(couldn't transcribe)"}))

    # Stream reply text from the brain; each sentence is handed to the TTS
    # after the final text is settled.
    loop = asyncio.get_running_loop()
    piece_q: "asyncio.Queue" = asyncio.Queue()

    def producer() -> None:
        try:
            for piece in brain.iter_pieces(bytes(buf), said=said, history=history):
                loop.call_soon_threadsafe(piece_q.put_nowait, ("piece", piece))
        except Exception as exc:  # noqa: BLE001
            import traceback; traceback.print_exc()
            loop.call_soon_threadsafe(piece_q.put_nowait, ("error", exc))
        finally:
            loop.call_soon_threadsafe(piece_q.put_nowait, ("done", None))

    threading.Thread(target=producer, daemon=True).start()

    # Buffer the whole reply before speaking: tool rounds (and the
    # numeric guard) may correct hallucinated figures mid-generation,
    # and only the final text must reach the voice.
    full = ""
    while True:
        kind, item = await piece_q.get()
        if kind == "done":
            break
        if kind == "error":
            await conn.send(json.dumps({"type": "status", "status":
                                        "Aiko's brain could not respond. Check the relay log."}))
            break
        full += item
        shown = display_reply(full)
        if shown:
            await conn.send(json.dumps({"type": "transcript", "text": shown}))
    full = full.strip()
    full_display = display_reply(full)
    if not full_display:
        full = full_display = "Sorry, I couldn't respond. Please try again."
        await conn.send(json.dumps({"type": "transcript", "text": full_display}))
    # One TTS call per sentence of the FINAL text.
    for m in re.finditer(r"[^.!?\u3002！？]+[.!?\u3002！？][\"'”)]*|[^.!?\u3002！？]+$",
                         full):
        sentence = m.group(0).strip()
        if not sentence:
            continue
        try:
            wav = await asyncio.to_thread(tts.speak, sentence)
        except Exception as exc:  # Keep the text and the session if voice fails.
            print(f"TTS failed: {type(exc).__name__}: {exc}", flush=True)
            await conn.send(json.dumps({"type": "status", "status":
                                        "Voice generation failed; the reply is shown above."}))
            break
        await conn.send(json.dumps({
            "type": "audio",
            "text": sentence,
            "data": base64.b64encode(wav).decode(),
        }))
    print(f"turn: reply {len(full)} chars, {full[:60]!r}", flush=True)
    await conn.send(json.dumps({"type": "transcript_done", "text": full_display}))



async def handler(conn, config, tts, brain) -> None:
    history = []
    try:
        while True:
            await page_turn(conn, config, tts, brain, history)
    except Exception as exc:  # noqa: BLE001 - keep the server alive per client
        import traceback; traceback.print_exc()
        print(f"session ended: {type(exc).__name__}: {exc}", flush=True)


# --------------------------------------------------------------------------
# static serving


def serve_static(connection: ServerConnection, request, config: dict):
    """Page on / and /mic-worklet.js; /ws falls through to the WS handler."""
    path = request.path.split("?", 1)[0]
    if path == WS_PATH:
        return None
    if path == "/":
        body = INDEX.read_bytes()
        content_type = "text/html; charset=utf-8"
    elif path == "/mic-worklet.js":
        body = MIC_WORKLET.read_bytes()
        content_type = "text/javascript; charset=utf-8"
    elif path == "/Aiko.vrm":
        return Response(http.HTTPStatus.OK, "OK",
                        Headers([("Content-Type", "model/gltf-binary"),
                                 ("Content-Length", str(VRM_FILE.stat().st_size)),
                                 ("Cache-Control", "no-store")]),
                        VRM_FILE.read_bytes())
    else:
        return connection.respond(http.HTTPStatus.NOT_FOUND, "Not found\n")
    headers = Headers([
        ("Content-Type", content_type),
        ("Content-Length", str(len(body))),
        ("Cache-Control", "no-store"),
    ])
    return Response(http.HTTPStatus.OK, "OK", headers, body)


def start_memory_maintenance(memory, config: dict, extractor=None,
                             log=print) -> None:
    """Run consolidate/reembed/forget, reflect and profile synthesis at
    startup and periodically."""
    try:
        interval_h = float(
            config.get("MEMORY_MAINTENANCE_INTERVAL_H", "12") or 12)
    except (TypeError, ValueError):
        interval_h = 12.0
    interval = max(0.05, interval_h) * 3600.0
    observe = (extractor is not None and
               (config.get("MEMORY_OBSERVATIONS", "1") or "1").lower()
               not in ("0", "false", "no", "off"))
    reflect = (extractor is not None and
               (config.get("MEMORY_REFLECT", "1") or "1").lower()
               not in ("0", "false", "no", "off"))

    def loop() -> None:
        while True:
            try:
                stats = memory.maintenance()
                if any(stats.values()):
                    log(f"memory maintenance: {stats}", flush=True)
            except Exception as exc:  # noqa: BLE001 - never stop the loop
                log(f"memory maintenance failed: {exc}", flush=True)
            if reflect:
                try:
                    result = extractor.reflect()
                    if result.get("supersede") or result.get("merge"):
                        log(f"memory reflect: {result}", flush=True)
                except Exception as exc:  # noqa: BLE001
                    log(f"memory reflect failed: {exc}", flush=True)
            if observe:
                try:
                    count = extractor.synthesize_observations()
                    if count:
                        log(f"memory observations: {count}", flush=True)
                except Exception as exc:  # noqa: BLE001
                    log(f"memory observations failed: {exc}", flush=True)
            time.sleep(interval)

    threading.Thread(target=loop, name="memory-maintenance",
                     daemon=True).start()


async def main(host: str, port: int, config: dict) -> None:
    tts_backend = config.get("TTS_BACKEND", "zonos3").lower()
    if tts_backend == "zonos3":
        tts = Zonos3TTS(
            config.get("ZONOS3_URL", "http://127.0.0.1:18089"),
            config.get("ZONOS3_REFERENCE_WAV", "models/aiko.wav"),
            config.get("ZONOS3_LANGUAGE", "en_us"),
            config.get("ZONOS3_CONTROLS", ""),
        )
    elif tts_backend == "irodori":
        tts = IrodoriTTS(config.get("IRODORI_URL", "http://127.0.0.1:18089"),
                         config.get("IRODORI_VOICE", "aiko"))
    else:
        raise ValueError(f"unknown TTS_BACKEND: {tts_backend}")
    memory = None
    extractor = None
    rerank_hook = None
    if Reranker is not None and config.get("RERANK_URL"):
        try:
            rerank_hook = Reranker(
                config.get("RERANK_URL", "http://127.0.0.1:18063"),
                model=config.get("RERANK_MODEL", "qwen3-reranker"),
            ).as_hook()
            print(f"reranker ready ({config.get('RERANK_MODEL', 'qwen3-reranker')} @ "
                  f"{config.get('RERANK_URL')})", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"reranker disabled: {exc}", flush=True)
    if MemoryStore is not None and config.get("MEMORY_ENABLED", "0") == "1":
        try:
            memory = MemoryStore(config.get("MEMORY_DB", str(ROOT / "memory.db")),
                                reranker=rerank_hook)
            print("WARNING: personal memory is shared by all connections; "
                  "enable only for a trusted single-user deployment", flush=True)
            print(f"memory ready ({memory.embedder.model})", flush=True)
            extractor = MemoryExtractor.from_config(memory, config)
            if extractor is not None:
                print(f"memory extraction on ({extractor.model} @ "
                      f"{extractor.endpoint})", flush=True)
            start_memory_maintenance(memory, config, extractor=extractor)
        except Exception as exc:  # noqa: BLE001
            print(f"memory disabled: {exc}", flush=True)
    knowledge = None
    if KnowledgeBase is not None and config.get("KNOWLEDGE_ENABLED", "1") != "0":
        try:
            kb_dir = os.path.expanduser(config.get(
                "KNOWLEDGE_DIR", str(ROOT / "knowledge")))
            kb_db = os.path.expanduser(config.get(
                "KNOWLEDGE_DB", str(ROOT / "knowledge.db")))
            knowledge = KnowledgeBase(kb_dir, db_path=kb_db,
                                     reranker=rerank_hook)
            if knowledge._vec_ready:
                vec_status = "on"
            elif knowledge._vec_mod is not None:
                vec_status = "loaded, no chunks yet" if not knowledge.chunk_count else "loaded"
            else:
                vec_status = "off"
            print(f"knowledge ready ({knowledge.chunk_count} chunks from "
                  f"{kb_dir}, model {knowledge.embed_model}, sqlite-vec "
                  f"{vec_status})", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"knowledge disabled: {exc}", flush=True)
    brain = GemmaBrain(
        config.get("GEMMA_URL", "http://127.0.0.1:18061"),
        config.get("SYSTEM", ""),
        memory=memory,
        extractor=extractor,
        knowledge=knowledge,
    )
    await asyncio.to_thread(brain.init)
    print(f"brain ready ({type(brain).__name__})", flush=True)
    origins = [f"http://localhost:{port}", f"http://127.0.0.1:{port}"]
    print(f"Open http://localhost:{port}", flush=True)
    async with serve(
        lambda page: handler(page, config, tts, brain),
        host, port, max_size=None, origins=origins,
        process_request=lambda conn, req: serve_static(conn, req, config),
    ):
        await asyncio.Future()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    cfg = load_env()
    cfg.setdefault("SOUL_FILE", str(pathlib.Path(__file__).resolve().parent / "SOUL.md"))
    cfg.setdefault("USER_NAME", "Oppa")
    cfg.setdefault("IRODORI_URL", "http://127.0.0.1:18089")
    cfg.setdefault("IRODORI_VOICE", "aiko")
    cfg.setdefault("GEMMA_URL", "http://127.0.0.1:18061")
    cfg.setdefault("INSTRUCTIONS", "You are a friendly voice assistant.")
    cfg["SYSTEM"] = load_system_prompt(cfg)
    port = args.port or int(cfg.get("PORT", "8092"))

    asyncio.run(main(args.host, port, cfg))
