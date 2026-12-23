#!/usr/bin/env python3
"""Omni relay: browser mic -> Gemma 4 E4B (llama-server :18061)
-> Irodori-TTS her-voice (speech.cpp :18089) -> browser. Three.js avatar page.

Config comes from ./.env (see README.md).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import re
import ssl
import time
import threading
import subprocess
import sys
import tempfile
import wave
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

WS_PATH = "/ws"

MIC_RATE = 24000       # mic-worklet posts 24 kHz mono
THINKER_RATE = 16000   # thinker audio frontend is 16 kHz

SENSEVOICE_BIN = os.getenv("SENSEVOICE_BIN",
                           os.path.expanduser("~/sensevoice-cpp/build/bin/sense-voice-main"))
SENSEVOICE_MODEL = os.getenv(
    "SENSEVOICE_MODEL",
    os.path.expanduser("~/sensevoice-cpp/models/sense-voice-small-q8_0.gguf"))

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
    """Lean voice prompt (SOUL distilled) — full SOUL made a small model hedge."""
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
        "from their results - never guess a temperature or a city."
    )


def _ssl_unverified():
    """Context for the omni server's self-signed cert."""
    return ssl._create_unverified_context()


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
    """Strip emoji/markup that choke the TTS (same idea as Aiko-chan's speak.py)."""
    text = re.sub(r"\*+", "", text)
    text = text.replace("—", ", ").replace("–", ", ").replace("`", "")
    text = re.sub(r"\[|\]|\(|\)", " ", text)
    # drop emoji & pictographs (keep letters, digits, punctuation, CJK)
    text = re.sub(
        r"[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F]+", "", text)
    return " ".join(text.split()).strip()


# --------------------------------------------------------------------------
# Legacy brain: MiniCPM-o (BRAIN=omni; GemmaBrain is the default)


class Omni:
    """Legacy brain: MiniCPM-o via llama-omni-server (unused by default).

    Kept switchable with BRAIN=omni; the shipped default is GemmaBrain.
    """

    def __init__(self, base: str, model_dir: str, output_dir: str,
                 voice_audio: str, system: str):
        self.base = base
        self.model_dir = model_dir
        self.output_dir = output_dir
        self.voice_audio = voice_audio
        self.system = system
        self.cnt = 0
        self.round_idx = 0

    def init(self) -> None:
        import urllib.request
        body = json.dumps({
            "media_type": 2, "use_tts": True, "duplex_mode": False,
            "model_dir": self.model_dir, "tts_bin_dir": f"{self.model_dir}/tts",
            "tts_gpu_layers": 100, "token2wav_device": "gpu:0",
            "output_dir": self.output_dir,
            "voice_audio": self.voice_audio,
            "voice_clone_prompt": "",
            "assistant_prompt": self.system or "You are a friendly voice assistant.",
        }).encode()
        req = urllib.request.Request(f"{self.base}/v1/stream/omni_init", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120, context=_ssl_unverified()) as resp:
            payload = json.load(resp)
        if not payload.get("success"):
            raise RuntimeError(f"omni_init failed: {payload}")

    def iter_pieces(self, pcm24: bytes):
        """Prefill pcm, then yield incremental text pieces from the SSE stream.

        Genuinely incremental: urllib yields lines as they arrive, so the first
        sentence is available well before the full reply.
        """
        import urllib.request
        wav16 = pcm24_to_wav16(pcm24)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(wav16)
            tmp.flush()
            path = tmp.name
        try:
            body = json.dumps({
                "audio_path_prefix": path, "img_path_prefix": "",
                "cnt": self.cnt,
            }).encode()
            req = urllib.request.Request(f"{self.base}/v1/stream/prefill", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30, context=_ssl_unverified()) as resp:
                resp.read()
            self.cnt += 1

            body = json.dumps({
                "stream": True, "round_idx": self.round_idx,
                # MiniCPM stops at the first pause by default; give replies room
                "n_predict": 200,
            }).encode()
            req = urllib.request.Request(f"{self.base}/v1/stream/decode", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120, context=_ssl_unverified()) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    piece = event.get("content") or event.get("text")
                    if piece:
                        yield piece
            self.round_idx += 1
        finally:
            os.unlink(path)

    def turn(self, pcm24: bytes) -> str:
        """Mic PCM (24k) -> reply text (speech handled separately)."""
        import urllib.request
        wav16 = pcm24_to_wav16(pcm24)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(wav16)
            path = tmp.name
        try:
            body = json.dumps({
                "audio_path_prefix": path, "img_path_prefix": "",
                "cnt": self.cnt,
            }).encode()
            req = urllib.request.Request(f"{self.base}/v1/stream/prefill", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30, context=_ssl_unverified()) as resp:
                resp.read()
            self.cnt += 1

            texts = []
            body = json.dumps({
                "stream": True, "round_idx": self.round_idx,
                # MiniCPM stops at the first pause by default; give replies room
                "n_predict": 200,
            }).encode()
            req = urllib.request.Request(f"{self.base}/v1/stream/decode", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120, context=_ssl_unverified()) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if event.get("content"):
                        texts.append(event["content"])
                    if event.get("text"):
                        texts.append(event["text"])
            self.round_idx += 1
            return "".join(texts).strip()
        finally:
            os.unlink(path)


# --------------------------------------------------------------------------
# Gemma 4 brain (llama-server chat completions, audio in)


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
]


def run_tool(name: str, arguments: dict) -> str:
    """Execute a local tool; returns a short text result for the model."""
    try:
        if name == "check_time":
            from datetime import datetime, timezone
            return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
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
            import urllib.request
            geo_url = ("https://geocoding-api.open-meteo.com/v1/search"
                       "?name=" + urllib.request.quote(city) + "&count=1")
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
    """Gemma 4 E4B brain: mic audio -> llama-server /v1/chat/completions.

    Same interface as Omni (init / iter_pieces) so page_turn is unchanged.
    Stateless per request except a small rolling history (last 3 turns);
    thinking is disabled for low latency (measured TTFT ~0.3s cold).
    """

    def __init__(self, base: str, system: str):
        self.base = base.rstrip("/")
        self.system = system
        self.history: list = []

    def init(self) -> None:
        with urllib.request.urlopen(f"{self.base}/health", timeout=15) as resp:
            if resp.status != 200:
                raise RuntimeError(f"gemma server not healthy: {resp.status}")

    def iter_pieces(self, pcm24: bytes):
        """Yield incremental reply text pieces (SSE from llama-server)."""
        wav16 = pcm24_to_wav16(pcm24)
        audio_b64 = base64.b64encode(wav16).decode()
        # ASR transcript anchors tool-routing on the text path (audio-only
        # turns make Gemma answer from its audio prior without calling).
        said = transcribe(pcm24)
        globals()["_last_said"] = said
        # Reply in the SAME language as the spoken turn (Gemma defaults
        # to English otherwise, whatever the question language).
        _lang_tag = None
        if said.startswith("[ja]"):
            _lang_tag = "Japanese"
        elif said.startswith("[en]"):
            _lang_tag = "English"
        lang_rule = f" Reply in {_lang_tag}." if _lang_tag else ""
        if said:
            prompt = (f"The person just said: {said!r} "
                      "(transcribed from the audio). Reply as Aiko in "
                      "character: short, spoken-style, 2-4 sentences, "
                      "no lists or markup." + lang_rule)
        else:
            prompt = ("Reply as Aiko in character: short, spoken-style, "
                      "2-4 sentences, no lists or markup." + lang_rule)
        content = [
            {"type": "input_audio",
             "input_audio": {"data": audio_b64, "format": "wav"}},
            {"type": "text", "text": prompt},
        ]
        messages = ([{"role": "system", "content": self.system}]
                    if self.system else []) + self.history +                    [{"role": "user", "content": content}]
        final_text = ""
        for _round in range(3):  # tool-call rounds
            body = json.dumps({
                "model": "gemma-4-E4B-it",
                "messages": messages,
                "temperature": 0.3,
                "max_tokens": 400,
                "stream": True,
                "tools": TOOLS,
                "tool_choice": "auto",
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
                    said_here = globals().get("_last_said", "") or ""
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
                                         run_tool(tool_name, tool_args))})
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
                result = run_tool(c["name"], args)
                messages.append({"role": "tool", "tool_call_id": c["id"],
                                 "content": json.dumps(result)})
        # Rolling history (last 3 turns) so follow-ups keep context.
        self.history.append({"role": "user", "content": content})
        self.history.append({"role": "assistant", "content": final_text})
        self.history = self.history[-6:]
        yield final_text


# --------------------------------------------------------------------------
# her voice (MioTTS)


class MioTTS:
    """Legacy voice: MioTTS server (TTS=miotts; default is IrodoriTTS).

    Kept switchable for Jetson-side deployments.
    """

    def __init__(self, base_url: str, ref_key: str):
        self.base_url = base_url
        self.ref_key = ref_key

    def speak(self, text: str) -> bytes:
        """Text -> WAV bytes (native rate, via mio-tts-server /mio/tts/stream)."""
        payload = json.dumps({
            "text": sanitize(text) or "Hello.",
            "reference_key": self.ref_key,
            "temp": 0.8,
            "top_p": 0.95,
            "n_predict": 600,
        }).encode()

        def _post() -> bytes:
            req = urllib.request.Request(
                f"{self.base_url}/mio/tts/stream", data=payload,
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.read()

        return _post()


class IrodoriTTS:
    """Irodori-TTS v5 server (OpenAI-compatible /v1/audio/speech).

    Voice from a registered reference file (voices/<name>.wav on the
    server, e.g. 'aiko'). Returns WAV bytes like MioTTS.speak.
    """

    def __init__(self, base_url: str, voice: str):
        self.base_url = base_url
        self.voice = voice

    def speak(self, text: str) -> bytes:
        """Text -> WAV bytes (48kHz) via Irodori-TTS server."""
        payload = json.dumps({
            "model": "Irodori-TTS-v5-Small-PDD-4step",
            "input": sanitize(text) or "Hello.",
            "voice": self.voice,
            "response_format": "wav",
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/v1/audio/speech", data=payload,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            return resp.read()


def transcribe(pcm24: bytes) -> str:
    """User's speech -> text (language auto) for tool-routing + input bubble.
    Best-effort (empty = skip). Bypasses faster-whisper's file decode path
    (broken av.open kwarg) by feeding a numpy array directly.
    """
    try:
        wav16 = pcm24_to_wav16(pcm24)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(wav16)
            path = tmp.name
        try:
            out = subprocess.run(
                [SENSEVOICE_BIN, "-m", SENSEVOICE_MODEL, path],
                capture_output=True, timeout=120).stdout.decode("utf-8", "replace")
        finally:
            os.unlink(path)
        texts = []
        for line in out.splitlines():
            s = line.strip()
            if s and "] " in s:
                texts.append(s.split("] ", 1)[1].strip())
        text = " ".join(texts).strip()
        if not text:
            return ""
        # Cheap language tag from script: kana => Japanese, CJK => Chinese.
        if any("\u3040" <= ch <= "\u30ff" for ch in text):
            lang = "ja"
        elif any("\u4e00" <= ch <= "\u9fff" for ch in text):
            lang = "zh"
        else:
            lang = "en"
        return f"[{lang}] {text}"
    except Exception as exc:  # noqa: BLE001
        print(f"transcribe failed: {type(exc).__name__}: {exc}", flush=True)
        return ""


_WHISPER = None


# --------------------------------------------------------------------------
# websocket session


async def page_turn(conn: ServerConnection, config: dict, tts: MioTTS,
                    omni: "Omni") -> None:
    """One hold-to-talk turn: mic PCM -> omni text, MioTTS her-voice out."""
    buf = bytearray()
    MAX_TURN_BYTES = int(20 * MIC_RATE * 2)  # cap turns at 20 s of audio
    while True:
        frame = json.loads(await conn.recv())
        ftype = frame.get("type")
        if ftype == "audio_chunk":
            buf.extend(base64.b64decode(frame["data"]))
        elif ftype == "end_turn":
            break
    print(f"turn: received {len(buf)} PCM bytes ({len(buf)/2/24000:.2f}s)", flush=True)
    if not buf:
        return
    await conn.send(json.dumps({"type": "status", "status": "thinking…"}))

    # Stream reply text from omni piece-by-piece; each complete sentence is
    # handed to MioTTS immediately so speech starts long before the reply ends.
    loop = asyncio.get_running_loop()
    piece_q: "asyncio.Queue" = asyncio.Queue()

    def producer() -> None:
        try:
            for piece in omni.iter_pieces(bytes(buf)):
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
    try:
        while True:
            kind, item = await piece_q.get()
            if kind == "done":
                break
            if kind == "error":
                raise item
            full += item
            await conn.send(json.dumps({
                "type": "transcript",
                "text": re.sub(r"^[😊🤗😄🙂🎉✨💤🐾\s]+", "", full, flags=re.M).strip(),
            }))
    finally:
        pass
    full = re.sub(r"^[😊🤗😄🙂🎉✨💤🐾\s]+", "", full, flags=re.M).strip()
    # One TTS call per sentence of the FINAL text.
    for m in re.finditer(r"[^.!?\u3002！？]+[.!?\u3002！？][\"'”)]*|[^.!?\u3002！？]+$",
                         full):
        sentence = m.group(0).strip()
        if not sentence:
            continue
        wav = await asyncio.to_thread(tts.speak, sentence)
        await conn.send(json.dumps({
            "type": "audio",
            "text": sentence,
            "data": base64.b64encode(wav).decode(),
        }))
    print(f"turn: reply {len(full)} chars, {full[:60]!r}", flush=True)
    await conn.send(json.dumps({"type": "transcript_done", "text": full}))



async def handler(conn: ServerConnection, config: dict, tts: MioTTS,
                  omni: "Omni") -> None:
    try:
        while True:
            await page_turn(conn, config, tts, omni)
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


async def main(host: str, port: int, config: dict) -> None:
    if config.get("BRAIN", "omni") == "gemma" and \
            config.get("TTS", "miotts") == "irodori":
        tts = IrodoriTTS(config.get("IRODORI_URL", "http://127.0.0.1:18089"),
                         config.get("IRODORI_VOICE", "aiko"))
    else:
        tts = MioTTS(config.get("MIOTTS_URL", "http://127.0.0.1:18089"),
                     config.get("MIOTTS_REF", "aiko"))
    if config.get("BRAIN", "omni") == "gemma":
        omni = GemmaBrain(
            config.get("GEMMA_URL", "http://127.0.0.1:18061"),
            config.get("SYSTEM", ""),
        )
    else:
        omni = Omni(
            config.get("OMNI_URL", "https://127.0.0.1:19080"),
            config.get("OMNI_MODEL_DIR", "/var/tmp/minicpmo45"),
            config.get("OMNI_OUT", "/tmp/opencode/omni_out"),
            os.path.expanduser(config.get("VOICE_AUDIO", "~/Aiko-chan/assets/Aiko.wav")),
            config.get("SYSTEM", ""),
        )
    await asyncio.to_thread(omni.init)
    print(f"brain ready ({type(omni).__name__})", flush=True)
    origins = [f"http://localhost:{port}", f"http://127.0.0.1:{port}"]
    print(f"Open http://localhost:{port}", flush=True)
    async with serve(
        lambda page: handler(page, config, tts, omni),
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
    cfg.setdefault("SOUL_FILE", "~/Aiko-chan/persona/SOUL.md")
    cfg.setdefault("USER_NAME", "Oppa")
    cfg.setdefault("MIOTTS_URL", "http://127.0.0.1:18089")
    cfg.setdefault("MIOTTS_REF", "aiko")
    cfg.setdefault("OMNI_URL", "https://127.0.0.1:19080")
    cfg.setdefault("OMNI_MODEL_DIR", "/var/tmp/minicpmo45")
    cfg.setdefault("OMNI_OUT", "/tmp/opencode/omni_out")
    cfg.setdefault("BRAIN", "omni")
    cfg.setdefault("TTS", "irodori")
    cfg.setdefault("IRODORI_URL", "http://127.0.0.1:18089")
    cfg.setdefault("IRODORI_VOICE", "aiko")
    cfg.setdefault("GEMMA_URL", "http://127.0.0.1:18061")
    cfg.setdefault("VOICE_AUDIO", "~/Aiko-chan/assets/Aiko.wav")
    cfg.setdefault("INSTRUCTIONS", "You are a friendly voice assistant.")
    cfg["SYSTEM"] = load_system_prompt(cfg)
    port = args.port or int(cfg.get("PORT", "8092"))

    asyncio.run(main(args.host, port, cfg))
