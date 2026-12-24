#!/usr/bin/env python3
"""Minimal Kokoro-ONNX TTS server: POST /v1/audio/speech -> WAV (OpenAI shape).

Usage:
    ./.venv/bin/python kokoro_server.py --model kokoro-v1.0.onnx \
        --voices voices-kokorokoe.bin --port 18089
Voice pool: the bundled tensor file plus a custom numpy 'aiko' tensor.
"""
import argparse
import io
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import soundfile as sf  # noqa: F401  (kokoro dependency chain sanity)

from kokoro_onnx import Kokoro

K = None
LOCK = threading.Lock()

# Kokorokoe-style code-switching (EN+JA in one pass), ported from
# ~/kokorokoe/examples/codeswitch.py.
import re
import unicodedata

SEGMENT = re.compile(
    r"\[(\w+)\](.*?)\[/\1\]"
    r"|([\u3040-\u30ff\u4e00-\u9fff\u3005]+)"
    r"|([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ' ]*)"
    r"|(\d+(?:[.,]\d+)*)"
    r"|([^\W\u3040-\u30ff\u4e00-\u9fff\u3005A-Za-zÀ-ÖØ-öø-ÿ]+)"
    r"|(\s+|[^\w\s])",
    re.S,
)
LANG = {"ja": "ja", "en": "en-us", "yue": "yue"}


def segments(text: str):
    text = unicodedata.normalize("NFKC", text)
    out = []
    pending = ""
    for m in SEGMENT.finditer(text):
        tag, tagged, japanese, latin, digits, word, other = m.groups()
        if tag:
            out.append((pending + tagged, LANG.get(tag, tag))); pending = ""
        elif japanese:
            out.append((pending + japanese, "ja")); pending = ""
        elif latin and latin.strip():
            out.append((pending + latin.strip(), "en-us")); pending = ""
        elif digits:
            if out:
                out[-1] = (out[-1][0] + " " + digits, out[-1][1])
            else:
                out.append((pending + digits, "en-us")); pending = ""
        elif word:
            if out:
                out[-1] = (out[-1][0] + word, out[-1][1])
            else:
                out.append((pending + word, "en-us")); pending = ""
        elif other:
            if out:
                out[-1] = (out[-1][0] + other, out[-1][1])
            elif other.strip():
                pending += other
    return [(t, l) for t, l in out if t.strip()]


_ja_g2p = None


def phonemize(kokoro, t, lang):
    global _ja_g2p
    if lang == "ja":
        if _ja_g2p is None:
            from misaki import ja

            _ja_g2p = ja.JAG2P()
        phonemes = _ja_g2p(t)[0]
        trail = t.rstrip()
        punct = {"。": ".", "、": ",", "！": "!", "？": "?"}
        if trail and trail[-1] in punct and not phonemes.rstrip().endswith(punct[trail[-1]]):
            phonemes = phonemes.rstrip() + punct[trail[-1]]
        return phonemes
    return kokoro.tokenizer.phonemize(t, lang)


def speak_codeswitch(kokoro, text, voice="aiko", speed=1.0):
    """One model run over per-language phoneme segments."""
    phonemes = " ".join(phonemize(kokoro, t, lang) for t, lang in segments(text))
    if len(phonemes) > 510:
        raise ValueError(
            f"{len(phonemes)} phonemes exceeds the 510 single-run limit; "
            "split the text by sentence and call once per chunk"
        )
    return kokoro.create(phonemes, voice=voice, speed=speed, is_phonemes=True)


def load(model: str, voices: str):
    global K
    K = Kokoro(model, voices)


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/audio/speech":
            self.send_response(404); self.end_headers(); return
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        req = json.loads(body)
        text = (req.get("input") or "").strip()
        voice = req.get("voice") or "aiko"
        if not text:
            self.send_response(400); self.end_headers(); return
        with LOCK:
            samples, rate = speak_codeswitch(K, text, voice=voice)
        buf = io.BytesIO()
        with sf.SoundFile(buf, "w", samplerate=int(rate), channels=1,
                          subtype="PCM_16", format="WAV") as f:
            f.write(np.asarray(samples, dtype=np.float32).reshape(-1, 1))
        data = buf.getvalue()
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
        self.wfile.write(b'{"status": "ok"}' if self.path == "/health" else b"{}")

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--voices", required=True)
    ap.add_argument("--port", type=int, default=18089)
    args = ap.parse_args()
    load(args.model, args.voices)
    print("kokoro ready", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()


if __name__ == "__main__":
    main()
