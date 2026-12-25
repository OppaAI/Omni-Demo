#!/usr/bin/env python3
"""Local embeddings shared by memory.py and knowledge.py (stdlib only).

Uses a local OpenAI-compatible embedding server (llama-server serving the
Voyage 4 Nano GGUF, e.g. http://127.0.0.1:18062) when EMBED_URL is set;
otherwise — or when the server is unreachable — falls back to a local
hashing embedding (256-dim token + character n-gram) so recall and the
knowledge base never stop working. Nothing leaves the machine.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import urllib.request

HASH_MODEL = "hash-256"
HASH_DIM = 256
# Cosine gate for real embedding models: unrelated pairs on voyage-4-nano
# sit around 0.15-0.28, relevant ones around 0.34+.
REMOTE_MIN_COSINE = 0.32
_BATCH = 64
_TOKEN = re.compile(r"[a-z0-9]+|[\u3040-\u30ff\u4e00-\u9fff]")


def tokens(text: str) -> list[str]:
    return _TOKEN.findall((text or "").lower())


def hash_embedding(text: str, dim: int = HASH_DIM) -> list[float]:
    vec = [0.0] * dim
    toks = tokens(text)
    grams = toks + [a + b for a, b in zip(toks, toks[1:])]
    for gram in grams:
        digest = hashlib.md5(gram.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        vec[idx] += 1.0 if digest[4] % 2 == 0 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


class Embedder:
    """Local embedding client with automatic hashing fallback."""

    def __init__(self, url: str | None = None, model: str | None = None,
                 timeout: float = 30.0) -> None:
        if url is None:
            url = os.getenv("EMBED_URL", "")
        self.url = (url or "").strip().rstrip("/")
        self.remote_model = (model or os.getenv("EMBED_MODEL")
                             or "voyage-4-nano")
        self.timeout = timeout
        self.model = self.remote_model if self.url else HASH_MODEL
        self._retry_at = 0.0
        self._warned = False

    def _request(self, texts: list[str]) -> list[list[float]]:
        payload = json.dumps(
            {"model": self.remote_model, "input": texts}).encode()
        req = urllib.request.Request(
            f"{self.url}/v1/embeddings", data=payload,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.load(resp)
        entries = data.get("data") or []
        if len(entries) != len(texts):
            raise ValueError(
                f"embedding server returned {len(entries)} vectors "
                f"for {len(texts)} inputs")
        entries.sort(key=lambda e: e.get("index", 0))
        return [list(e["embedding"]) for e in entries]

    def _try_remote(self, texts: list[str]) -> list[list[float]] | None:
        if not self.url or time.monotonic() < self._retry_at:
            return None
        try:
            out: list[list[float]] = []
            for i in range(0, len(texts), _BATCH):
                out.extend(self._request(texts[i:i + _BATCH]))
            return out
        except Exception as exc:  # noqa: BLE001 - fall back to hashing
            self._retry_at = time.monotonic() + 15.0
            if not self._warned:
                self._warned = True
                print(f"embedding server unavailable ({self.url}: {exc}); "
                      f"falling back to {HASH_MODEL}", flush=True)
            return None

    def embed_many_with_model(
            self, texts: list[str]) -> list[tuple[list[float], str]]:
        if not texts:
            return []
        vecs = self._try_remote(texts)
        if vecs is not None:
            return [(v, self.remote_model) for v in vecs]
        return [(hash_embedding(t), HASH_MODEL) for t in texts]

    def embed_with_model(self, text: str) -> tuple[list[float], str]:
        """Vector plus the backend that actually produced it."""
        vecs = self.embed_many_with_model([text])
        return vecs[0] if vecs else (hash_embedding(text), HASH_MODEL)

    def embed(self, text: str) -> list[float]:
        return self.embed_with_model(text)[0]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [v for v, _ in self.embed_many_with_model(texts)]
