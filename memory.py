#!/usr/bin/env python3
"""Local layered memory for the omni relay. Stdlib only by default.

Layers: working (last 7 chunks, in RAM), episodic (events: what was
said, when), semantic (facts/preferences), entity (people/things +
links), procedural (skills/how-to), prospective (reminders/intents).

Embeddings: voyage-4-nano when the optional `voyageai` package and
VOYAGE_API_KEY are present, else a local hashing embedding (token +
character n-grams). No heavy dependency is required and nothing
leaves the machine in the default path. Storage is one SQLite file.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import re
import sqlite3
import threading
import urllib.request
import time
from collections import deque
from pathlib import Path

WORKING_CHUNKS = 7          # Miller 7 +/- 2
RECALL_TOP = 5
_HASH_DIM = 256
_TOKEN = re.compile(r"[a-z0-9]+|[\u3040-\u30ff\u4e00-\u9fff]")

_EMOTION_WORDS = (
    "love", "happy", "sad", "angry", "scared", "excited", "tired",
    "miss", "sorry", "thank", "please", "important", "remember",
    "嬉しい", "悲しい", "好き", "ありがとう", "ごめん", "疲れ",
    "大事", "覚えて", "心配", "楽し",
)


def emotion_score(text: str) -> float:
    """Cheap salience heuristic in [0, 1]; not a sentiment model."""
    low = (text or "").lower()
    hits = sum(1 for w in _EMOTION_WORDS if w in low)
    bang = min(low.count("!") + low.count("！"), 3)
    return min(1.0, 0.15 * hits + 0.1 * bang)


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall((text or "").lower())


def hash_embedding(text: str, dim: int = _HASH_DIM) -> list[float]:
    vec = [0.0] * dim
    toks = _tokens(text)
    grams = toks + [a + b for a, b in zip(toks, toks[1:])]
    for gram in grams:
        digest = hashlib.md5(gram.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        vec[idx] += 1.0 if digest[4] % 2 == 0 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


class Embedder:
    """voyage-4-nano if available, else local hashing. Never raises."""

    def __init__(self) -> None:
        self.model = "hash-256"
        self._client = None
        if os.getenv("VOYAGE_API_KEY"):
            try:
                import voyageai  # optional, not in requirements

                self._client = voyageai.Client()
                self.model = "voyage-4-nano"
            except Exception:  # noqa: BLE001 - fall back to local
                self._client = None

    def embed(self, text: str) -> list[float]:
        return self.embed_with_model(text)[0]

    def embed_with_model(self, text: str) -> tuple[list[float], str]:
        """Vector plus the backend that actually produced it."""
        if self._client is not None:
            try:
                result = self._client.embed(
                    [text], model=self.model, input_type="document")
                return list(result.embeddings[0]), self.model
            except Exception:  # noqa: BLE001 - local fallback per call
                pass
        return hash_embedding(text), "hash-256"


_SCHEMA = """
CREATE TABLE IF NOT EXISTS episodic (
    id INTEGER PRIMARY KEY, ts REAL, user_text TEXT, reply_text TEXT,
    emotion REAL, salience REAL, embedding TEXT, embed_model TEXT,
    consolidated INTEGER DEFAULT 0, extracted INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS semantic (
    id INTEGER PRIMARY KEY, ts REAL, kind TEXT, text TEXT UNIQUE,
    emotion REAL, salience REAL, embedding TEXT, embed_model TEXT,
    source_id INTEGER);
CREATE TABLE IF NOT EXISTS entity (
    id INTEGER PRIMARY KEY, name TEXT UNIQUE, kind TEXT,
    notes TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS entity_link (
    src INTEGER, dst INTEGER, relation TEXT,
    PRIMARY KEY (src, dst, relation));
CREATE TABLE IF NOT EXISTS procedural (
    id INTEGER PRIMARY KEY, ts REAL, name TEXT UNIQUE, steps TEXT,
    embedding TEXT, embed_model TEXT);
CREATE TABLE IF NOT EXISTS prospective (
    id INTEGER PRIMARY KEY, ts REAL, due REAL, text TEXT,
    done INTEGER DEFAULT 0, embedding TEXT, embed_model TEXT);
"""


class WorkingMemory:
    """Last 7 chunks (turns) held in RAM, oldest dropped first."""

    def __init__(self, capacity: int = WORKING_CHUNKS) -> None:
        self.chunks: deque = deque(maxlen=capacity)

    def add(self, user_text: str, reply_text: str) -> None:
        self.chunks.append((user_text, reply_text))

    def as_text(self) -> str:
        return "\n".join(f"User: {u}\nAiko: {r}" for u, r in self.chunks)


class MemoryStore:
    def __init__(self, path: str | Path, embedder: Embedder | None = None):
        self.path = str(path)
        self.embedder = embedder or Embedder()
        self.working = WorkingMemory()
        self._lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.executescript(_SCHEMA)
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(episodic)")}
        if "extracted" not in cols:  # migrate pre-extraction databases
            self.db.execute(
                "ALTER TABLE episodic ADD COLUMN extracted INTEGER DEFAULT 0")
        self.db.commit()

    # -- writes ------------------------------------------------------
    def _vec(self, text: str) -> tuple[str, str]:
        vec, model = self.embedder.embed_with_model(text)
        return json.dumps(vec), model

    def _write(self, sql: str, params: tuple) -> sqlite3.Cursor:
        """Execute + commit under lock; roll back on error (caller holds
        the lock, or this acquires it - RLock, so nesting is fine)."""
        with self._lock:
            try:
                cur = self.db.execute(sql, params)
                self.db.commit()
                return cur
            except sqlite3.Error:
                self.db.rollback()
                raise

    def save_turn(self, user_text: str, reply_text: str,
                  ts: float | None = None) -> int:
        user_text = (user_text or "").strip()
        reply_text = (reply_text or "").strip()
        emo = emotion_score(user_text + " " + reply_text)
        vec, model = self._vec(user_text + " " + reply_text)
        with self._lock:
            cur = self._write(
                "INSERT INTO episodic (ts,user_text,reply_text,emotion,"
                "salience,embedding,embed_model) VALUES (?,?,?,?,?,?,?)",
                (ts or time.time(), user_text, reply_text, emo,
                 0.3 + 0.7 * emo, vec, model))
            self.working.add(user_text, reply_text)
            return int(cur.lastrowid)

    def add_semantic(self, text: str, kind: str = "fact",
                     source_id: int | None = None,
                     emotion: float | None = None,
                     salience: float | None = None) -> bool:
        """Insert a fact/preference. True if new; exact (case-insensitive)
        duplicates are ignored, so re-extraction is idempotent. A
        conflicting newer statement is kept alongside the old one with
        its own timestamp; recall recency favours the newer."""
        text = " ".join((text or "").split())
        if not text:
            return False
        emo = emotion_score(text) if emotion is None else _clamp01(emotion)
        sal = (0.4 + 0.6 * emo) if salience is None else _clamp01(salience)
        vec, model = self._vec(text)  # may be a network call: no lock held
        with self._lock:
            folded = text.casefold()
            if any(r[0].casefold() == folded for r in
                   self.db.execute("SELECT text FROM semantic")):
                return False
            self._write(
                "INSERT OR IGNORE INTO semantic (ts,kind,text,emotion,"
                "salience,embedding,embed_model,source_id)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (time.time(), kind, text, emo, sal, vec, model, source_id))
            return True

    def upsert_entity(self, name: str, kind: str = "thing",
                      notes: str = "") -> int:
        with self._lock:
            self._write(
                "INSERT INTO entity (name,kind,notes,ts) VALUES (?,?,?,?)"
                " ON CONFLICT(name) DO UPDATE SET"
                " kind=CASE WHEN excluded.kind IN ('','thing')"
                " THEN entity.kind ELSE excluded.kind END,"
                " notes=CASE WHEN excluded.notes=''"
                " THEN entity.notes ELSE excluded.notes END,"
                " ts=excluded.ts",
                (name, kind, notes, time.time()))
            row = self.db.execute(
                "SELECT id FROM entity WHERE name=?", (name,)).fetchone()
            return int(row[0])

    def _ensure_entity(self, name: str) -> int:
        """Create endpoint only if missing; never erase stored details."""
        with self._lock:
            self._write(
                "INSERT OR IGNORE INTO entity (name,kind,notes,ts)"
                " VALUES (?,?,?,?)", (name, "thing", "", time.time()))
            row = self.db.execute(
                "SELECT id FROM entity WHERE name=?", (name,)).fetchone()
            return int(row[0])

    def link_entities(self, src: str, dst: str, relation: str) -> bool:
        with self._lock:
            a = self._ensure_entity(src)
            b = self._ensure_entity(dst)
            cur = self._write(
                "INSERT OR IGNORE INTO entity_link VALUES (?,?,?)",
                (a, b, relation))
            return cur.rowcount > 0

    def add_procedural(self, name: str, steps: str) -> bool:
        """Insert or replace a skill; True only if the name is new."""
        vec, model = self._vec(name + " " + steps)
        with self._lock:
            is_new = self.db.execute(
                "SELECT 1 FROM procedural WHERE name=?",
                (name,)).fetchone() is None
            self._write(
                "INSERT OR REPLACE INTO procedural"
                " (ts,name,steps,embedding,embed_model) VALUES (?,?,?,?,?)",
                (time.time(), name, steps, vec, model))
            return is_new

    def add_prospective(self, text: str,
                        due: float | None = None) -> bool:
        text = " ".join((text or "").split())
        if not text:
            return False
        vec, model = self._vec(text)  # may be a network call: no lock held
        with self._lock:
            folded = text.casefold()
            if any(r[0].casefold() == folded for r in self.db.execute(
                    "SELECT text FROM prospective WHERE done=0")):
                return False
            self._write(
                "INSERT INTO prospective (ts,due,text,embedding,embed_model)"
                " VALUES (?,?,?,?,?)",
                (time.time(), due, text, vec, model))
            return True

    # -- recall ------------------------------------------------------
    def recall(self, query: str, top: int = RECALL_TOP,
               now: float | None = None) -> list[dict]:
        with self._lock:
            return self._recall(query, top=top, now=now)

    def _recall(self, query: str, top: int = RECALL_TOP,
                now: float | None = None) -> list[dict]:
        """Score = 0.65 relevance + 0.20 salience + 0.15 recency decay."""
        now = now or time.time()
        qvec = self.embedder.embed(query)
        qtoks = set(_tokens(query))
        scored: list[dict] = []

        def consider(layer: str, text: str, ts: float, salience: float,
                     embedding: str) -> None:
            try:
                vec = json.loads(embedding or "[]")
            except json.JSONDecodeError:
                vec = []
            rel = _cosine(qvec, vec)
            if rel == 0.0 and qtoks:  # embedder changed: lexical fallback
                toks = set(_tokens(text))
                rel = len(qtoks & toks) / max(len(qtoks | toks), 1)
            age_days = max((now - (ts or now)) / 86400.0, 0.0)
            recency = math.exp(-age_days / 30.0)
            score = 0.65 * rel + 0.20 * salience + 0.15 * recency
            scored.append({"layer": layer, "text": text,
                           "score": round(score, 4),
                           "relevance": round(rel, 4)})

        for ts, user, reply, sal, emb in self.db.execute(
                "SELECT ts,user_text,reply_text,salience,embedding"
                " FROM episodic"):
            consider("episodic", f"User said: {user} Aiko replied: {reply}",
                     ts, sal or 0.3, emb)
        for ts, kind, text, sal, emb in self.db.execute(
                "SELECT ts,kind,text,salience,embedding FROM semantic"):
            consider("semantic", f"{kind}: {text}", ts, sal or 0.4, emb)
        for ts, name, steps, emb in self.db.execute(
                "SELECT ts,name,steps,embedding FROM procedural"):
            consider("procedural", f"skill {name}: {steps}", ts, 0.5, emb)
        for ts, text, emb in self.db.execute(
                "SELECT ts,text,embedding FROM prospective WHERE done=0"):
            consider("prospective", f"reminder: {text}", ts, 0.6, emb)
        for name, kind, notes, ts in self.db.execute(
                "SELECT name,kind,notes,ts FROM entity"):
            consider("entity", f"{name} ({kind}) {notes}".strip(),
                     ts, 0.4, json.dumps(hash_embedding(name + " " + notes))
                     if self.embedder.model == "hash-256" else "[]")

        scored.sort(key=lambda item: item["score"], reverse=True)
        return [s for s in scored if s["relevance"] > 0.05][:top]

    def context_for(self, query: str, top: int = RECALL_TOP) -> str:
        hits = self.recall(query, top=top)
        if not hits:
            return ""
        lines = "\n".join(f"- [{h['layer']}] {h['text']}" for h in hits)
        return ("Memories that may be relevant (use naturally, do not "
                f"recite):\n{lines}\n")

    # -- consolidation ----------------------------------------------
    _FACT_PATTERNS = (
        (re.compile(r"\bmy name is ([A-Za-z]+(?:[ '-](?!and\b|but\b)"
                r"[A-Za-z]+){0,2})", re.I),
         "name", "User's name is {}"),
        (re.compile(r"\bi (?:really )?(?:like|love|prefer) ([^.!?]{2,80})",
                    re.I), "preference", "User likes {}"),
        (re.compile(r"\bi live in ([^.!?]{2,60})", re.I),
         "fact", "User lives in {}"),
        (re.compile(r"(?:^|[.!?,]\s*)(?:please\s+|aiko[,\s]+)?"
                r"remember\s+(?:that\s+)?([^.!?]{3,120})", re.I),
         "fact", "{}"),
    )

    def consolidate(self) -> int:
        """Episodic -> semantic: lift simple stated facts/preferences."""
        with self._lock:
            return self._consolidate()

    def _consolidate(self) -> int:
        made = 0
        rows = self.db.execute(
            "SELECT id,user_text FROM episodic WHERE consolidated=0"
        ).fetchall()
        for row_id, user_text in rows:
            text = re.sub(r"^\[[a-z]{2}\]\s*", "", user_text or "")
            for pattern, kind, template in self._FACT_PATTERNS:
                if "remember" in pattern.pattern and \
                        text.strip().endswith("?"):
                    continue  # a question, not a memory request
                match = pattern.search(text)
                if match:
                    fact = template.format(match.group(1).strip(" ."))
                    if self.add_semantic(fact, kind=kind,
                                         source_id=row_id):
                        made += 1
            try:
                self.db.execute(
                    "UPDATE episodic SET consolidated=1 WHERE id=?",
                    (row_id,))
                self.db.commit()
            except sqlite3.Error:
                self.db.rollback()
                raise
        return made

    def apply_extraction(self, data: dict,
                         source_id: int | None = None) -> dict:
        """Write one extractor result into the derived layers.

        Episodic is the raw, immutable source and is never rewritten
        here; only its `extracted` flag is set. Returns per-layer
        counts of new rows."""
        counts = {"semantic": 0, "entity": 0, "link": 0,
                  "procedural": 0, "prospective": 0}
        if not isinstance(data, dict):
            return counts
        emo = data.get("emotion")
        sal = data.get("salience")
        for item in _items(data.get("semantic")):
            kind = item.get("kind")
            if kind not in ("fact", "preference"):
                kind = "fact"
            if self.add_semantic(_str(item.get("text"), 300), kind=kind,
                                 source_id=source_id,
                                 emotion=item.get("emotion", emo),
                                 salience=item.get("salience", sal)):
                counts["semantic"] += 1
        for item in _items(data.get("entities")):
            name = _str(item.get("name"), 80)
            if name:
                with self._lock:
                    is_new = self.db.execute(
                        "SELECT 1 FROM entity WHERE name=?",
                        (name,)).fetchone() is None
                    self.upsert_entity(
                        name, kind=_str(item.get("kind"), 40) or "thing",
                        notes=_str(item.get("notes"), 300))
                counts["entity"] += 1 if is_new else 0
        for item in _items(data.get("links")):
            src = _str(item.get("src"), 80)
            dst = _str(item.get("dst"), 80)
            rel = _str(item.get("relation"), 80)
            if src and dst and rel and self.link_entities(src, dst, rel):
                counts["link"] += 1
        for item in _items(data.get("procedural")):
            name = _str(item.get("name"), 80)
            steps = _str(item.get("steps"), 500)
            if name and steps and self.add_procedural(name, steps):
                counts["procedural"] += 1
        for item in _items(data.get("prospective")):
            if self.add_prospective(_str(item.get("text"), 300),
                                    due=_parse_due(item.get("due"))):
                counts["prospective"] += 1
        if source_id is not None:
            self._write("UPDATE episodic SET extracted=1 WHERE id=?",
                        (source_id,))
        return counts

    def close(self) -> None:
        with self._lock:
            self.db.close()


def _str(value, limit: int) -> str:
    """String field or empty; nulls/containers never become text."""
    return value.strip()[:limit] if isinstance(value, str) else ""


def _clamp01(value) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _items(value) -> list:
    return [v for v in value if isinstance(v, dict)][:20] \
        if isinstance(value, list) else []


def _parse_due(value) -> float | None:
    """Epoch seconds, or an ISO date/datetime string, else None."""
    if isinstance(value, (int, float)) and value > 0:
        return float(value)
    if isinstance(value, str) and value.strip():
        try:
            from datetime import datetime
            return datetime.fromisoformat(
                value.strip().replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


_EXTRACT_PROMPT = """You extract long-term memories from one conversation turn.
Return ONLY a JSON object, no prose, with these keys:
{"semantic":[{"kind":"fact"|"preference","text":"..."}],
 "entities":[{"name":"...","kind":"person|cat|place|thing","notes":"..."}],
 "links":[{"src":"...","dst":"...","relation":"..."}],
 "procedural":[{"name":"...","steps":"..."}],
 "prospective":[{"text":"...","due":"ISO date or null"}],
 "emotion":0.0,"salience":0.0}
Rules: only what the USER stated or clearly implied about themselves,
their preferences, people/things in their life, how-to knowledge they
taught, or future reminders/intents. Facts and preferences go in
semantic (write them as standalone statements, e.g. "User likes
jasmine tea"). Do not extract the assistant's claims, small talk,
questions, or anything uncertain. Empty lists when nothing qualifies.
emotion/salience are 0..1 for the turn."""


def extract_endpoint(url: str) -> str:
    """Accept a server base, a /v1 base, or the full endpoint."""
    url = url.strip().rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url + "/v1/chat/completions"


def parse_extraction(content: str) -> dict:
    """Parse the model's JSON, tolerating code fences / surrounding text."""
    text = (content or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("extractor returned no JSON object")
    data = json.loads(text[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("extractor JSON is not an object")
    return data


class MemoryExtractor:
    """Background LLM extraction; never blocks a reply.

    Turns are queued after the reply/TTS path and extracted on one
    worker thread against a local OpenAI-compatible endpoint. Off
    unless MEMORY_EXTRACT_URL and MEMORY_EXTRACT_MODEL are configured
    (point them at the same llama-server as the brain, or a small
    model). Failures are logged and the episodic row stays
    extracted=0; the raw turn is never modified."""

    def __init__(self, store: MemoryStore, url: str, model: str,
                 api_key: str = "", timeout: float = 60.0,
                 transport=None, log=print):
        self.store = store
        self.endpoint = extract_endpoint(url)
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.transport = transport or self._http_transport
        self.log = log
        self._q: queue.Queue = queue.Queue(maxsize=64)
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    @classmethod
    def from_config(cls, store: MemoryStore, config: dict):
        url = (config.get("MEMORY_EXTRACT_URL") or "").strip()
        model = (config.get("MEMORY_EXTRACT_MODEL") or "").strip()
        if not url or not model:
            return None  # optional, off by default
        try:
            timeout = float(config.get("MEMORY_EXTRACT_TIMEOUT") or 60)
        except ValueError:
            timeout = 60.0
        return cls(store, url, model,
                   api_key=(config.get("MEMORY_EXTRACT_API_KEY") or ""),
                   timeout=timeout)

    def submit(self, episodic_id: int | None, user_text: str,
               reply_text: str) -> bool:
        """Queue one turn; returns False (dropped) if the queue is full."""
        try:
            self._q.put_nowait((episodic_id, user_text, reply_text))
            return True
        except queue.Full:
            self.log("memory extract: queue full, turn dropped")
            return False

    def _worker(self) -> None:
        while True:
            episodic_id, user_text, reply_text = self._q.get()
            try:
                self.extract_turn(episodic_id, user_text, reply_text)
            except Exception as exc:  # noqa: BLE001 - log, keep going
                self.log(f"memory extract failed: {exc}")
            finally:
                self._q.task_done()

    def extract_turn(self, episodic_id: int | None, user_text: str,
                     reply_text: str) -> dict:
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": _EXTRACT_PROMPT},
                {"role": "user",
                 "content": f"User: {user_text}\nAssistant: {reply_text}"},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        resp = self.transport(self.endpoint, payload, headers, self.timeout)
        content = resp["choices"][0]["message"]["content"]
        data = parse_extraction(content)
        counts = self.store.apply_extraction(data, source_id=episodic_id)
        self.log(f"memory extract: {counts}")
        return counts

    @staticmethod
    def _http_transport(url, payload, headers, timeout):
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(), headers=headers,
            method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))



def default_db_path(explicit: str | None = None) -> str:
    """--db > MEMORY_DB env > MEMORY_DB in .env beside this file
    (same config the relay reads) > memory.db beside this file."""
    if explicit:
        return explicit
    if os.getenv("MEMORY_DB"):
        return os.environ["MEMORY_DB"]
    env_file = Path(__file__).resolve().parent / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == "MEMORY_DB":
                return value.strip().strip('"').strip("'")
    return str(Path(__file__).resolve().parent / "memory.db")


if __name__ == "__main__":  # nightly consolidation entry point
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=None)
    parser.add_argument("--consolidate", action="store_true")
    args = parser.parse_args()
    store = MemoryStore(default_db_path(args.db))
    if args.consolidate:
        print(f"consolidated: {store.consolidate()} new semantic memories")
