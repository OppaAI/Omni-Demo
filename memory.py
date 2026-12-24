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
import re
import sqlite3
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
        if self._client is not None:
            try:
                result = self._client.embed(
                    [text], model=self.model, input_type="document")
                return list(result.embeddings[0])
            except Exception:  # noqa: BLE001 - local fallback per call
                pass
        return hash_embedding(text)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS episodic (
    id INTEGER PRIMARY KEY, ts REAL, user_text TEXT, reply_text TEXT,
    emotion REAL, salience REAL, embedding TEXT, embed_model TEXT,
    consolidated INTEGER DEFAULT 0);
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
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.executescript(_SCHEMA)
        self.db.commit()

    # -- writes ------------------------------------------------------
    def _vec(self, text: str) -> str:
        return json.dumps(self.embedder.embed(text))

    def save_turn(self, user_text: str, reply_text: str,
                  ts: float | None = None) -> int:
        user_text = (user_text or "").strip()
        reply_text = (reply_text or "").strip()
        emo = emotion_score(user_text + " " + reply_text)
        cur = self.db.execute(
            "INSERT INTO episodic (ts,user_text,reply_text,emotion,"
            "salience,embedding,embed_model) VALUES (?,?,?,?,?,?,?)",
            (ts or time.time(), user_text, reply_text, emo,
             0.3 + 0.7 * emo, self._vec(user_text + " " + reply_text),
             self.embedder.model))
        self.db.commit()
        self.working.add(user_text, reply_text)
        return int(cur.lastrowid)

    def add_semantic(self, text: str, kind: str = "fact",
                     source_id: int | None = None) -> None:
        text = text.strip()
        if not text:
            return
        emo = emotion_score(text)
        self.db.execute(
            "INSERT OR IGNORE INTO semantic (ts,kind,text,emotion,"
            "salience,embedding,embed_model,source_id)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (time.time(), kind, text, emo, 0.4 + 0.6 * emo,
             self._vec(text), self.embedder.model, source_id))
        self.db.commit()

    def upsert_entity(self, name: str, kind: str = "thing",
                      notes: str = "") -> int:
        self.db.execute(
            "INSERT INTO entity (name,kind,notes,ts) VALUES (?,?,?,?)"
            " ON CONFLICT(name) DO UPDATE SET kind=excluded.kind,"
            " notes=excluded.notes, ts=excluded.ts",
            (name, kind, notes, time.time()))
        self.db.commit()
        row = self.db.execute(
            "SELECT id FROM entity WHERE name=?", (name,)).fetchone()
        return int(row[0])

    def link_entities(self, src: str, dst: str, relation: str) -> None:
        a = self.upsert_entity(src)
        b = self.upsert_entity(dst)
        self.db.execute(
            "INSERT OR IGNORE INTO entity_link VALUES (?,?,?)",
            (a, b, relation))
        self.db.commit()

    def add_procedural(self, name: str, steps: str) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO procedural"
            " (ts,name,steps,embedding,embed_model) VALUES (?,?,?,?,?)",
            (time.time(), name, steps, self._vec(name + " " + steps),
             self.embedder.model))
        self.db.commit()

    def add_prospective(self, text: str, due: float | None = None) -> None:
        self.db.execute(
            "INSERT INTO prospective (ts,due,text,embedding,embed_model)"
            " VALUES (?,?,?,?,?)",
            (time.time(), due, text, self._vec(text),
             self.embedder.model))
        self.db.commit()

    # -- recall ------------------------------------------------------
    def recall(self, query: str, top: int = RECALL_TOP,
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
        for name, kind, notes in self.db.execute(
                "SELECT name,kind,notes FROM entity"):
            consider("entity", f"{name} ({kind}) {notes}".strip(),
                     now, 0.4, json.dumps(hash_embedding(name + " " + notes))
                     if self.embedder.model == "hash-256" else "[]")

        scored.sort(key=lambda item: item["score"], reverse=True)
        return [s for s in scored[:top] if s["relevance"] > 0.05]

    def context_for(self, query: str, top: int = RECALL_TOP) -> str:
        hits = self.recall(query, top=top)
        if not hits:
            return ""
        lines = "\n".join(f"- [{h['layer']}] {h['text']}" for h in hits)
        return ("Memories that may be relevant (use naturally, do not "
                f"recite):\n{lines}\n")

    # -- consolidation ----------------------------------------------
    _FACT_PATTERNS = (
        (re.compile(r"\bmy name is ([A-Za-z][\w -]{0,40})", re.I),
         "name", "User's name is {}"),
        (re.compile(r"\bi (?:really )?(?:like|love|prefer) ([^.!?]{2,80})",
                    re.I), "preference", "User likes {}"),
        (re.compile(r"\bi live in ([^.!?]{2,60})", re.I),
         "fact", "User lives in {}"),
        (re.compile(r"\bremember (?:that )?([^.!?]{3,120})", re.I),
         "fact", "{}"),
    )

    def consolidate(self) -> int:
        """Episodic -> semantic: lift simple stated facts/preferences."""
        made = 0
        rows = self.db.execute(
            "SELECT id,user_text FROM episodic WHERE consolidated=0"
        ).fetchall()
        for row_id, user_text in rows:
            text = re.sub(r"^\[[a-z]{2}\]\s*", "", user_text or "")
            for pattern, kind, template in self._FACT_PATTERNS:
                match = pattern.search(text)
                if match:
                    fact = template.format(match.group(1).strip(" ."))
                    before = self.db.execute(
                        "SELECT COUNT(*) FROM semantic WHERE text=?",
                        (fact,)).fetchone()[0]
                    self.add_semantic(fact, kind=kind, source_id=row_id)
                    made += 0 if before else 1
            self.db.execute(
                "UPDATE episodic SET consolidated=1 WHERE id=?", (row_id,))
        self.db.commit()
        return made

    def close(self) -> None:
        self.db.close()


if __name__ == "__main__":  # nightly consolidation entry point
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="memory.db")
    parser.add_argument("--consolidate", action="store_true")
    args = parser.parse_args()
    store = MemoryStore(args.db)
    if args.consolidate:
        print(f"consolidated: {store.consolidate()} new semantic memories")
