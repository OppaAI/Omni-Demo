#!/usr/bin/env python3
"""Local layered memory for the omni relay.

Layers: working (last 7 chunks, in RAM), episodic (events: what was
said, when), semantic (facts/preferences), entity (people/things +
links), procedural (skills/how-to), prospective (reminders/intents).

Embeddings use the local Voyage 4 Nano server when EMBED_URL is set
(falling back to a stdlib hashing embedding if it is unreachable).
There is no heavy dependency (Python stdlib sqlite3/FTS5 + urllib) and
nothing leaves the machine. Storage is one SQLite file. The curated
Markdown knowledge base lives separately in knowledge.py / knowledge.db.

Recall follows the Aiko-chan shape, kept light: three candidate
passes (vector KNN, FTS5/BM25 keyword, entity-graph spreading) fused
with reciprocal-rank fusion, plus salience/recency, then a temporal
rerank that pulls strong candidates newest-first. No cross-encoder
is required; an optional reranker callable can be injected.
"""

from __future__ import annotations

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

from embeddings import (HASH_MODEL as _HASH_MODEL, REMOTE_MIN_COSINE,
                        Embedder, cosine as _cosine,
                        hash_embedding)

WORKING_CHUNKS = 7          # Miller 7 +/- 2
RECALL_TOP = 5
RRF_K = 60                  # reciprocal-rank fusion constant
_GRAPH_WEIGHT = 1.2         # entity-graph pass weight in the fusion
_STOPWORDS = frozenset(
    "a an and are as at be by do does for from how i in is it me my "
    "of on or that the to was what when where who why with you your "
    "remember recall tell".split())
_TOKEN = re.compile(r"[a-z0-9]+|[\u3040-\u30ff\u4e00-\u9fff]")
# FTS5's default unicode61 tokenizer keeps accented words and CJK
# runs whole; query terms must be cut the same way to match the index.
_FTS_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_CJK = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")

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


def _fts_tokens(text: str) -> list[str]:
    return _FTS_TOKEN.findall((text or "").lower())


def _mentions_name(text: str, name: str) -> bool:
    """Whole-name mention (casefolded inputs): 'Ann' does not match
    'planning', 'New York' does not match 'new recipe'. CJK names have
    no word boundaries, so they match as substrings."""
    if not name:
        return False
    if _CJK.search(name):
        return name in text
    return re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)",
                     text) is not None


# Embedder, hash_embedding and _cosine live in embeddings.py (imported above
# and re-exported here for existing callers/tests).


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
    def __init__(self, path: str | Path, embedder: Embedder | None = None,
                 reranker=None):
        self.path = str(path)
        self.embedder = embedder or Embedder()
        # Optional cross-encoder-style hook: reranker(query, hits) -> hits.
        # None by default; recall never requires it.
        self.reranker = reranker
        self.working = WorkingMemory()
        self._lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.executescript(_SCHEMA)
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(episodic)")}
        if "extracted" not in cols:  # migrate pre-extraction databases
            self.db.execute(
                "ALTER TABLE episodic ADD COLUMN extracted INTEGER DEFAULT 0")
        self.db.commit()  # index rollback must not undo the migration
        self._fts = self._init_fts()
        self.db.commit()

    # -- FTS5 keyword index -------------------------------------------
    def _init_fts(self) -> bool:
        """Create the FTS5 index and reconcile it with the source rows.

        A nonempty index is not proof of a complete one: an earlier
        failed index write leaves gaps. Compare indexed text against
        the source rows and rebuild on any mismatch. Any failure
        (no FTS5, disk full during backfill) returns False so recall
        uses the lexical fallback instead of losing memory entirely."""
        try:
            self.db.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts"
                " USING fts5(layer UNINDEXED, ref_id UNINDEXED, text)")
            indexed = {(layer, int(ref_id)): text
                       for layer, ref_id, text in self.db.execute(
                           "SELECT layer,ref_id,text FROM memories_fts")}
            wanted = {(layer, int(ref_id)): text
                      for layer, ref_id, text in self._all_texts()}
            if indexed != wanted:
                self.db.execute("DELETE FROM memories_fts")
                self.db.executemany(
                    "INSERT INTO memories_fts (layer,ref_id,text)"
                    " VALUES (?,?,?)",
                    [(layer, ref_id, text)
                     for (layer, ref_id), text in wanted.items()])
        except sqlite3.Error:
            self.db.rollback()
            return False  # lexical fallback; source rows stay readable
        return True

    def _all_texts(self):
        for row_id, user, reply in self.db.execute(
                "SELECT id,user_text,reply_text FROM episodic"):
            yield "episodic", row_id, f"{user} {reply}"
        for row_id, text in self.db.execute(
                "SELECT id,text FROM semantic"):
            yield "semantic", row_id, text
        for row_id, name, notes in self.db.execute(
                "SELECT id,name,notes FROM entity"):
            yield "entity", row_id, f"{name} {notes}"
        for row_id, name, steps in self.db.execute(
                "SELECT id,name,steps FROM procedural"):
            yield "procedural", row_id, f"{name} {steps}"
        for row_id, text in self.db.execute(
                "SELECT id,text FROM prospective WHERE done=0"):
            yield "prospective", row_id, text

    def _fts_upsert(self, layer: str, ref_id: int, text: str) -> None:
        """Keep the keyword index in step with a write (lock held)."""
        if not getattr(self, "_fts", False):
            return
        try:
            self.db.execute(
                "DELETE FROM memories_fts WHERE layer=? AND ref_id=?",
                (layer, ref_id))
            self.db.execute(
                "INSERT INTO memories_fts (layer,ref_id,text)"
                " VALUES (?,?,?)", (layer, ref_id, text))
            self.db.commit()
        except sqlite3.Error:
            self.db.rollback()
            self._fts = False  # never let the index break a write

    def _fts_delete(self, layer: str, ref_id: int) -> None:
        """Guarded index cleanup, same contract as _fts_upsert."""
        if not getattr(self, "_fts", False):
            return
        try:
            self.db.execute(
                "DELETE FROM memories_fts WHERE layer=? AND ref_id=?",
                (layer, ref_id))
            self.db.commit()
        except sqlite3.Error:
            self.db.rollback()
            self._fts = False  # never let the index break a write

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
            row_id = int(cur.lastrowid)
            self._fts_upsert("episodic", row_id,
                             f"{user_text} {reply_text}")
            self.working.add(user_text, reply_text)
            return row_id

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
            cur = self._write(
                "INSERT OR IGNORE INTO semantic (ts,kind,text,emotion,"
                "salience,embedding,embed_model,source_id)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (time.time(), kind, text, emo, sal, vec, model, source_id))
            if cur.rowcount <= 0:
                # Another store inserted it after our duplicate check;
                # lastrowid would point at an unrelated row. Do not
                # index under it, and report not-new.
                return False
            self._fts_upsert("semantic", int(cur.lastrowid), text)
            return True

    def _entity_write(self, sql: str, params: tuple, name: str) -> int:
        """Entity write + FTS refresh in one database transaction.

        BEGIN IMMEDIATE takes the write lock before reading the stored
        notes back, so another store cannot commit newer notes between
        our read and our index refresh and leave FTS describing stale
        text. The index update runs under a savepoint: if it fails,
        the entity write still commits and FTS disables itself."""
        with self._lock:
            self.db.commit()  # BEGIN IMMEDIATE needs no open transaction
            try:
                self.db.execute("BEGIN IMMEDIATE")
                self.db.execute(sql, params)
                row = self.db.execute(
                    "SELECT id,notes FROM entity WHERE name=?",
                    (name,)).fetchone()
                if getattr(self, "_fts", False):
                    try:
                        self.db.execute("SAVEPOINT fts_entity")
                        self.db.execute(
                            "DELETE FROM memories_fts"
                            " WHERE layer='entity' AND ref_id=?",
                            (int(row[0]),))
                        self.db.execute(
                            "INSERT INTO memories_fts (layer,ref_id,text)"
                            " VALUES ('entity',?,?)",
                            (int(row[0]), f"{name} {row[1]}"))
                        self.db.execute("RELEASE fts_entity")
                    except sqlite3.Error:
                        self.db.execute("ROLLBACK TO fts_entity")
                        self.db.execute("RELEASE fts_entity")
                        self._fts = False
                self.db.commit()
            except sqlite3.Error:
                self.db.rollback()
                raise
            return int(row[0])

    def upsert_entity(self, name: str, kind: str = "thing",
                      notes: str = "") -> int:
        return self._entity_write(
            "INSERT INTO entity (name,kind,notes,ts) VALUES (?,?,?,?)"
            " ON CONFLICT(name) DO UPDATE SET"
            " kind=CASE WHEN excluded.kind IN ('','thing')"
            " THEN entity.kind ELSE excluded.kind END,"
            " notes=CASE WHEN excluded.notes=''"
            " THEN entity.notes ELSE excluded.notes END,"
            " ts=excluded.ts",
            (name, kind, notes, time.time()), name)

    def _ensure_entity(self, name: str) -> int:
        """Create endpoint only if missing; never erase stored details."""
        return self._entity_write(
            "INSERT OR IGNORE INTO entity (name,kind,notes,ts)"
            " VALUES (?,?,?,?)", (name, "thing", "", time.time()), name)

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
            old = self.db.execute(
                "SELECT id FROM procedural WHERE name=?",
                (name,)).fetchone()
            cur = self._write(
                "INSERT OR REPLACE INTO procedural"
                " (ts,name,steps,embedding,embed_model) VALUES (?,?,?,?,?)",
                (time.time(), name, steps, vec, model))
            if old and int(old[0]) != int(cur.lastrowid or 0):
                # Guarded: cleanup failure must not fail the committed
                # replacement (extraction would skip remaining items).
                self._fts_delete("procedural", int(old[0]))
            if cur.lastrowid:
                self._fts_upsert("procedural", int(cur.lastrowid),
                                 f"{name} {steps}")
            return old is None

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
            cur = self._write(
                "INSERT INTO prospective (ts,due,text,embedding,embed_model)"
                " VALUES (?,?,?,?,?)",
                (time.time(), due, text, vec, model))
            if cur.lastrowid:
                self._fts_upsert("prospective", int(cur.lastrowid), text)
            return True

    # -- recall ------------------------------------------------------
    def recall(self, query: str, top: int = RECALL_TOP,
               now: float | None = None) -> list[dict]:
        with self._lock:
            return self._recall(query, top=top, now=now)

    def _candidates(self) -> dict:
        """Every recallable row keyed by (layer, id)."""
        cand: dict = {}

        def add(layer, row_id, text, ts, salience, embedding):
            cand[(layer, int(row_id))] = {
                "layer": layer, "id": int(row_id), "text": text,
                "ts": ts or 0.0, "salience": salience,
                "embedding": embedding, "passes": {}}

        for row_id, ts, user, reply, sal, emb in self.db.execute(
                "SELECT id,ts,user_text,reply_text,salience,embedding"
                " FROM episodic"):
            add("episodic", row_id,
                f"User said: {user} Aiko replied: {reply}",
                ts, sal or 0.3, emb)
        for row_id, ts, kind, text, sal, emb in self.db.execute(
                "SELECT id,ts,kind,text,salience,embedding FROM semantic"):
            add("semantic", row_id, f"{kind}: {text}", ts, sal or 0.4, emb)
        for row_id, ts, name, steps, emb in self.db.execute(
                "SELECT id,ts,name,steps,embedding FROM procedural"):
            add("procedural", row_id, f"skill {name}: {steps}",
                ts, 0.5, emb)
        for row_id, ts, text, emb in self.db.execute(
                "SELECT id,ts,text,embedding FROM prospective"
                " WHERE done=0"):
            add("prospective", row_id, f"reminder: {text}", ts, 0.6, emb)
        for row_id, name, kind, notes, ts in self.db.execute(
                "SELECT id,name,kind,notes,ts FROM entity"):
            add("entity", row_id, f"{name} ({kind}) {notes}".strip(),
                ts, 0.4,
                json.dumps(hash_embedding(name + " " + notes))
                if self.embedder.model == _HASH_MODEL else "[]")
        return cand

    def _vector_pass(self, cand: dict, query: str) -> None:
        qvec, qmodel = self.embedder.embed_with_model(query)
        qtoks = set(_tokens(query))
        min_rel = 0.05 if qmodel == _HASH_MODEL else REMOTE_MIN_COSINE
        ranked = []
        for item in cand.values():
            try:
                vec = json.loads(item["embedding"] or "[]")
            except json.JSONDecodeError:
                vec = []
            rel = _cosine(qvec, vec)
            if rel == 0.0 and qtoks:  # embedder changed: lexical fallback
                toks = set(_tokens(item["text"]))
                rel = len(qtoks & toks) / max(len(qtoks | toks), 1)
            item["relevance"] = rel
            if rel > min_rel:
                ranked.append(item)
        ranked.sort(key=lambda i: i["relevance"], reverse=True)
        for rank, item in enumerate(ranked):
            item["passes"]["vector"] = rank

    def _fts_pass(self, cand: dict, query: str) -> None:
        # Query terms cut like the index tokenizer (unicode61), so
        # Japanese runs and accented words can match; the lexical
        # fallback keeps the embedding tokenizer on both sides.
        cut = _fts_tokens if self._fts else _tokens
        toks = [t for t in dict.fromkeys(cut(query))
                if t not in _STOPWORDS]
        if not toks:
            return
        ranked = []
        if self._fts:
            match = " OR ".join(f'"{t}"' for t in toks)
            try:
                rows = self.db.execute(
                    "SELECT layer,ref_id,bm25(memories_fts)"
                    " FROM memories_fts WHERE memories_fts MATCH ?"
                    " ORDER BY bm25(memories_fts) LIMIT 50",
                    (match,)).fetchall()
            except sqlite3.Error:
                rows = []
            for layer, ref_id, _score in rows:  # BM25: lower is better
                item = cand.get((layer, int(ref_id)))
                if item is not None:
                    ranked.append(item)
        else:  # no FTS5 in this SQLite: token-overlap fallback
            qtoks = set(toks)
            scored = [(len(qtoks & set(_tokens(i["text"]))), i)
                      for i in cand.values()]
            ranked = [i for hits, i in sorted(
                scored, key=lambda p: p[0], reverse=True) if hits]
        for rank, item in enumerate(ranked):
            item["passes"]["fts"] = rank
            item["relevance"] = max(item.get("relevance", 0.0), 0.5)

    def _graph_pass(self, cand: dict, query: str) -> None:
        """Entity-graph spreading: entities named in the query activate
        their linked neighbours (decay per hop), and memories that
        mention an activated entity inherit its activation."""
        entities = {row_id: name for row_id, name in self.db.execute(
            "SELECT id,name FROM entity")}
        if not entities:
            return
        qlow = (query or "").casefold()
        activation: dict[int, float] = {}
        for row_id, name in entities.items():
            folded = (name or "").casefold()
            if folded and _mentions_name(qlow, folded):
                activation[int(row_id)] = 1.0
        if not activation:
            return
        neighbours: dict[int, set] = {}
        for src, dst in self.db.execute(
                "SELECT src,dst FROM entity_link"):
            neighbours.setdefault(int(src), set()).add(int(dst))
            neighbours.setdefault(int(dst), set()).add(int(src))
        frontier = dict(activation)
        for _hop in range(2):  # spread two hops, halving each time
            nxt: dict[int, float] = {}
            for node, act in frontier.items():
                for nb in neighbours.get(node, ()):
                    spread = act * 0.5
                    if spread > activation.get(nb, 0.0):
                        activation[nb] = spread
                        nxt[nb] = spread
            frontier = nxt
            if not frontier:
                break
        # Rank: entity rows by activation; other layers by the best
        # activated entity they mention.
        names = {row_id: (name or "").casefold()
                 for row_id, name in entities.items() if name}
        scored = []
        for item in cand.values():
            if item["layer"] == "entity":
                act = activation.get(item["id"], 0.0)
            else:
                text = item["text"].casefold()
                act = max((a for row_id, a in activation.items()
                           if names.get(row_id)
                           and _mentions_name(text, names[row_id])),
                          default=0.0)
            if act > 0:
                scored.append((act, item))
        scored.sort(key=lambda p: p[0], reverse=True)
        for rank, (act, item) in enumerate(scored):
            item["passes"]["graph"] = rank
            item["relevance"] = max(item.get("relevance", 0.0),
                                    0.5 * act)

    def _recall(self, query: str, top: int = RECALL_TOP,
                now: float | None = None) -> list[dict]:
        """Vector + FTS5 + entity-graph passes, RRF-fused, then a
        temporal rerank (strong candidates newest-first)."""
        now = now or time.time()
        cand = self._candidates()
        if not cand:
            return []
        self._vector_pass(cand, query)
        self._fts_pass(cand, query)
        self._graph_pass(cand, query)
        weights = {"vector": 1.0, "fts": 1.0, "graph": _GRAPH_WEIGHT}
        hits = []
        for item in cand.values():
            if not item["passes"]:
                continue
            rrf = sum(weights[p] / (RRF_K + rank)
                      for p, rank in item["passes"].items())
            age_days = max((now - (item["ts"] or now)) / 86400.0, 0.0)
            recency = math.exp(-age_days / 30.0)
            score = rrf + 0.002 * item["salience"] + 0.002 * recency
            hits.append({"layer": item["layer"], "text": item["text"],
                         "ts": item["ts"], "score": round(score, 6),
                         "relevance": round(item.get("relevance", 0.0), 4),
                         "passes": sorted(item["passes"])})
        hits.sort(key=lambda h: h["score"], reverse=True)
        if hits:  # temporal rerank: strong hits newest-first
            # No shortlist cut before this: a candidate past any fixed
            # cut can still clear the 0.8x threshold and belong in the
            # newest-first strong group.
            threshold = 0.8 * hits[0]["score"]
            strong = sorted((h for h in hits if h["score"] >= threshold),
                            key=lambda h: h["ts"], reverse=True)
            weak = [h for h in hits if h["score"] < threshold]
            hits = strong + weak
        hits = hits[:top]
        if self.reranker is not None:  # optional cross-encoder hook
            try:
                # Copies, so a hook that mutates then raises cannot
                # corrupt the hits recall falls back to.
                reranked = self.reranker(
                    query, [{**h, "passes": list(h["passes"])}
                            for h in hits])
                if isinstance(reranked, list) and reranked:
                    hits = reranked[:top]
            except Exception:  # noqa: BLE001 - rerank must not break recall
                pass
        return hits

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
            raw_steps = item.get("steps")
            if isinstance(raw_steps, (list, tuple)):
                raw_steps = "; ".join(
                    s.strip() for s in raw_steps if isinstance(s, str))
            steps = _str(raw_steps, 500)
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
 "prospective":[{"text":"...","due":"YYYY-MM-DD or null"}],
 "emotion":0.0,"salience":0.0}
Rules: only what the USER stated or clearly implied about themselves,
their preferences, people/things in their life, how-to knowledge they
taught, or future reminders/intents. Facts and preferences go in
semantic as short standalone statements (e.g. "User likes jasmine
tea"); do not split one entity's description into many duplicate facts.
Entities are people/pets/places/things that matter, with concise notes;
links connect related entities. procedural is ONLY reusable how-to
skills the user taught (e.g. "make tea") with steps as one string;
never put one-off events or appointments there - those are prospective.
Today's date is given in the user message: convert relative dates
(e.g. "next Monday") to YYYY-MM-DD in due. Do not extract the
assistant's claims, small talk, questions, or anything uncertain.
Empty lists when nothing qualifies. emotion/salience are 0..1 for the
turn (0 is fine)."""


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
                 transport=None, log=print, max_tokens: int = 512,
                 disable_thinking: bool = True):
        self.store = store
        self.endpoint = extract_endpoint(url)
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.transport = transport or self._http_transport
        self.log = log
        self.max_tokens = max_tokens
        self.disable_thinking = disable_thinking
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
        try:
            max_tokens = int(config.get("MEMORY_EXTRACT_MAX_TOKENS") or 512)
        except ValueError:
            max_tokens = 512
        disable_thinking = (config.get(
            "MEMORY_EXTRACT_DISABLE_THINKING", "1") or "1").lower() not in (
                "0", "false", "no", "off")
        return cls(store, url, model,
                   api_key=(config.get("MEMORY_EXTRACT_API_KEY") or ""),
                   timeout=timeout, max_tokens=max_tokens,
                   disable_thinking=disable_thinking)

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
        today = time.strftime("%Y-%m-%d")
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": _EXTRACT_PROMPT},
                {"role": "user",
                 "content": f"Today is {today}.\nUser: {user_text}\n"
                            f"Assistant: {reply_text}"},
            ],
        }
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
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
