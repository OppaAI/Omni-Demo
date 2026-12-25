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

from embeddings import (HASH_MODEL as _HASH_MODEL, REMOTE_MIN_COSINE,
                        Embedder, cosine as _cosine,
                        hash_embedding)

WORKING_CHUNKS = 7          # Miller 7 +/- 2
RECALL_TOP = 5
RRF_K = 60                  # reciprocal-rank fusion constant
_GRAPH_WEIGHT = 1.2         # entity-graph pass weight in the fusion
_RERANK_POOL_EXTRA = 8      # recall a wider pool when a reranker is set

# Forgetting curve (Ebbinghaus-style), adapted from Aiko-chan for one user.
# score = (1 + log1p(access_count)) * 0.5 ** (days_since_access / H_eff)
# H_eff stretches with salience and distinct recall days. Rows below the
# threshold after the grace period are soft-archived (status='archived'),
# kept on disk, and excluded from recall - never hard-deleted.
FORGET_HALF_LIFE_DAYS = float(os.getenv("FORGET_HALF_LIFE_DAYS", "21.0"))
FORGET_CLEANUP_THRESHOLD = float(
    os.getenv("FORGET_CLEANUP_THRESHOLD", "0.02"))
FORGET_GRACE_PERIOD_DAYS = float(
    os.getenv("FORGET_GRACE_PERIOD_DAYS", "35.0"))
FORGET_SALIENCE_GAMMA = float(os.getenv("FORGET_SALIENCE_GAMMA", "0.5"))
FORGET_SPACING_GAMMA = float(os.getenv("FORGET_SPACING_GAMMA", "0.35"))
FORGET_ACCESS_CAP = 255

_PROTECTED_FACT = re.compile(
    r"\b(my name|i am|i'm|birthday|allerg|medical|safety|emergency|"
    r"from now on|always|never|remember)\b|"
    r"名前|誕生日|アレルギー|忘れないで", re.IGNORECASE)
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


def _load_sqlite_vec(db: sqlite3.Connection):
    """Load sqlite-vec when installed; return module or None (Python
    cosine fallback keeps memory working without the extension)."""
    try:
        import sqlite_vec
    except Exception:  # noqa: BLE001 - optional extension
        return None
    try:
        db.enable_load_extension(True)
        sqlite_vec.load(db)
        return sqlite_vec
    except Exception:  # noqa: BLE001
        return None
    finally:
        try:
            db.enable_load_extension(False)
        except Exception:  # noqa: BLE001
            pass


_VEC_LAYERS = ("episodic", "semantic", "entity", "procedural",
               "prospective", "observation")
_VEC_SELECT = {
    "episodic":
        "SELECT id,embedding,embed_model FROM episodic"
        " WHERE status IS NULL OR status='active'",
    "semantic":
        "SELECT id,embedding,embed_model FROM semantic"
        " WHERE status IS NULL OR status='active'",
    "entity":
        "SELECT id,embedding,embed_model FROM entity",
    "procedural":
        "SELECT id,embedding,embed_model FROM procedural",
    "prospective":
        "SELECT id,embedding,embed_model FROM prospective WHERE done=0",
    "observation":
        "SELECT id,embedding,embed_model FROM observation"
        " WHERE status IS NULL OR status='active'",
}


def _alias_list(raw) -> list[str]:
    """Normalize stored JSON / model-provided aliases to a string list."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (ValueError, TypeError):
            raw = [raw] if raw.strip() else []
    if not isinstance(raw, (list, tuple)):
        return []
    out = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            out.append(item.strip()[:80])
    return out


def _merge_aliases(existing, incoming, canonical: str) -> list[str]:
    seen = {canonical.casefold()}
    out: list[str] = []
    for name in list(_alias_list(existing)) + list(incoming):
        if not isinstance(name, str) or not name.strip():
            continue
        folded = name.strip().casefold()
        if folded in seen:
            continue
        seen.add(folded)
        out.append(name.strip()[:80])
    return out


def decay_score(access_count: int, last_access: float | None,
                created: float, salience: float = 0.0,
                access_days: int = 0, now: float | None = None) -> float:
    """Ebbinghaus-style retention score for one memory row."""
    now = time.time() if now is None else now
    base = last_access if last_access else created
    days = max(0.0, (now - (base or now)) / 86400.0)
    strength = 1.0 + math.log1p(min(max(int(access_count or 0), 0),
                                    FORGET_ACCESS_CAP))
    h_eff = max(FORGET_HALF_LIFE_DAYS, 1e-6)
    h_eff *= 1.0 + max(0.0, FORGET_SALIENCE_GAMMA) * _clamp01(salience)
    day_n = max(int(access_days or 0), 0)
    if day_n > 0 and FORGET_SPACING_GAMMA > 0:
        h_eff *= 1.0 + FORGET_SPACING_GAMMA * math.log1p(day_n)
    return float(strength) * (0.5 ** (days / h_eff))


# Embedder, hash_embedding and _cosine live in embeddings.py (imported above
# and re-exported here for existing callers/tests).


_SCHEMA = """
CREATE TABLE IF NOT EXISTS episodic (
    id INTEGER PRIMARY KEY, ts REAL, user_text TEXT, reply_text TEXT,
    emotion REAL, salience REAL, embedding TEXT, embed_model TEXT,
    consolidated INTEGER DEFAULT 0, extracted INTEGER DEFAULT 0,
    access_count INTEGER DEFAULT 0, access_days INTEGER DEFAULT 0,
    last_access REAL, last_access_day INTEGER DEFAULT 0,
    status TEXT DEFAULT 'active');
CREATE TABLE IF NOT EXISTS semantic (
    id INTEGER PRIMARY KEY, ts REAL, kind TEXT, text TEXT UNIQUE,
    emotion REAL, salience REAL, embedding TEXT, embed_model TEXT,
    source_id INTEGER, access_count INTEGER DEFAULT 0,
    access_days INTEGER DEFAULT 0, last_access REAL,
    last_access_day INTEGER DEFAULT 0, status TEXT DEFAULT 'active',
    superseded_by INTEGER);
CREATE TABLE IF NOT EXISTS entity (
    id INTEGER PRIMARY KEY, name TEXT UNIQUE, kind TEXT,
    notes TEXT, ts REAL, aliases TEXT DEFAULT '[]',
    embedding TEXT, embed_model TEXT);
CREATE TABLE IF NOT EXISTS entity_link (
    src INTEGER, dst INTEGER, relation TEXT,
    PRIMARY KEY (src, dst, relation));
CREATE TABLE IF NOT EXISTS procedural (
    id INTEGER PRIMARY KEY, ts REAL, name TEXT UNIQUE, steps TEXT,
    embedding TEXT, embed_model TEXT);
CREATE TABLE IF NOT EXISTS prospective (
    id INTEGER PRIMARY KEY, ts REAL, due REAL, text TEXT,
    done INTEGER DEFAULT 0, embedding TEXT, embed_model TEXT);
CREATE TABLE IF NOT EXISTS observation (
    id INTEGER PRIMARY KEY, ts REAL, text TEXT UNIQUE,
    evidence INTEGER DEFAULT 1, embedding TEXT, embed_model TEXT,
    status TEXT DEFAULT 'active');
CREATE TABLE IF NOT EXISTS memory_meta (
    key TEXT PRIMARY KEY, value TEXT);
"""

_MIGRATIONS = {
    "episodic": {
        "access_count": "INTEGER DEFAULT 0",
        "access_days": "INTEGER DEFAULT 0",
        "last_access": "REAL",
        "last_access_day": "INTEGER DEFAULT 0",
        "status": "TEXT DEFAULT 'active'",
    },
    "semantic": {
        "access_count": "INTEGER DEFAULT 0",
        "access_days": "INTEGER DEFAULT 0",
        "last_access": "REAL",
        "last_access_day": "INTEGER DEFAULT 0",
        "status": "TEXT DEFAULT 'active'",
        "superseded_by": "INTEGER",
    },
    "entity": {
        "aliases": "TEXT DEFAULT '[]'",
        "embedding": "TEXT",
        "embed_model": "TEXT",
    },
}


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
        for table, columns in _MIGRATIONS.items():
            have = {r[1] for r in self.db.execute(
                f"PRAGMA table_info({table})")}
            for name, ddl in columns.items():
                if name not in have:
                    self.db.execute(
                        f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(episodic)")}
        if "extracted" not in cols:  # migrate pre-extraction databases
            self.db.execute(
                "ALTER TABLE episodic ADD COLUMN extracted INTEGER DEFAULT 0")
        self.db.commit()  # index rollback must not undo the migration
        self._fts = self._init_fts()
        self._vec_mod = _load_sqlite_vec(self.db)
        self._vec_ready = False
        self._vec_dim = 0
        self._vec_model = ""
        self._init_vec()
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
                "SELECT id,user_text,reply_text FROM episodic"
                " WHERE status IS NULL OR status='active'"):
            yield "episodic", row_id, f"{user} {reply}"
        for row_id, text in self.db.execute(
                "SELECT id,text FROM semantic"
                " WHERE status IS NULL OR status='active'"):
            yield "semantic", row_id, text
        for row_id, name, notes, aliases in self.db.execute(
                "SELECT id,name,notes,aliases FROM entity"):
            alias_text = " ".join(_alias_list(aliases))
            yield "entity", row_id, f"{name} {alias_text} {notes}".strip()
        for row_id, name, steps in self.db.execute(
                "SELECT id,name,steps FROM procedural"):
            yield "procedural", row_id, f"{name} {steps}"
        for row_id, text in self.db.execute(
                "SELECT id,text FROM prospective WHERE done=0"):
            yield "prospective", row_id, text
        for row_id, text in self.db.execute(
                "SELECT id,text FROM observation"
                " WHERE status IS NULL OR status='active'"):
            yield "observation", row_id, text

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

    # -- sqlite-vec cosine index (per layer, rowid = layer row id) ----
    def _init_vec(self) -> None:
        """Restore/rebuild the sqlite-vec tables from stored rows."""
        self._vec_ready = False
        self._vec_dim = 0
        self._vec_model = ""
        if self._vec_mod is None:
            return
        try:
            counts: dict[tuple[str, int], int] = {}
            for layer in _VEC_LAYERS:
                for _rid, emb, model in self.db.execute(_VEC_SELECT[layer]):
                    try:
                        vec = json.loads(emb or "[]")
                    except (TypeError, json.JSONDecodeError):
                        continue
                    if isinstance(vec, list) and vec:
                        key = (model or "", len(vec))
                        counts[key] = counts.get(key, 0) + 1
            if not counts:
                return
            preferred = [k for k in counts if k[0] == self.embedder.model]
            model, dim = max(preferred or list(counts),
                             key=lambda k: counts[k])
            self._rebuild_vec(model, dim)
        except (sqlite3.Error, ValueError):
            self._vec_ready = False

    def _rebuild_vec(self, model: str, dim: int) -> int:
        """Recreate vec0 tables for (model, dim) and index matching rows."""
        if self._vec_mod is None or dim <= 0:
            self._vec_ready = False
            return 0
        with self._lock:
            try:
                for layer in _VEC_LAYERS:
                    self.db.execute(f"DROP TABLE IF EXISTS {layer}_vec")
                    self.db.execute(
                        f"CREATE VIRTUAL TABLE {layer}_vec USING vec0("
                        f"embedding float[{int(dim)}] distance_metric=cosine)")
                total = 0
                for layer in _VEC_LAYERS:
                    for rid, emb, emodel in self.db.execute(
                            _VEC_SELECT[layer]):
                        if (emodel or "") != (model or ""):
                            continue
                        try:
                            vec = json.loads(emb or "[]")
                        except (TypeError, json.JSONDecodeError):
                            continue
                        if not isinstance(vec, list) or len(vec) != dim:
                            continue
                        self.db.execute(
                            f"INSERT INTO {layer}_vec(rowid,embedding)"
                            " VALUES (?,?)",
                            (int(rid),
                             self._vec_mod.serialize_float32(vec)))
                        total += 1
                for key, value in (("vec_model", model or ""),
                                   ("vec_dim", str(int(dim)))):
                    self.db.execute(
                        "INSERT INTO memory_meta(key,value) VALUES (?,?)"
                        " ON CONFLICT(key) DO UPDATE SET"
                        " value=excluded.value", (key, value))
                self.db.commit()
                self._vec_ready = True
                self._vec_dim = int(dim)
                self._vec_model = model or ""
                return total
            except (sqlite3.Error, AttributeError):
                self.db.rollback()
                self._vec_ready = False
                self._vec_dim = 0
                self._vec_model = ""
                return 0

    def _vec_index(self, layer: str, row_id: int, vec, model: str) -> None:
        if isinstance(vec, str):
            try:
                vec = json.loads(vec)
            except (TypeError, json.JSONDecodeError):
                return
        if self._vec_mod is None or not isinstance(vec, list) or not vec:
            return
        dim = len(vec)
        model = model or ""
        with self._lock:
            try:
                if (not self._vec_ready or dim != self._vec_dim
                        or model != self._vec_model):
                    # Model/dimension changed (or first write): rebuild
                    # includes this already-committed row.
                    self._rebuild_vec(model, dim)
                    return
                self.db.execute(
                    f"DELETE FROM {layer}_vec WHERE rowid=?",
                    (int(row_id),))
                self.db.execute(
                    f"INSERT INTO {layer}_vec(rowid,embedding) VALUES (?,?)",
                    (int(row_id),
                     self._vec_mod.serialize_float32(vec)))
                self.db.commit()
            except (sqlite3.Error, AttributeError):
                self.db.rollback()
                self._vec_ready = False

    def _vec_delete(self, layer: str, row_id: int) -> None:
        if self._vec_mod is None or not self._vec_ready:
            return
        with self._lock:
            try:
                self.db.execute(
                    f"DELETE FROM {layer}_vec WHERE rowid=?",
                    (int(row_id),))
                self.db.commit()
            except sqlite3.Error:
                self.db.rollback()
                self._vec_ready = False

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
            self._vec_index("episodic", row_id, vec, model)
            self.working.add(user_text, reply_text)
            return row_id

    def add_semantic(self, text: str, kind: str = "fact",
                     source_id: int | None = None,
                     emotion: float | None = None,
                     salience: float | None = None) -> bool:
        """Insert a fact/preference. True if new or reactivated; exact
        (case-insensitive) active duplicates are ignored, so re-extraction
        is idempotent. A retracted/archived fact that is stated again is
        reactivated; conflicts are handled with supersede_fact()."""
        text = " ".join((text or "").split())
        if not text:
            return False
        emo = emotion_score(text) if emotion is None else _clamp01(emotion)
        sal = (0.4 + 0.6 * emo) if salience is None else _clamp01(salience)
        vec, model = self._vec(text)  # may be a network call: no lock held
        with self._lock:
            folded = text.casefold()
            row = None
            for candidate in self.db.execute(
                    "SELECT id,text,status FROM semantic"):
                if candidate[1].casefold() == folded:
                    row = candidate
                    break
            if row is not None:
                if (row[2] or "active") == "archived":
                    now = time.time()
                    self._write(
                        "UPDATE semantic SET status='active', ts=?,"
                        " embedding=?, embed_model=?, last_access=?,"
                        " access_count=COALESCE(access_count,0)+1"
                        " WHERE id=?",
                        (now, vec, model, now, int(row[0])))
                    self._fts_upsert("semantic", int(row[0]), row[1])
                    self._vec_index("semantic", int(row[0]), vec, model)
                    return True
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
            self._vec_index("semantic", int(cur.lastrowid), vec, model)
            return True

    def supersede_fact(self, old, new=None) -> bool:
        """Mark an active semantic fact superseded by a newer one.

        `old`/`new` may be row ids or exact fact texts. The old row stays
        on disk with status='superseded' and superseded_by set, but is
        excluded from recall and FTS."""
        with self._lock:
            old_id = None
            if isinstance(old, int):
                old_id = old
            elif isinstance(old, str) and old.strip():
                folded = old.strip().casefold()
                for rid, text in self.db.execute(
                        "SELECT id,text FROM semantic"):
                    if text.casefold() == folded:
                        old_id = int(rid)
                        break
            if old_id is None:
                return False
            new_id = None
            if isinstance(new, int):
                new_id = new
            elif isinstance(new, str) and new.strip():
                folded = new.strip().casefold()
                for rid, text in self.db.execute(
                        "SELECT id,text FROM semantic"):
                    if text.casefold() == folded:
                        new_id = int(rid)
                        break
            if new_id == old_id:
                return False
            cur = self._write(
                "UPDATE semantic SET status='superseded', superseded_by=?"
                " WHERE id=? AND (status IS NULL OR status='active')",
                (new_id, old_id))
            if cur.rowcount <= 0:
                return False
            self._fts_delete("semantic", old_id)
            self._vec_delete("semantic", old_id)
            return True

    # -- observations (synthesized user profile) ---------------------
    def add_observation(self, text: str, evidence: int = 1) -> bool:
        text = " ".join((text or "").split())[:400]
        if not text:
            return False
        ev = max(1, min(99, int(evidence or 1)))
        vec, model = self._vec(text)
        with self._lock:
            folded = text.casefold()
            row = None
            for cand in self.db.execute(
                    "SELECT id,text,status FROM observation"):
                if cand[1].casefold() == folded:
                    row = cand
                    break
            if row is not None:
                if (row[2] or "active") != "archived":
                    return False
                self._write(
                    "UPDATE observation SET status='active', ts=?,"
                    " evidence=?, embedding=?, embed_model=? WHERE id=?",
                    (time.time(), ev, vec, model, int(row[0])))
                self._fts_upsert("observation", int(row[0]), row[1])
                self._vec_index("observation", int(row[0]), vec, model)
                return True
            cur = self._write(
                "INSERT INTO observation (ts,text,evidence,embedding,"
                "embed_model,status) VALUES (?,?,?,?,?,'active')",
                (time.time(), text, ev, vec, model))
            rid = int(cur.lastrowid)
            self._fts_upsert("observation", rid, text)
            self._vec_index("observation", rid, vec, model)
            return True

    def replace_observations(self, items) -> int:
        """Replace the active observation set with a synthesized list."""
        cleaned = []
        seen = set()
        for item in (items or []):
            if isinstance(item, dict):
                text = _str(item.get("text"), 400)
                raw_ev = item.get("evidence", 1)
            else:
                text = _str(item, 400)
                raw_ev = 1
            if not text:
                continue
            folded = text.casefold()
            if folded in seen:
                continue
            seen.add(folded)
            try:
                ev = max(1, min(99, int(raw_ev or 1)))
            except (TypeError, ValueError):
                ev = 1
            cleaned.append((text, ev))
        if not cleaned:
            return 0
        embedded = self.embedder.embed_many_with_model(
            [text for text, _ in cleaned])
        with self._lock:
            by_fold = {}
            active_ids = set()
            for rid, text, status in self.db.execute(
                    "SELECT id,text,status FROM observation"):
                by_fold[text.casefold()] = (int(rid), text)
                if (status or "active") == "active":
                    active_ids.add(int(rid))
            keep_ids = set()
            for (text, ev), (vec, model) in zip(cleaned, embedded):
                existing = by_fold.get(text.casefold())
                if existing:
                    rid = existing[0]
                    self._write(
                        "UPDATE observation SET ts=?, evidence=?,"
                        " embedding=?, embed_model=?, status='active'"
                        " WHERE id=?",
                        (time.time(), ev, json.dumps(vec), model, rid))
                else:
                    cur = self._write(
                        "INSERT INTO observation (ts,text,evidence,"
                        " embedding,embed_model,status)"
                        " VALUES (?,?,?,?,?,'active')",
                        (time.time(), text, ev, json.dumps(vec), model))
                    rid = int(cur.lastrowid)
                keep_ids.add(rid)
                self._fts_upsert("observation", rid, text)
                self._vec_index("observation", rid, vec, model)
            for rid in active_ids - keep_ids:
                self._write(
                    "UPDATE observation SET status='superseded'"
                    " WHERE id=?", (rid,))
                self._fts_delete("observation", rid)
                self._vec_delete("observation", rid)
        return len(cleaned)

    def active_observations(self, limit: int = 20) -> list[dict]:
        with self._lock:
            rows = self.db.execute(
                "SELECT text,evidence FROM observation"
                " WHERE status IS NULL OR status='active'"
                " ORDER BY ts DESC LIMIT ?", (int(limit),)).fetchall()
        return [{"text": text, "evidence": ev}
                for text, ev in rows]

    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self.db.execute(
                "SELECT value FROM memory_meta WHERE key=?",
                (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self._write(
            "INSERT INTO memory_meta(key,value) VALUES (?,?)"
            " ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value))

    def facts_fingerprint(self) -> str:
        facts = sorted(self.active_facts(500))
        return hashlib.sha256(
            "\n".join(facts).encode("utf-8")).hexdigest()

    def similar_fact_pairs(self, threshold: float = 0.80,
                           limit: int = 40) -> list[tuple[str, str, float]]:
        """Active semantic facts whose stored embeddings are near
        duplicates: candidates for reflect's merge/supersede decisions.
        Uses the semantic_vec KNN index; empty without sqlite-vec."""
        if self._vec_mod is None or not self._vec_ready:
            return []
        pairs: list[tuple[str, str, float]] = []
        with self._lock:
            try:
                rows = self.db.execute(
                    "SELECT id,text,embedding,embed_model FROM semantic"
                    " WHERE status IS NULL OR status='active'").fetchall()
            except sqlite3.Error:
                return []
            if len(rows) < 2:
                return []
            by_id = {int(r[0]): (r[1] or "") for r in rows}
            seen: set[tuple[int, int]] = set()
            for rid, text, emb, model in rows:
                if (model or "") != self._vec_model:
                    continue  # old embedder: different vector space
                try:
                    vec = json.loads(emb or "[]")
                except (TypeError, json.JSONDecodeError):
                    continue
                if not isinstance(vec, list) or len(vec) != self._vec_dim:
                    continue
                try:
                    k = min(6, len(rows))
                    neighbours = self.db.execute(
                        "SELECT rowid,distance FROM semantic_vec"
                        " WHERE embedding MATCH ? AND k=?"
                        " ORDER BY distance",
                        (self._vec_mod.serialize_float32(vec), k)
                    ).fetchall()
                except (sqlite3.Error, AttributeError):
                    continue
                for nb, dist in neighbours:
                    nb = int(nb)
                    if nb == int(rid) or nb not in by_id:
                        continue
                    sim = 1.0 - float(dist)
                    if sim < threshold:
                        continue
                    key = (min(int(rid), nb), max(int(rid), nb))
                    if key in seen:
                        continue
                    seen.add(key)
                    pairs.append((text, by_id[nb], round(sim, 3)))
        pairs.sort(key=lambda p: p[2], reverse=True)
        return pairs[:limit]

    def _entity_row_locked(self, name: str) -> dict | None:
        """Find an entity by canonical name or any alias (casefolded)."""
        folded = (name or "").strip().casefold()
        if not folded:
            return None
        cols = ("id", "name", "kind", "notes", "ts", "aliases",
                "embedding", "embed_model")
        for row in self.db.execute(
                "SELECT id,name,kind,notes,ts,aliases,embedding,embed_model"
                " FROM entity"):
            data = dict(zip(cols, row))
            names = [data["name"] or ""] + _alias_list(data["aliases"])
            if any(n.casefold() == folded for n in names):
                return data
        return None

    def find_entity(self, name: str) -> dict | None:
        with self._lock:
            return self._entity_row_locked(name)

    def _save_entity(self, row_id: int | None, name: str, kind: str,
                     notes: str, aliases: list[str],
                     vec: list[float], model: str) -> int:
        """Write entity + embedding + FTS in one transaction."""
        alias_json = json.dumps(aliases, ensure_ascii=False)
        alias_text = " ".join(aliases)
        embedding_json = (vec if isinstance(vec, str)
                          else json.dumps(vec))
        with self._lock:
            self.db.commit()  # BEGIN IMMEDIATE needs no open transaction
            try:
                self.db.execute("BEGIN IMMEDIATE")
                if row_id is None:
                    cur = self.db.execute(
                        "INSERT INTO entity (name,kind,notes,ts,aliases,"
                        "embedding,embed_model) VALUES (?,?,?,?,?,?,?)",
                        (name, kind, notes, time.time(), alias_json,
                         embedding_json, model))
                    row_id = int(cur.lastrowid)
                else:
                    self.db.execute(
                        "UPDATE entity SET name=?,kind=?,notes=?,aliases=?,"
                        "embedding=?,embed_model=? WHERE id=?",
                        (name, kind, notes, alias_json, embedding_json,
                         model, row_id))
                if getattr(self, "_fts", False):
                    try:
                        self.db.execute("SAVEPOINT fts_entity")
                        self.db.execute(
                            "DELETE FROM memories_fts"
                            " WHERE layer='entity' AND ref_id=?",
                            (row_id,))
                        self.db.execute(
                            "INSERT INTO memories_fts (layer,ref_id,text)"
                            " VALUES ('entity',?,?)",
                            (row_id,
                             f"{name} {alias_text} {notes}".strip()))
                        self.db.execute("RELEASE fts_entity")
                    except sqlite3.Error:
                        self.db.execute("ROLLBACK TO fts_entity")
                        self.db.execute("RELEASE fts_entity")
                        self._fts = False
                self.db.commit()
            except sqlite3.Error:
                self.db.rollback()
                raise
            return row_id

    def upsert_entity(self, name: str, kind: str = "thing",
                      notes: str = "", aliases=None) -> int:
        """Insert or merge an entity, resolving aliases to one canonical
        row (e.g. 'ルイ' -> 'Louis'). Embeddings stay current."""
        name = (name or "").strip()[:80]
        if not name:
            raise ValueError("entity name is required")
        kind = (kind or "thing").strip()[:40] or "thing"
        notes = (notes or "").strip()[:300]
        incoming = _alias_list(aliases)
        with self._lock:
            existing = self._entity_row_locked(name)
            if existing:
                canonical = existing["name"]
                final_kind = (kind if kind not in ("", "thing")
                              else (existing["kind"] or "thing"))
                final_notes = notes or (existing["notes"] or "")
                extra = list(incoming)
                if name.casefold() != canonical.casefold():
                    extra.append(name)
                merged = _merge_aliases(existing["aliases"], extra,
                                        canonical)
                row_id = int(existing["id"])
            else:
                canonical = name
                final_kind = kind
                final_notes = notes
                merged = _merge_aliases(None, incoming, canonical)
                row_id = None
        embed_text = " ".join(
            [canonical] + merged + ([final_notes] if final_notes else []))
        vec, model = self._vec(embed_text)
        saved_id = self._save_entity(row_id, canonical, final_kind,
                                     final_notes, merged, vec, model)
        self._vec_index("entity", saved_id, vec, model)
        return saved_id

    def _ensure_entity(self, name: str) -> int:
        """Create endpoint only if missing; never erase stored details."""
        existing = self.find_entity(name)
        if existing:
            return int(existing["id"])
        return self.upsert_entity(name)

    def link_entities(self, src: str, dst: str, relation: str) -> bool:
        a = self._ensure_entity(src)
        b = self._ensure_entity(dst)
        with self._lock:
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
                self._vec_delete("procedural", int(old[0]))
            if cur.lastrowid:
                self._fts_upsert("procedural", int(cur.lastrowid),
                                 f"{name} {steps}")
                self._vec_index("procedural", int(cur.lastrowid),
                                vec, model)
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
                self._vec_index("prospective", int(cur.lastrowid),
                                vec, model)
            return True

    # -- recall ------------------------------------------------------
    def recall(self, query: str, top: int = RECALL_TOP,
               now: float | None = None) -> list[dict]:
        with self._lock:
            return self._recall(query, top=top, now=now)

    def _candidates(self) -> dict:
        """Every recallable row keyed by (layer, id)."""
        cand: dict = {}

        def add(layer, row_id, text, ts, salience, embedding,
                embed_model=None):
            cand[(layer, int(row_id))] = {
                "layer": layer, "id": int(row_id), "text": text,
                "ts": ts or 0.0, "salience": salience,
                "embedding": embedding, "embed_model": embed_model or "",
                "passes": {}}

        for row_id, ts, user, reply, sal, emb, emodel in self.db.execute(
                "SELECT id,ts,user_text,reply_text,salience,embedding,"
                " embed_model FROM episodic"
                " WHERE status IS NULL OR status='active'"):
            add("episodic", row_id,
                f"User said: {user} Aiko replied: {reply}",
                ts, sal or 0.3, emb, emodel)
        for row_id, ts, kind, text, sal, emb, emodel in self.db.execute(
                "SELECT id,ts,kind,text,salience,embedding,embed_model"
                " FROM semantic WHERE status IS NULL OR status='active'"):
            add("semantic", row_id, f"{kind}: {text}", ts, sal or 0.4,
                emb, emodel)
        for row_id, ts, name, steps, emb, emodel in self.db.execute(
                "SELECT id,ts,name,steps,embedding,embed_model"
                " FROM procedural"):
            add("procedural", row_id, f"skill {name}: {steps}",
                ts, 0.5, emb, emodel)
        for row_id, ts, text, emb, emodel in self.db.execute(
                "SELECT id,ts,text,embedding,embed_model FROM prospective"
                " WHERE done=0"):
            add("prospective", row_id, f"reminder: {text}", ts, 0.6,
                emb, emodel)
        for row_id, ts, text, ev, emb, emodel in self.db.execute(
                "SELECT id,ts,text,evidence,embedding,embed_model"
                " FROM observation WHERE status IS NULL OR status='active'"):
            add("observation", row_id, f"observation: {text}", ts,
                0.7, emb, emodel)
        for row_id, name, kind, notes, ts, aliases, emb, model in \
                self.db.execute(
                    "SELECT id,name,kind,notes,ts,aliases,embedding,"
                    " embed_model FROM entity"):
            alias_text = " ".join(_alias_list(aliases))
            text = f"{name} ({kind}) {notes}".strip()
            if alias_text:
                text += f" [aliases: {alias_text}]"
            if not emb:
                if self.embedder.model == _HASH_MODEL or not model:
                    emb = json.dumps(hash_embedding(
                        f"{name} {alias_text} {notes}"))
                else:
                    emb = "[]"
            add("entity", row_id, text, ts, 0.4, emb, model)
        return cand

    def _vector_pass(self, cand: dict, query: str) -> None:
        qvec, qmodel = self.embedder.embed_with_model(query)
        qtoks = set(_tokens(query))
        min_rel = 0.05 if qmodel == _HASH_MODEL else REMOTE_MIN_COSINE
        use_vec = (self._vec_mod is not None and self._vec_ready
                   and self._vec_dim == len(qvec)
                   and self._vec_model == qmodel)
        vec_sims: dict[tuple[str, int], float] = {}
        if use_vec:
            k = max(1, len(cand))
            try:
                for layer in _VEC_LAYERS:
                    rows = self.db.execute(
                        f"SELECT rowid,distance FROM {layer}_vec"
                        " WHERE embedding MATCH ? AND k=?"
                        " ORDER BY distance",
                        (self._vec_mod.serialize_float32(qvec),
                         k)).fetchall()
                    for rid, dist in rows:
                        vec_sims[(layer, int(rid))] = 1.0 - float(dist)
            except sqlite3.Error:
                use_vec = False
                vec_sims.clear()
        ranked = []
        for item in cand.values():
            if use_vec and (item["layer"], item["id"]) in vec_sims:
                rel = vec_sims[(item["layer"], item["id"])]
                if rel == 0.0 and qtoks:
                    toks = set(_tokens(item["text"]))
                    rel = len(qtoks & toks) / max(len(qtoks | toks), 1)
            elif use_vec:
                # Row not in the current vec space (old embedder or just
                # written by another model): lexical fallback.
                rel = 0.0
                if qtoks:
                    toks = set(_tokens(item["text"]))
                    rel = len(qtoks & toks) / max(len(qtoks | toks), 1)
            else:
                try:
                    vec = json.loads(item["embedding"] or "[]")
                except json.JSONDecodeError:
                    vec = []
                rel = _cosine(qvec, vec)
                if rel == 0.0 and qtoks:  # changed: lexical fallback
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
        mention an activated entity inherit its activation. Aliases
        (e.g. Japanese names) activate the same entity."""
        names: dict[int, list[str]] = {}
        for row_id, name, aliases in self.db.execute(
                "SELECT id,name,aliases FROM entity"):
            variants = [n.casefold() for n in
                        [name or ""] + _alias_list(aliases) if n]
            if variants:
                names[int(row_id)] = variants
        if not names:
            return
        qlow = (query or "").casefold()
        activation: dict[int, float] = {}
        for row_id, variants in names.items():
            if any(_mentions_name(qlow, folded) for folded in variants):
                activation[row_id] = 1.0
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
        scored = []
        for item in cand.values():
            if item["layer"] == "entity":
                act = activation.get(item["id"], 0.0)
            else:
                text = item["text"].casefold()
                act = max((a for row_id, a in activation.items()
                           if any(_mentions_name(text, folded)
                                  for folded in names.get(row_id, ()))),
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
            hits.append({"layer": item["layer"], "id": item["id"],
                         "text": item["text"], "ts": item["ts"],
                         "score": round(score, 6),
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
        self._touch_hits(hits, now)
        return hits

    def _touch_hits(self, hits: list[dict], now: float) -> None:
        """Record recall access (strengthens retention + spaced repetition)."""
        if not hits:
            return
        day = int(now // 86400)
        with self._lock:
            try:
                changed = False
                for hit in hits:
                    table = hit.get("layer")
                    if table not in ("episodic", "semantic"):
                        continue
                    row_id = hit.get("id")
                    if row_id is None:
                        continue
                    row = self.db.execute(
                        f"SELECT access_count,access_days,last_access_day"
                        f" FROM {table} WHERE id=?", (row_id,)).fetchone()
                    if row is None:
                        continue
                    ac = int(row[0] or 0) + 1
                    days = int(row[1] or 0)
                    if int(row[2] or 0) != day:
                        days += 1
                    self.db.execute(
                        f"UPDATE {table} SET access_count=?, access_days=?,"
                        f" last_access=?, last_access_day=? WHERE id=?",
                        (ac, days, now, day, row_id))
                    changed = True
                if changed:
                    self.db.commit()
            except sqlite3.Error:
                self.db.rollback()

    def due_prospective(self, now: float | None = None,
                        horizon: float = 24 * 3600) -> list[dict]:
        """Open reminders due now or within `horizon` seconds."""
        now = time.time() if now is None else now
        with self._lock:
            rows = self.db.execute(
                "SELECT id,due,text FROM prospective"
                " WHERE done=0 AND due IS NOT NULL AND due<=?"
                " ORDER BY due", (now + horizon,)).fetchall()
        return [{"id": int(r[0]), "due": float(r[1]), "text": r[2],
                 "overdue": float(r[1]) < now} for r in rows]

    def context_for(self, query: str, top: int = RECALL_TOP) -> str:
        # With a reranker, recall a wider pool so the cross-encoder can
        # promote a strong hit that raw RRF left just outside the cut.
        pool = (top + _RERANK_POOL_EXTRA
                if self.reranker is not None else top)
        hits = self.recall(query, top=pool)[:top]
        parts = []
        if hits:
            lines = "\n".join(f"- [{h['layer']}] {h['text']}"
                              for h in hits)
            parts.append("Memories that may be relevant (use naturally, "
                         f"do not recite):\n{lines}")
        reminders = self.due_prospective()
        if reminders:
            lines = []
            for rem in reminders:
                when = time.strftime("%Y-%m-%d %H:%M",
                                     time.localtime(rem["due"]))
                suffix = " (overdue)" if rem["overdue"] else ""
                lines.append(f"- {when}{suffix}: {rem['text']}")
            parts.append("Reminders due now or within 24h (mention naturally "
                         "if relevant):\n" + "\n".join(lines))
        return ("\n\n".join(parts) + "\n") if parts else ""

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
            new_text = _str(item.get("text"), 300)
            if self.add_semantic(new_text, kind=kind,
                                 source_id=source_id,
                                 emotion=item.get("emotion", emo),
                                 salience=item.get("salience", sal)):
                counts["semantic"] += 1
            old_text = _str(item.get("supersedes"), 300)
            if new_text and old_text:
                self.supersede_fact(old_text, new_text)
        for item in _items(data.get("supersedes")):
            old_text = _str(item.get("old"), 300)
            new_text = _str(item.get("new"), 300)
            if old_text and new_text:
                self.supersede_fact(old_text, new_text)
        for item in _items(data.get("entities")):
            name = _str(item.get("name"), 80)
            if name:
                raw_aliases = item.get("aliases")
                aliases = _alias_list(raw_aliases)
                existing = self.find_entity(name)
                self.upsert_entity(
                    name, kind=_str(item.get("kind"), 40) or "thing",
                    notes=_str(item.get("notes"), 300), aliases=aliases)
                counts["entity"] += 0 if existing else 1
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

    # -- lifecycle: forget / repair / maintenance --------------------
    def forget(self, now: float | None = None, dry_run: bool = False,
               threshold: float | None = None) -> dict:
        """Soft-archive forgotten episodic/semantic rows (Ebbinghaus decay).

        Rows newer than the grace period are kept. Protected identity/
        safety facts are never auto-forgotten. Archived rows stay on disk
        with status='archived' and are excluded from recall/FTS."""
        now = time.time() if now is None else now
        thr = (FORGET_CLEANUP_THRESHOLD if threshold is None
               else float(threshold))
        candidates: list[dict] = []
        scanned = 0
        with self._lock:
            queries = (
                ("episodic",
                 "SELECT id,ts,last_access,access_count,access_days,salience,"
                 " user_text,reply_text FROM episodic"
                 " WHERE status IS NULL OR status='active'"),
                ("semantic",
                 "SELECT id,ts,last_access,access_count,access_days,salience,"
                 " text FROM semantic"
                 " WHERE status IS NULL OR status='active'"),
            )
            for layer, sql in queries:
                for row in self.db.execute(sql):
                    row_id, ts, last_access, ac, days, sal = row[:6]
                    text = (f"{row[6]} {row[7]}" if layer == "episodic"
                            else row[6]) or ""
                    scanned += 1
                    created = float(ts or now)
                    if (now - created) / 86400.0 < FORGET_GRACE_PERIOD_DAYS:
                        continue
                    if layer == "semantic" and _PROTECTED_FACT.search(text):
                        continue
                    score = decay_score(ac or 0, last_access, created,
                                        salience=sal or 0.0,
                                        access_days=days or 0, now=now)
                    if score < thr:
                        candidates.append({
                            "layer": layer, "id": int(row_id),
                            "score": round(score, 6),
                            "text": text[:160],
                        })
            if not dry_run and candidates:
                try:
                    for cand in candidates:
                        self.db.execute(
                            f"UPDATE {cand['layer']} SET status='archived'"
                            " WHERE id=?", (cand["id"],))
                    self.db.commit()
                except sqlite3.Error:
                    self.db.rollback()
                    raise
                for cand in candidates:
                    self._fts_delete(cand["layer"], cand["id"])
                    self._vec_delete(cand["layer"], cand["id"])
        return {"archived": 0 if dry_run else len(candidates),
                "kept": scanned - len(candidates),
                "candidates": candidates[:50]}

    def reembed_stale(self) -> int:
        """Re-embed rows written by an older/fallback embedding model."""
        target = self.embedder.model
        if target == _HASH_MODEL:
            return 0
        rows: list[tuple[str, int, str, str | None]] = []
        with self._lock:
            for table, sql in (
                ("episodic",
                 "SELECT id,user_text,reply_text,embed_model FROM episodic"
                 " WHERE status IS NULL OR status='active'"),
                ("semantic",
                 "SELECT id,text,NULL,embed_model FROM semantic"
                 " WHERE status IS NULL OR status='active'"),
                ("procedural",
                 "SELECT id,name,steps,embed_model FROM procedural"),
                ("prospective",
                 "SELECT id,text,NULL,embed_model FROM prospective"
                 " WHERE done=0"),
                ("observation",
                 "SELECT id,text,NULL,embed_model FROM observation"
                 " WHERE status IS NULL OR status='active'"),
            ):
                for row_id, a, b, model in self.db.execute(sql):
                    if model != target or not a:
                        text = f"{a or ''} {b or ''}".strip()
                        rows.append((table, int(row_id), text, model))
            for row_id, name, notes, aliases, model in self.db.execute(
                    "SELECT id,name,notes,aliases,embed_model FROM entity"):
                alias_text = " ".join(_alias_list(aliases))
                if model != target:
                    text = f"{name} {alias_text} {notes}".strip()
                    rows.append(("entity", int(row_id), text, model))
        if not rows:
            return 0
        embedded = self.embedder.embed_many_with_model(
            [text for _, _, text, _ in rows])
        updated = 0
        new_model = None
        new_dim = 0
        with self._lock:
            try:
                for (table, row_id, _text, _old), (vec, model) in zip(
                        rows, embedded):
                    if model == _HASH_MODEL:
                        continue  # server unreachable; try next maintenance
                    self.db.execute(
                        f"UPDATE {table} SET embedding=?, embed_model=?"
                        " WHERE id=?", (json.dumps(vec), model, row_id))
                    updated += 1
                    new_model = new_model or model
                    new_dim = new_dim or len(vec)
                if updated:
                    self.db.commit()
            except sqlite3.Error:
                self.db.rollback()
                raise
        if updated and new_model:
            self._rebuild_vec(new_model, new_dim)
        return updated

    def maintenance(self, now: float | None = None) -> dict:
        """Small single-user maintenance pass (safe to run periodically)."""
        consolidated = self.consolidate()
        reembedded = self.reembed_stale()
        forgot = self.forget(now=now)
        return {"consolidated": consolidated, "reembedded": reembedded,
                "archived": forgot.get("archived", 0)}

    def active_facts(self, limit: int = 40) -> list[str]:  # noqa: D401
        with self._lock:
            return [r[0] for r in self.db.execute(
                "SELECT text FROM semantic"
                " WHERE status IS NULL OR status='active'"
                " ORDER BY ts DESC LIMIT ?", (int(limit),))]

    def known_entities(self, limit: int = 60) -> list[dict]:
        with self._lock:
            rows = self.db.execute(
                "SELECT name,kind,aliases FROM entity"
                " ORDER BY ts DESC LIMIT ?", (int(limit),)).fetchall()
        return [{"name": name, "kind": kind,
                 "aliases": _alias_list(aliases)}
                for name, kind, aliases in rows]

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
{"semantic":[{"kind":"fact"|"preference","text":"...",
              "supersedes":"optional exact old fact text"}],
 "entities":[{"name":"...","kind":"person|cat|place|thing",
              "notes":"...","aliases":["nickname or translation"]}],
 "links":[{"src":"...","dst":"...","relation":"..."}],
 "procedural":[{"name":"...","steps":"..."}],
 "prospective":[{"text":"...","due":"YYYY-MM-DD or null"}],
 "emotion":0.0,"salience":0.0}
Rules: only what the USER stated or clearly implied about themselves,
their preferences, people/things in their life, how-to knowledge they
taught, or future reminders/intents. Facts and preferences go in
semantic as short standalone statements (e.g. "User likes jasmine
tea"); do not split one entity's description into many duplicate facts.
If the user corrects or contradicts an existing fact, output only the
new fact and put that existing fact's EXACT text in "supersedes".
Entities are people/pets/places/things that matter, with concise notes;
reuse an existing entity name if it is the same person/pet/place/thing,
and put other names (Japanese name, nickname, spelling) in "aliases".
links connect related entities. procedural is ONLY reusable how-to
skills the user taught (e.g. "make tea") with steps as one string;
never put one-off events or appointments there - those are prospective.
Today's date is given in the user message: convert relative dates
(e.g. "next Monday") to YYYY-MM-DD in due. Do not extract the
assistant's claims, small talk, questions, or anything uncertain.
Empty lists when nothing qualifies. emotion/salience are 0..1 for the
turn (0 is fine)."""


_OBSERVE_PROMPT = """You maintain a concise long-term profile of ONE user for a local voice companion.
You receive that user's current facts and existing observations.
Return ONLY a JSON object, no prose:
{"observations":[{"text":"short standalone observation","evidence":2}]}
Rules: synthesize only from the facts given; never invent. Merge related
facts into a few stable observations (preferences, people/pets, routines,
ongoing plans, important context) - at most 8 total. Each observation is
one short sentence about the user, e.g. "User likes jasmine tea and owns
a black cat named Louis." evidence is the number of facts supporting it
(integer >= 1). Keep existing observations that remain supported; omit
contradicted or obsolete ones. If no facts exist, return empty list."""


_REFLECT_PROMPT = """You maintain ONE user's long-term memory facts for a local voice companion.
You are given pairs of semantically similar facts (possible duplicates or
contradictions) and the full list of active facts.
Return ONLY a JSON object, no prose:
{"actions":[
 {"op":"supersede","old":"exact obsolete fact text","new":"exact current fact text"},
 {"op":"merge","olds":["exact fact text","exact fact text"],"new":"one merged fact"}]}
Rules: "supersede" when one fact contradicts or outdates another (old =
the obsolete side, new = the current side). "merge" when two facts overlap
or duplicate each other and become one clearer statement. Use EXACT texts
from the lists, never invented ones. Only include high-confidence
actions; when unsure, omit. If there is nothing to fix, return
{"actions":[]}."""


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
        lines = [f"Today is {today}."]
        try:
            facts = self.store.active_facts()
        except Exception:  # noqa: BLE001 - context is best-effort
            facts = []
        if facts:
            lines.append(
                "Existing facts (if this turn corrects one, put its exact "
                "text in that semantic item's \"supersedes\"):")
            lines.extend(f"- {fact[:240]}" for fact in facts)
        try:
            known = self.store.known_entities()
        except Exception:  # noqa: BLE001
            known = []
        if known:
            lines.append(
                "Known entities (reuse the exact name for the same entity; "
                "add alternate names/translations as aliases):")
            for entity in known:
                alias_part = ""
                if entity.get("aliases"):
                    alias_part = (f" (aliases: "
                                  f"{', '.join(entity['aliases'])})")
                lines.append(
                    f"- {entity['name']} [{entity.get('kind') or 'thing'}]"
                    f"{alias_part}")
        lines.extend([f"User: {user_text}", f"Assistant: {reply_text}"])
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": _EXTRACT_PROMPT},
                {"role": "user", "content": "\n".join(lines)},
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

    def synthesize_observations(self, max_observations: int = 8) -> int:
        """Background profile synthesis (Hindsight-style observations)
        from active semantic facts using the same local model."""
        try:
            facts = self.store.active_facts(200)
        except Exception:  # noqa: BLE001 - best effort
            return 0
        if not facts:
            return 0
        fingerprint = self.store.facts_fingerprint()
        if self.store.get_meta("obs_facts_hash") == fingerprint:
            return 0
        existing = self.store.active_observations(20)
        lines = ["Known facts (newest first):"]
        lines.extend(f"- {fact[:240]}" for fact in facts)
        if existing:
            lines.append("Existing observations:")
            lines.extend(f"- {item['text']}" for item in existing)
        lines.append(f"Return at most {int(max_observations)} observations.")
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": _OBSERVE_PROMPT},
                {"role": "user", "content": "\n".join(lines)},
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
        raw = data.get("observations")
        if not isinstance(raw, list):
            raise ValueError("observer returned no observations list")
        items = []
        for item in raw[:int(max_observations)]:
            if isinstance(item, dict) and _str(item.get("text"), 400):
                items.append(item)
            elif isinstance(item, str) and item.strip():
                items.append({"text": item.strip(), "evidence": 1})
        count = self.store.replace_observations(items)
        if count:
            self.store.set_meta("obs_facts_hash", fingerprint)
        self.log(f"memory observe: {count} observations")
        return count

    def reflect(self, pairs=None, threshold: float = 0.80,
                limit: int = 40) -> dict:
        """Background fact hygiene with the same local model: merge
        duplicate facts and supersede contradictions found among
        semantically similar fact pairs. Reversible (superseded rows
        stay on disk) and best-effort; never raises."""
        try:
            if pairs is None:
                pairs = self.store.similar_fact_pairs(
                    threshold=threshold, limit=limit)
            facts = self.store.active_facts(300)
            if not pairs:
                return {"pairs": 0, "supersede": 0, "merge": 0}
            lines = ["Similar fact pairs (possible duplicates or "
                     "contradictions):"]
            for old, new, sim in pairs[:limit]:
                lines.append(f"- {old[:160]!r} <-> {new[:160]!r}"
                             f" (similarity {sim:.2f})")
            lines.append("All active facts:")
            lines.extend(f"- {fact[:240]}" for fact in facts)
            payload = {
                "model": self.model,
                "temperature": 0,
                "max_tokens": self.max_tokens,
                "messages": [
                    {"role": "system", "content": _REFLECT_PROMPT},
                    {"role": "user", "content": "\n".join(lines)},
                ],
            }
            if self.disable_thinking:
                payload["chat_template_kwargs"] = {
                    "enable_thinking": False}
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            resp = self.transport(self.endpoint, payload, headers,
                                  self.timeout)
            content = resp["choices"][0]["message"]["content"]
            data = parse_extraction(content)
            applied = {"supersede": 0, "merge": 0}
            for action in _items(data.get("actions")):
                op = action.get("op")
                if op == "supersede":
                    old = _str(action.get("old"), 300)
                    new = _str(action.get("new"), 300)
                    if old and new and self.store.supersede_fact(old, new):
                        applied["supersede"] += 1
                elif op == "merge":
                    olds = [_str(o, 300) for o in action.get("olds")
                            if isinstance(o, str)][:5]
                    new = _str(action.get("new"), 300)
                    if new and len(olds) >= 2:
                        self.store.add_semantic(new)
                        merged = [self.store.supersede_fact(o, new)
                                  for o in olds]
                        if any(merged):
                            applied["merge"] += 1
            if any(applied.values()):
                # Facts changed: force the observation profile refresh.
                self.store.set_meta("obs_facts_hash", "")
            self.log(f"memory reflect: pairs={len(pairs)} {applied}")
            return {"pairs": len(pairs), **applied}
        except Exception as exc:  # noqa: BLE001 - hygiene is best-effort
            self.log(f"memory reflect failed: {exc}")
            return {"pairs": 0, "supersede": 0, "merge": 0}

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


if __name__ == "__main__":  # consolidation / forgetting / maintenance CLI
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=None)
    parser.add_argument("--consolidate", action="store_true")
    parser.add_argument("--forget", action="store_true",
                        help="soft-archive decayed memories past grace")
    parser.add_argument("--dry-run", action="store_true",
                        help="show forget candidates without archiving")
    parser.add_argument("--reembed", action="store_true",
                        help="re-embed rows from an older embedding model")
    parser.add_argument("--maintenance", action="store_true",
                        help="consolidate + reembed + forget")
    args = parser.parse_args()
    store = MemoryStore(default_db_path(args.db))
    if args.consolidate:
        print(f"consolidated: {store.consolidate()} new semantic memories")
    if args.reembed:
        print(f"reembedded: {store.reembed_stale()} rows")
    if args.forget:
        result = store.forget(dry_run=args.dry_run)
        verb = "would archive" if args.dry_run else "archived"
        print(f"{verb}: {len(result['candidates']) if args.dry_run else result['archived']} "
              f"kept: {result['kept']}")
        if args.dry_run:
            for cand in result["candidates"]:
                print(f"  [{cand['layer']}] {cand['score']:.4f} "
                      f"{cand['text']}")
    if args.maintenance:
        print(store.maintenance())
