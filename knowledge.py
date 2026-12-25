#!/usr/bin/env python3
"""Local knowledge base for the omni relay (Obsidian/Markdown archive).

The Markdown notes (an Obsidian vault works as-is) are the archive / source
of truth; the index lives in SQLite (`knowledge.db`) using the same stack
as memory.py:

- embeddings from embeddings.py (local Voyage 4 Nano server via EMBED_URL,
  with a stdlib hashing fallback when the server is unavailable),
- FTS5/BM25 keyword index (stdlib sqlite3),
- sqlite-vec cosine KNN when the `sqlite-vec` extension is installed
  (falls back to an in-memory cosine scan).

Point KNOWLEDGE_DIR at a folder of Markdown notes and the relay pulls the
most relevant sections into Aiko's prompt. Nothing leaves the machine.

- Recursively reads .md/.markdown/.txt files; ignores hidden folders
  (`.obsidian`, `.git`, ...), attachments, and non-text files.
- Understands YAML frontmatter (`title`, `tags`, `aliases`), Obsidian
  `[[wikilinks]]`/embeds, headings, code fences, and tables well enough to
  search the prose.
- Splits notes into heading-scoped chunks and reloads automatically when
  files change; unchanged notes are not re-embedded on restart.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import threading
import time
from pathlib import Path

from embeddings import (HASH_MODEL, REMOTE_MIN_COSINE, Embedder,
                        cosine as _cosine, hash_embedding)

_EXTENSIONS = {".md", ".markdown", ".txt", ".mdx"}
_SKIP_DIRS = {"node_modules", "attachments", "assets", "templates"}
_TOKEN = re.compile(r"[a-z0-9]+|[\u3040-\u30ff\u4e00-\u9fff]")
_FTS_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_STOPWORDS = frozenset(
    "a an and are as at be by do does for from how i in is it me my "
    "of on or that the this there to was what when where which who why "
    "with you your".split())
_MAX_CHUNK = 900
_OVERLAP = 120
_REFRESH_SECONDS = 2.0
_MIN_SCORE = 0.12

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS docs (
    source TEXT PRIMARY KEY, mtime_ns INTEGER, size INTEGER);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT, title TEXT, heading TEXT, text TEXT,
    searchable TEXT, title_lower TEXT, toks TEXT,
    embedding TEXT, embed_model TEXT);
CREATE INDEX IF NOT EXISTS chunks_source ON chunks(source);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED, source UNINDEXED, title, heading, text);
"""


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall((text or "").lower())


def _load_sqlite_vec(db: sqlite3.Connection):
    """Load the sqlite-vec extension; return its module or None."""
    try:
        import sqlite_vec
    except Exception:  # noqa: BLE001 - optional extension
        return None
    try:
        db.enable_load_extension(True)
        sqlite_vec.load(db)
        return sqlite_vec
    except Exception:  # noqa: BLE001 - fall back to Python cosine
        return None
    finally:
        try:
            db.enable_load_extension(False)
        except Exception:  # noqa: BLE001
            pass


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    """Read a small YAML-ish frontmatter block; return (meta, body)."""
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    end = None
    for i in range(1, min(len(lines), 80)):
        if lines[i].strip() == "---":
            end = i
            break
    if end is None:
        return {}, text
    meta: dict = {}
    for line in lines[1:end]:
        key, sep, raw = line.partition(":")
        if not sep:
            continue
        key = key.strip().lower()
        value = raw.strip().strip('"').strip("'")
        if not value:
            continue
        if key in ("tags", "aliases"):
            value = value.strip("[]")
            items = [v.strip().strip('"').strip("'")
                     for v in value.split(",") if v.strip()]
            meta[key] = items
        elif key == "title":
            meta[key] = value
    return meta, "\n".join(lines[end + 1:])


def _clean_inline(text: str) -> str:
    """Flatten one line of Markdown to readable text."""
    # Obsidian embeds/links: keep label (or target), drop images.
    text = re.sub(r"!\[\[[^\]]*\]\]", " ", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("`", "")
    text = re.sub(r"(\*\*|__|\*|_|~~)", "", text)
    return " ".join(text.split()).strip()


def _clean_body(body: str) -> str:
    """Strip code-fence markers and images, keep the prose."""
    body = re.sub(r"```[^\n]*\n(.*?)```", r"\1", body, flags=re.S)
    lines = []
    for line in body.splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            # Markdown table separator rows are noise.
            if re.fullmatch(r"\|[\s:|-]+\|", s):
                continue
            s = " ".join(cell.strip() for cell in s.strip("|").split("|"))
        s = re.sub(r"^>\s?", "", s)
        s = re.sub(r"^(?:[-*+]|\d+\.)\s+", "", s)
        lines.append(s)
    return "\n".join(lines)


def _split_sections(body: str, fallback_heading: str) -> list[tuple[str, str]]:
    """Split a note into (heading_path, raw_text) sections."""
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush() -> None:
        text = "\n".join(buf).strip()
        if text:
            heading = " > ".join(t for _, t in stack) or fallback_heading
            sections.append((heading, text))
        buf.clear()

    for line in body.splitlines():
        m = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if m:
            flush()
            level = len(m.group(1))
            title = _clean_inline(m.group(2))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            buf.append(title)
        else:
            buf.append(line)
    flush()
    return sections


def _chunk(text: str, limit: int = _MAX_CHUNK,
           overlap: int = _OVERLAP) -> list[str]:
    text = " ".join(_clean_inline(line) for line in text.splitlines())
    text = " ".join(text.split())
    if not text:
        return []
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + limit)
        if end < len(text):
            cut = max(
                text.rfind(". ", start, end),
                text.rfind("! ", start, end),
                text.rfind("? ", start, end),
                text.rfind("。", start, end),
                text.rfind("！", start, end),
                text.rfind("？", start, end),
            )
            if cut > start + limit // 2:
                end = cut + 1
            else:
                space = text.rfind(" ", start, end)
                if space > start + limit // 2:
                    end = space
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


class KnowledgeBase:
    """Obsidian/Markdown knowledge archive indexed in SQLite (like memory)."""

    def __init__(self, root: str | Path, db_path: str | Path | None = None,
                 embedder: Embedder | None = None, reranker=None) -> None:
        self.root = Path(root).expanduser()
        self.embedder = embedder or Embedder()
        # Optional cross-encoder hook, same shape as memory's:
        # reranker(query, hits) -> hits (dicts with a "text" field).
        self.reranker = reranker
        self.db_path = str(db_path) if db_path else ":memory:"
        self.db = sqlite3.connect(self.db_path, check_same_thread=False)
        if self.db_path != ":memory:":
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(_SCHEMA)
        self._lock = threading.RLock()
        self._last_check = 0.0
        self._vec_mod = _load_sqlite_vec(self.db)
        self._vec_ready = False
        self._vec_dim = 0
        self._model: str | None = self._meta("embed_model")
        self._chunks: dict[int, dict] = {}
        self._load_chunks()
        self._restore_vec_table()
        self.refresh(force=True)

    # -- sqlite helpers ----------------------------------------------
    def _meta(self, key: str) -> str | None:
        row = self.db.execute(
            "SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def _set_meta(self, key: str, value: str) -> None:
        self.db.execute(
            "INSERT INTO meta(key,value) VALUES (?,?)"
            " ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value))

    def _stored_docs(self) -> dict[str, tuple[int, int]]:
        return {src: (mtime, size) for src, mtime, size in self.db.execute(
            "SELECT source, mtime_ns, size FROM docs")}

    def _load_chunks(self) -> None:
        self._chunks = {}
        for row in self.db.execute(
                "SELECT id,source,title,heading,text,searchable,title_lower,"
                "toks,embedding,embed_model FROM chunks"):
            (cid, source, title, heading, text, searchable, title_lower,
             toks_json, emb, model) = row
            try:
                toks = set(json.loads(toks_json or "[]"))
            except (TypeError, json.JSONDecodeError):
                toks = set()
            try:
                vec = json.loads(emb or "[]")
            except (TypeError, json.JSONDecodeError):
                vec = []
            self._chunks[int(cid)] = {
                "id": int(cid), "source": source, "title": title,
                "heading": heading, "text": text,
                "searchable": searchable,
                "lower": (searchable or "").lower(),
                "title_lower": title_lower or "",
                "toks": toks, "vec": vec,
                "embed_model": model,
            }

    def _restore_vec_table(self) -> None:
        """Recreate the sqlite-vec table when opening a persistent index."""
        if self._vec_mod is None or not self._chunks:
            self._vec_ready = False
            return
        dim = len(next(iter(self._chunks.values()))["vec"])
        if dim <= 0:
            self._vec_ready = False
            return
        try:
            self._ensure_vec_table(dim)
            count = self.db.execute(
                "SELECT count(*) FROM chunk_vec").fetchone()[0]
            if count != len(self._chunks):
                self.db.execute("DELETE FROM chunk_vec")
                self.db.executemany(
                    "INSERT INTO chunk_vec(rowid,embedding) VALUES (?,?)",
                    [(cid, self._vec_mod.serialize_float32(ch["vec"]))
                     for cid, ch in self._chunks.items()
                     if len(ch["vec"]) == dim])
                self.db.commit()
        except sqlite3.Error:
            self._vec_ready = False

    def _ensure_vec_table(self, dim: int) -> None:
        if self._vec_mod is None or dim <= 0:
            self._vec_ready = False
            return
        stored = self._meta("vec_dim")
        if stored != str(dim):
            self.db.execute("DROP TABLE IF EXISTS chunk_vec")
            self.db.execute(
                f"CREATE VIRTUAL TABLE chunk_vec USING vec0("
                f"embedding float[{int(dim)}] distance_metric=cosine)")
            self._set_meta("vec_dim", str(dim))
        else:
            try:
                self.db.execute("SELECT count(*) FROM chunk_vec").fetchone()
            except sqlite3.Error:
                self.db.execute("DROP TABLE IF EXISTS chunk_vec")
                self.db.execute(
                    f"CREATE VIRTUAL TABLE chunk_vec USING vec0("
                    f"embedding float[{int(dim)}] distance_metric=cosine)")
        self._vec_dim = dim
        self._vec_ready = True

    # -- indexing ----------------------------------------------------
    def _snapshot(self) -> dict[str, tuple[int, int]]:
        snap: dict[str, tuple[int, int]] = {}
        if not self.root.is_dir():
            return snap
        for path in sorted(self.root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in _EXTENSIONS:
                continue
            rel = path.relative_to(self.root)
            if any(part.startswith(".") or part in _SKIP_DIRS
                   for part in rel.parts):
                continue
            try:
                st = path.stat()
            except OSError:
                continue
            snap[str(rel)] = (st.st_mtime_ns, st.st_size)
        return snap

    def _parse_doc(self, rel: str, raw: str) -> list[dict]:
        meta, body = _parse_frontmatter(raw)
        path_title = Path(rel).stem.replace("_", " ").replace("-", " ").strip()
        title = meta.get("title") or path_title
        tags = " ".join(meta.get("tags") or [])
        body = _clean_body(body)
        out: list[dict] = []
        for heading, section_text in _split_sections(body, title):
            for piece in _chunk(section_text):
                if len(piece) < 2:
                    continue
                searchable = f"{title} {heading} {tags} {piece}"
                lower = searchable.lower()
                out.append({
                    "source": rel,
                    "title": title,
                    "heading": heading,
                    "text": piece,
                    "searchable": searchable,
                    "lower": lower,
                    "title_lower": f"{title} {heading} {tags}".lower(),
                    "toks": set(_tokens(lower)),
                })
        return out

    def _embed_pieces(self, pieces: list[dict]) -> list[tuple[list[float], str]]:
        if not pieces:
            return []
        pairs = self.embedder.embed_many_with_model(
            [p["searchable"] for p in pieces])
        models = {m for _, m in pairs}
        if len(models) > 1 or any(
                not vec or len(vec) != len(pairs[0][0]) for vec, _ in pairs):
            # Backend flipped mid-batch: keep the whole index in one space.
            return [(hash_embedding(p["searchable"]), HASH_MODEL)
                    for p in pieces]
        return pairs

    def _delete_source(self, rel: str) -> None:
        ids = [cid for cid, ch in self._chunks.items()
               if ch["source"] == rel]
        if not ids:
            return
        self.db.executemany(
            "DELETE FROM chunks_fts WHERE chunk_id=?", [(i,) for i in ids])
        self.db.executemany(
            "DELETE FROM chunks WHERE id=?", [(i,) for i in ids])
        if self._vec_ready:
            try:
                self.db.executemany(
                    "DELETE FROM chunk_vec WHERE rowid=?", [(i,) for i in ids])
            except sqlite3.Error:
                self._vec_ready = False
        for i in ids:
            self._chunks.pop(i, None)

    def _insert_pieces(self, pieces: list[dict],
                       pairs: list[tuple[list[float], str]]) -> None:
        if not pieces:
            return
        model = pairs[0][1]
        dim = len(pairs[0][0])
        if self._model is None or model != self._model or not self._chunks:
            if self._model is None or model != self._model:
                self._model = model
                self._set_meta("embed_model", model)
                self._set_meta("embed_dim", str(dim))
                if model == HASH_MODEL:
                    # Drop stale vectors when switching spaces.
                    self._vec_ready = False
                    try:
                        self.db.execute("DROP TABLE IF EXISTS chunk_vec")
                        self._set_meta("vec_dim", "")
                    except sqlite3.Error:
                        pass
        if self._vec_mod is not None and (not self._vec_ready
                                          or self._vec_dim != dim):
            try:
                if self._vec_ready and self._vec_dim != dim:
                    self.db.execute("DELETE FROM chunk_vec")
                self._ensure_vec_table(dim)
            except sqlite3.Error:
                self._vec_ready = False
        for piece, (vec, _) in zip(pieces, pairs):
            cur = self.db.execute(
                "INSERT INTO chunks (source,title,heading,text,searchable,"
                "title_lower,toks,embedding,embed_model)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (piece["source"], piece["title"], piece["heading"],
                 piece["text"], piece["searchable"], piece["title_lower"],
                 json.dumps(sorted(piece["toks"])), json.dumps(vec), model))
            cid = int(cur.lastrowid)
            self.db.execute(
                "INSERT INTO chunks_fts (chunk_id,source,title,heading,text)"
                " VALUES (?,?,?,?,?)",
                (cid, piece["source"], piece["title"], piece["heading"],
                 piece["text"]))
            if self._vec_ready:
                try:
                    self.db.execute(
                        "INSERT INTO chunk_vec(rowid,embedding) VALUES (?,?)",
                        (cid, self._vec_mod.serialize_float32(vec)))
                except (sqlite3.Error, AttributeError):
                    self._vec_ready = False
            self._chunks[cid] = {
                "id": cid, **piece, "vec": vec, "embed_model": model,
            }

    def _full_reindex(self, snap: dict[str, tuple[int, int]]) -> None:
        self.db.execute("DELETE FROM chunks")
        self.db.execute("DELETE FROM chunks_fts")
        self.db.execute("DELETE FROM docs")
        self._chunks = {}
        self._vec_ready = False
        if self._vec_mod is not None:
            try:
                self.db.execute("DROP TABLE IF EXISTS chunk_vec")
                self._set_meta("vec_dim", "")
            except sqlite3.Error:
                pass
        all_pieces: list[dict] = []
        for rel in snap:
            try:
                raw = (self.root / rel).read_text(
                    encoding="utf-8", errors="replace")
            except OSError:
                continue
            all_pieces.extend(self._parse_doc(rel, raw))
        pairs = self._embed_pieces(all_pieces)
        if pairs:
            self._model = pairs[0][1]
            self._set_meta("embed_model", self._model)
            self._set_meta("embed_dim", str(len(pairs[0][0])))
            if self._vec_mod is not None:
                try:
                    self._ensure_vec_table(len(pairs[0][0]))
                except sqlite3.Error:
                    self._vec_ready = False
        for rel, (mtime, size) in snap.items():
            self.db.execute(
                "INSERT OR REPLACE INTO docs(source,mtime_ns,size)"
                " VALUES (?,?,?)", (rel, mtime, size))
        self._insert_pieces(all_pieces, pairs)
        self.db.commit()

    def refresh(self, force: bool = False) -> bool:
        """Rescan the folder if it changed; returns True when reloaded."""
        with self._lock:
            now = time.monotonic()
            if not force and now - self._last_check < _REFRESH_SECONDS:
                return False
            self._last_check = now
            snap = self._snapshot()
            stored = self._stored_docs()
            if snap == stored and not (
                    force and snap and self._model is None):
                return False
            removed = sorted(set(stored) - set(snap))
            changed = [rel for rel in snap if snap[rel] != stored.get(rel)]
            if not removed and not changed:
                return False
            try:
                for rel in removed:
                    self._delete_source(rel)
                    self.db.execute("DELETE FROM docs WHERE source=?", (rel,))
                if changed:
                    pieces: list[dict] = []
                    readable = []
                    for rel in changed:
                        try:
                            raw = (self.root / rel).read_text(
                                encoding="utf-8", errors="replace")
                        except OSError:
                            continue
                        readable.append(rel)
                        pieces.extend(self._parse_doc(rel, raw))
                    pairs = self._embed_pieces(pieces)
                    if pairs:
                        model = pairs[0][1]
                        if (self._model is not None and model != self._model
                                and self._chunks):
                            # Embedding backend changed: rebuild everything so
                            # vectors share one space.
                            self._full_reindex(snap)
                            return True
                        if self._model is None:
                            self._model = model
                            self._set_meta("embed_model", model)
                            self._set_meta("embed_dim",
                                           str(len(pairs[0][0])))
                    for rel in readable:
                        self._delete_source(rel)
                        mtime, size = snap[rel]
                        self.db.execute(
                            "INSERT OR REPLACE INTO docs"
                            "(source,mtime_ns,size) VALUES (?,?,?)",
                            (rel, mtime, size))
                    self._insert_pieces(pieces, pairs)
                self.db.commit()
            except sqlite3.Error:
                self.db.rollback()
                self._load_chunks()
                raise
            return True

    @property
    def chunk_count(self) -> int:
        self.refresh()
        return len(self._chunks)

    @property
    def embed_model(self) -> str | None:
        return self._model

    # -- retrieval ---------------------------------------------------
    def search(self, query: str, top: int = 3) -> list[dict]:
        self.refresh()
        text = re.sub(r"^\[[a-z]{2}\]\s*", "", (query or "").strip())
        text = " ".join(text.split())
        if not text or not self._chunks:
            return []
        qvec, qmodel = self.embedder.embed_with_model(text)
        with self._lock:
            if self._model is not None and qmodel != self._model:
                # Server came up / went down since indexing: re-embed once.
                self._full_reindex(self._snapshot())
                if not self._chunks:
                    return []
                qvec, qmodel = self.embedder.embed_with_model(text)
            qlow = text.lower()
            qtoks = set(_tokens(qlow)) - _STOPWORDS
            if not qtoks:
                qtoks = set(_tokens(qlow))

            cos_by_id: dict[int, float] = {}
            if (self._vec_ready and self._vec_mod is not None
                    and self._vec_dim == len(qvec)):
                try:
                    k = min(len(self._chunks), max(64, top * 16))
                    rows = self.db.execute(
                        "SELECT rowid,distance FROM chunk_vec"
                        " WHERE embedding MATCH ? AND k=? ORDER BY distance",
                        (self._vec_mod.serialize_float32(qvec), k)).fetchall()
                    # cosine distance = 1 - cosine similarity
                    cos_by_id = {int(rid): 1.0 - float(dist)
                                 for rid, dist in rows}
                except (sqlite3.Error, AttributeError):
                    cos_by_id = {}
            else:
                for cid, ch in self._chunks.items():
                    vec = ch.get("vec") or []
                    cos_by_id[cid] = (_cosine(qvec, vec)
                                      if len(vec) == len(qvec) else 0.0)

            fts_rank: dict[int, int] = {}
            ftoks = [t for t in dict.fromkeys(_FTS_TOKEN.findall(qlow))
                     if t not in _STOPWORDS]
            if ftoks:
                match = " OR ".join(f'"{t}"' for t in ftoks)
                try:
                    rows = self.db.execute(
                        "SELECT chunk_id FROM chunks_fts"
                        " WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts)"
                        " LIMIT 50", (match,)).fetchall()
                    fts_rank = {int(cid): rank
                                for rank, (cid,) in enumerate(rows)}
                except sqlite3.Error:
                    fts_rank = {}

            scored: list[tuple[float, dict]] = []
            for cid, ch in self._chunks.items():
                cos = cos_by_id.get(cid, 0.0)
                common = qtoks & ch["toks"]
                overlap = len(common) / max(len(qtoks), 1)
                phrase = 1.0 if (
                    len(qlow) >= 2 and qlow in ch["lower"]) else 0.0
                title_hit = 0.25 if any(
                    tok in ch["title_lower"] for tok in common) else 0.0
                fts_bonus = (0.15 / (1 + fts_rank[cid])
                             if cid in fts_rank else 0.0)
                if (qmodel != HASH_MODEL and cos < REMOTE_MIN_COSINE
                        and not (overlap > 0 or phrase or title_hit)):
                    continue
                score = (0.55 * max(cos, 0.0) + 0.30 * overlap
                         + 0.35 * phrase + title_hit + fts_bonus)
                if score >= _MIN_SCORE:
                    scored.append((score, ch))
            scored.sort(key=lambda p: p[0], reverse=True)
            pool = top + 5 if self.reranker is not None else top
            hits: list[dict] = []
            per_source: dict[str, int] = {}
            for score, ch in scored:
                if per_source.get(ch["source"], 0) >= 2:
                    continue
                per_source[ch["source"]] = (
                    per_source.get(ch["source"], 0) + 1)
                hits.append({
                    "source": ch["source"],
                    "title": ch["title"],
                    "heading": ch["heading"],
                    "text": ch["text"],
                    "score": round(score, 4),
                })
                if len(hits) >= pool:
                    break
            if self.reranker is not None and len(hits) > top:
                try:  # a reranker failure keeps the fused order
                    reranked = self.reranker(
                        text, [{**h} for h in hits])
                    hits = reranked[:top] if (
                        isinstance(reranked, list) and reranked
                    ) else hits[:top]
                except Exception:  # noqa: BLE001
                    hits = hits[:top]
            return hits[:top]

    def results_text(self, query: str, top: int = 3) -> str:
        hits = self.search(query, top=top)
        if not hits:
            return "no matching entries in the knowledge base"
        return "\n\n".join(
            f"[{h['source']} > {h['heading']}] {h['text']}" for h in hits)

    def context_for(self, query: str, top: int = 3,
                    max_chars: int = 2200) -> str:
        """Prompt block with the top excerpts, or '' when nothing matches."""
        hits = self.search(query, top=top)
        if not hits:
            return ""
        blocks: list[str] = []
        used = 0
        for h in hits:
            label = h["source"]
            if h["heading"] and h["heading"] != h["title"]:
                label += f" > {h['heading']}"
            entry = f"[{label}]\n{h['text']}"
            room = max_chars - used
            if len(entry) > room:
                if room < 160:
                    break
                entry = entry[:room]
            blocks.append(entry)
            used += len(entry) + 2
        if not blocks:
            return ""
        return (
            "Knowledge base excerpts that may be relevant (use them when "
            "they answer the question; if they do not cover it, say you "
            "don't know instead of guessing):\n"
            + "\n\n".join(blocks) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--dir", default=str(Path(__file__).resolve().parent
                                              / "knowledge"))
    parser.add_argument("--db", default=str(Path(__file__).resolve().parent
                                            / "knowledge.db"))
    parser.add_argument("-k", type=int, default=3)
    args = parser.parse_args()
    kb = KnowledgeBase(args.dir, db_path=args.db)
    print(f"index: {kb.chunk_count} chunks ({kb.embed_model})")
    for hit in kb.search(args.query, top=args.k):
        print(f"{hit['score']:.3f}  {hit['source']} > {hit['heading']}")
        print(f"       {hit['text'][:160]}")
