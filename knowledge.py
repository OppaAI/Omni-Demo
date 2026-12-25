#!/usr/bin/env python3
"""Local knowledge base for the omni relay (Obsidian/Markdown, stdlib only).

Point KNOWLEDGE_DIR at a folder of Markdown notes (an Obsidian vault works
as-is) and the relay pulls the most relevant sections into Aiko's prompt.
Nothing leaves the machine and no extra package is needed.

- Recursively reads .md/.markdown/.txt files; ignores hidden folders
  (`.obsidian`, `.git`, ...), attachments, and non-text files.
- Understands YAML frontmatter (`title`, `tags`, `aliases`), Obsidian
  `[[wikilinks]]`/embeds, headings, code fences, and tables well enough to
  search the prose.
- Splits notes into heading-scoped chunks and ranks them with local hash
  embeddings (word + character bigrams, so Japanese works too), keyword
  overlap, exact phrase hits, and title/tag boosts.
- The index lives in memory and reloads automatically when files change.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import time
from pathlib import Path

_EXTENSIONS = {".md", ".markdown", ".txt", ".mdx"}
_SKIP_DIRS = {"node_modules", "attachments", "assets", "templates"}
_TOKEN = re.compile(r"[a-z0-9]+|[\u3040-\u30ff\u4e00-\u9fff]")
_STOPWORDS = frozenset(
    "a an and are as at be by do does for from how i in is it me my "
    "of on or that the this there to was what when where which who why "
    "with you your".split())
_DIM = 256
_MAX_CHUNK = 900
_OVERLAP = 120
_REFRESH_SECONDS = 2.0
_MIN_SCORE = 0.12


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall((text or "").lower())


def _hash_embedding(text: str, dim: int = _DIM) -> list[float]:
    """Same local hashing embedding as memory.py (word + bigram features)."""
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
    """Markdown knowledge folder indexed in memory for local retrieval."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser()
        self._files: dict[str, tuple[int, int]] = {}
        self._chunks: list[dict] = []
        self._last_check = 0.0
        self.refresh(force=True)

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
                    "vec": _hash_embedding(searchable),
                })
        return out

    def refresh(self, force: bool = False) -> bool:
        """Rescan the folder if it changed; returns True when reloaded."""
        now = time.monotonic()
        if not force and now - self._last_check < _REFRESH_SECONDS:
            return False
        self._last_check = now
        snap = self._snapshot()
        if not force and snap == self._files:
            return False
        self._files = snap
        chunks: list[dict] = []
        for rel in snap:
            try:
                raw = (self.root / rel).read_text(
                    encoding="utf-8", errors="replace")
            except OSError:
                continue
            chunks.extend(self._parse_doc(rel, raw))
        self._chunks = chunks
        return True

    @property
    def chunk_count(self) -> int:
        self.refresh()
        return len(self._chunks)

    # -- retrieval ---------------------------------------------------
    def search(self, query: str, top: int = 3) -> list[dict]:
        self.refresh()
        text = re.sub(r"^\[[a-z]{2}\]\s*", "", (query or "").strip())
        text = " ".join(text.split())
        if not text or not self._chunks:
            return []
        qlow = text.lower()
        qvec = _hash_embedding(text)
        qtoks = set(_tokens(qlow)) - _STOPWORDS
        if not qtoks:
            qtoks = set(_tokens(qlow))
        scored: list[tuple[float, dict]] = []
        for ch in self._chunks:
            cos = _cosine(qvec, ch["vec"])
            common = qtoks & ch["toks"]
            overlap = len(common) / max(len(qtoks), 1)
            phrase = 1.0 if len(qlow) >= 2 and qlow in ch["lower"] else 0.0
            title_hit = 0.25 if any(
                tok in ch["title_lower"] for tok in common) else 0.0
            score = 0.55 * cos + 0.30 * overlap + 0.35 * phrase + title_hit
            if score >= _MIN_SCORE:
                scored.append((score, ch))
        scored.sort(key=lambda p: p[0], reverse=True)
        hits: list[dict] = []
        per_source: dict[str, int] = {}
        for score, ch in scored:
            if per_source.get(ch["source"], 0) >= 2:
                continue
            per_source[ch["source"]] = per_source.get(ch["source"], 0) + 1
            hits.append({
                "source": ch["source"],
                "title": ch["title"],
                "heading": ch["heading"],
                "text": ch["text"],
                "score": round(score, 4),
            })
            if len(hits) >= top:
                break
        return hits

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
    parser.add_argument("-k", type=int, default=3)
    args = parser.parse_args()
    kb = KnowledgeBase(args.dir)
    for hit in kb.search(args.query, top=args.k):
        print(f"{hit['score']:.3f}  {hit['source']} > {hit['heading']}")
        print(f"       {hit['text'][:160]}")
