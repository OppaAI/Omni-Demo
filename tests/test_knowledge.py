import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from knowledge import KnowledgeBase


def make_vault(tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "visiting.md").write_text(
        "---\ntitle: Visitor Info\ntags: [hours, faq]\n---\n"
        "# Opening hours\n"
        "We are open Monday to Friday from 9:00 to 18:00.\n\n"
        "# Parking\n"
        "Free parking is available behind the building for visitors.\n",
        encoding="utf-8")
    (vault / "sub").mkdir()
    (vault / "sub" / "policies.md").write_text(
        "# Returns\nReturns are accepted within 30 days with a receipt. "
        "See [[visiting|visitor info]] for hours.\n",
        encoding="utf-8")
    (vault / "jp").mkdir()
    (vault / "jp" / "案内.md").write_text(
        "# 営業時間\n営業時間は平日9時から18時までです。\n",
        encoding="utf-8")
    # Hidden folders must be ignored.
    (vault / ".obsidian").mkdir()
    (vault / ".obsidian" / "workspace.md").write_text(
        "secret obsidian trash", encoding="utf-8")
    (vault / "logo.png").write_bytes(b"\x89PNG\r\n")
    return vault


def test_search_english_and_frontmatter(tmp_path):
    kb = KnowledgeBase(make_vault(tmp_path))
    hits = kb.search("opening hours visitor")
    assert hits
    assert hits[0]["source"] == "visiting.md"
    assert "9:00 to 18:00" in hits[0]["text"]
    # Wikilink cleaned, body searchable.
    hits = kb.search("returns receipt 30 days")
    assert hits and any("30 days" in h["text"] for h in hits)
    assert all("obsidian trash" not in h["text"]
               for h in kb.search("secret obsidian trash"))


def test_search_japanese(tmp_path):
    kb = KnowledgeBase(make_vault(tmp_path))
    hits = kb.search("営業時間は？")
    assert hits
    assert hits[0]["source"] == "jp/案内.md"
    assert "平日9時" in hits[0]["text"]


def test_context_for_and_empty(tmp_path):
    kb = KnowledgeBase(make_vault(tmp_path))
    ctx = kb.context_for("Where can visitors park?")
    assert "Knowledge base excerpts" in ctx
    assert "Free parking" in ctx
    assert kb.context_for("quantum chromodynamics lattice QCD") == ""
    assert kb.context_for("") == ""


def test_refresh_picks_up_new_files(tmp_path):
    vault = make_vault(tmp_path)
    kb = KnowledgeBase(vault)
    assert kb.search("gift wrapping") == []
    (vault / "gifts.md").write_text(
        "# Gift wrapping\nGift wrapping is free at the front desk.\n",
        encoding="utf-8")
    # Force the refresh throttle to expire.
    kb._last_check = time.monotonic() - 10
    hits = kb.search("gift wrapping front desk")
    assert hits and hits[0]["source"] == "gifts.md"


def test_unreadable_changed_note_keeps_old_index_and_is_retried(tmp_path, monkeypatch):
    vault = make_vault(tmp_path)
    kb = KnowledgeBase(vault)
    note = vault / "visiting.md"
    note.write_text("# Parking\nParking is now on the roof.", encoding="utf-8")
    original = Path.read_text

    def read_text(path, *args, **kwargs):
        if path == note:
            raise OSError("temporarily unavailable")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", read_text)
        kb.refresh(force=True)
        assert "Free parking" in kb.results_text("visitor parking")
    kb.refresh(force=True)
    assert "on the roof" in kb.results_text("parking")


def test_missing_directory_is_empty(tmp_path):
    kb = KnowledgeBase(tmp_path / "does-not-exist")
    assert kb.chunk_count == 0
    assert kb.search("anything") == []
    assert kb.context_for("anything") == ""


class FakeEmbedder:
    """Tiny deterministic embedder to exercise the vector / sqlite-vec path."""

    model = "fake-vec"

    def __init__(self):
        self.embed_many_calls = 0

    def _vec(self, text):
        low = text.lower()
        if "park" in low:
            return [1.0, 0.0, 0.0, 0.0]
        if "hour" in low or "open" in low:
            return [0.0, 1.0, 0.0, 0.0]
        if "refund" in low or "return" in low:
            return [0.0, 0.0, 1.0, 0.0]
        return [0.0, 0.0, 0.0, 1.0]

    def embed_with_model(self, text):
        return self._vec(text), self.model

    def embed_many_with_model(self, texts):
        self.embed_many_calls += 1
        return [(self._vec(t), self.model) for t in texts]


def test_persistent_sqlite_index_and_vector_search(tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "parking.md").write_text(
        "# Parking\nVisitor parking is behind the building.\n",
        encoding="utf-8")
    (vault / "hours.md").write_text(
        "# Hours\nWe open from 9 to 18.\n", encoding="utf-8")
    db = tmp_path / "knowledge.db"
    emb = FakeEmbedder()
    kb = KnowledgeBase(vault, db_path=db, embedder=emb)
    assert kb.embed_model == "fake-vec"
    hits = kb.search("where do visitors park")
    assert hits and hits[0]["source"] == "parking.md"
    assert kb.search("quantum chromodynamics") == []
    if kb._vec_ready:
        assert kb._vec_dim == 4

    # Reopening the same index must reuse stored chunks/vectors.
    emb2 = FakeEmbedder()
    kb2 = KnowledgeBase(vault, db_path=db, embedder=emb2)
    assert emb2.embed_many_calls == 0
    assert kb2.chunk_count == 2
    hits = kb2.search("opening hours")
    assert hits and hits[0]["source"] == "hours.md"
