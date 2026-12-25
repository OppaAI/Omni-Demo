import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory import (MemoryStore, WorkingMemory, default_db_path,
                    emotion_score)


def store(tmp_path):
    return MemoryStore(tmp_path / "memory.db")


def test_working_keeps_last_seven_chunks():
    working = WorkingMemory()
    for i in range(10):
        working.add(f"u{i}", f"r{i}")
    assert len(working.chunks) == 7
    assert working.chunks[0] == ("u3", "r3")


def test_save_and_recall_episodic(tmp_path):
    mem = store(tmp_path)
    mem.save_turn("Louis the black cat climbed on me in the park",
                  "He really likes you.")
    mem.save_turn("The weather is rainy today", "Take an umbrella.")
    hits = mem.recall("black cat Louis park")
    assert hits and "Louis" in hits[0]["text"]
    assert hits[0]["layer"] == "episodic"


def test_semantic_entity_procedural_prospective(tmp_path):
    mem = store(tmp_path)
    mem.add_semantic("User likes jasmine tea", kind="preference")
    mem.upsert_entity("Louis", kind="cat", notes="black park cat")
    mem.link_entities("Louis", "park", "lives near")
    mem.add_procedural("make tea", "boil water, steep three minutes")
    mem.add_prospective("water the plants", due=time.time() + 3600)
    assert mem.recall("jasmine tea preference")
    assert any(h["layer"] == "entity" for h in mem.recall("Louis cat"))
    assert any(h["layer"] == "procedural"
               for h in mem.recall("make tea steps"))
    assert any(h["layer"] == "prospective"
               for h in mem.recall("water plants reminder"))


def test_consolidate_lifts_facts_once(tmp_path):
    mem = store(tmp_path)
    mem.save_turn("My name is Jonathan and I live in Vancouver",
                  "Nice to meet you.")
    mem.save_turn("I really like jasmine tea", "Noted.")
    assert mem.consolidate() >= 2
    assert mem.consolidate() == 0
    texts = [r[0] for r in mem.db.execute("SELECT text FROM semantic")]
    assert "User's name is Jonathan" in texts
    assert any("jasmine tea" in t for t in texts)


def test_context_and_emotion(tmp_path):
    mem = store(tmp_path)
    mem.save_turn("I love walking with Louis!", "Me too!")
    assert "Louis" in mem.context_for("walking Louis")
    assert mem.context_for("quantum chromodynamics lattice") == ""
    assert emotion_score("I love this, thank you!") > emotion_score("ok")


def test_link_preserves_entity_details(tmp_path):
    mem = store(tmp_path)
    mem.upsert_entity("Louis", kind="cat", notes="black park cat")
    mem.link_entities("Louis", "park", "lives near")
    row = mem.db.execute(
        "SELECT kind,notes FROM entity WHERE name='Louis'").fetchone()
    assert row == ("cat", "black park cat")


def test_consolidate_skips_negated_remember(tmp_path):
    mem = store(tmp_path)
    mem.save_turn("I do not remember where I parked", "Oh no.")
    mem.save_turn("Please remember that my appointment is Monday.",
                  "Noted.")
    mem.consolidate()
    texts = [r[0] for r in mem.db.execute("SELECT text FROM semantic")]
    assert not any("parked" in t for t in texts)
    assert any("appointment is Monday" in t for t in texts)


def test_default_db_path_env(monkeypatch):
    monkeypatch.setenv("MEMORY_DB", "personal.db")
    assert default_db_path() == "personal.db"
    assert default_db_path("explicit.db") == "explicit.db"


# -- background LLM extraction ----------------------------------------
import json as _json

from memory import MemoryExtractor, extract_endpoint, parse_extraction

_FAKE = {
    "semantic": [
        {"kind": "preference", "text": "User likes jasmine tea"},
        {"kind": "fact", "text": "User lives in Vancouver"},
    ],
    "entities": [{"name": "Louis", "kind": "cat",
                  "notes": "black park cat"}],
    "links": [{"src": "Louis", "dst": "park", "relation": "lives near"}],
    "procedural": [{"name": "make tea",
                    "steps": "boil water, steep three minutes"}],
    "prospective": [{"text": "water the plants", "due": None}],
    "emotion": 0.8, "salience": 0.9,
}


def _fake_transport(content):
    def transport(url, payload, headers, timeout):
        assert url.endswith("/v1/chat/completions")
        assert payload["model"] == "fake-model"
        assert payload["max_tokens"] == 512
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        assert "Today is " in payload["messages"][1]["content"]
        return {"choices": [{"message": {"content": content}}]}
    return transport


def test_extraction_writes_all_layers_episodic_immutable(tmp_path):
    mem = store(tmp_path)
    eid = mem.save_turn("I like jasmine tea, Louis is my park cat",
                        "Noted.")
    ext = MemoryExtractor(mem, "http://127.0.0.1:18061", "fake-model",
                          transport=_fake_transport(_json.dumps(_FAKE)),
                          log=lambda *_: None)
    counts = ext.extract_turn(eid, "I like jasmine tea", "Noted.")
    assert counts == {"semantic": 2, "entity": 1, "link": 1,
                      "procedural": 1, "prospective": 1}
    row = mem.db.execute(
        "SELECT user_text,extracted FROM episodic WHERE id=?",
        (eid,)).fetchone()
    assert row == ("I like jasmine tea, Louis is my park cat", 1)
    assert mem.recall("jasmine tea preference")
    assert any(h["layer"] == "entity" for h in mem.recall("Louis cat"))
    # re-extraction dedupes semantic/prospective
    counts2 = ext.extract_turn(eid, "again", "ok")
    assert counts2 == {"semantic": 0, "entity": 0, "link": 0,
                       "procedural": 0, "prospective": 0}
    # unicode casefold dedupe + null fields never stored as text
    mem.apply_extraction({"semantic": [
        {"kind": "fact", "text": "User likes CAFÉ"}],
        "entities": [{"name": "Louis", "kind": None, "notes": None}]})
    mem.apply_extraction({"semantic": [
        {"kind": "fact", "text": "User likes café"}]})
    texts = [r[0] for r in mem.db.execute("SELECT text FROM semantic")]
    assert sum("caf" in t.lower() for t in texts) == 1
    row = mem.db.execute(
        "SELECT kind,notes FROM entity WHERE name='Louis'").fetchone()
    assert row == ("cat", "black park cat")
    # Smaller local models sometimes return steps as a list; join them.
    mem.apply_extraction({"procedural": [
        {"name": "make coffee", "steps": ["grind beans", "brew"]}]})
    row = mem.db.execute(
        "SELECT steps FROM procedural WHERE name='make coffee'").fetchone()
    assert row == ("grind beans; brew",)


def test_extraction_failure_never_blocks_or_corrupts(tmp_path):
    mem = store(tmp_path)
    eid = mem.save_turn("hello", "hi")
    def boom(*_a):
        raise RuntimeError("endpoint down")
    ext = MemoryExtractor(mem, "http://127.0.0.1:9", "fake-model",
                          transport=boom, log=lambda *_: None)
    ext.submit(eid, "hello", "hi")  # worker logs, does not raise
    ext._q.join()
    row = mem.db.execute(
        "SELECT user_text,extracted FROM episodic WHERE id=?",
        (eid,)).fetchone()
    assert row == ("hello", 0)


def test_extraction_off_by_default_and_endpoint_forms(tmp_path):
    mem = store(tmp_path)
    assert MemoryExtractor.from_config(mem, {}) is None
    assert MemoryExtractor.from_config(
        mem, {"MEMORY_EXTRACT_URL": "http://x"}) is None
    assert extract_endpoint("http://h:1") == \
        "http://h:1/v1/chat/completions"
    assert extract_endpoint("http://h:1/v1") == \
        "http://h:1/v1/chat/completions"
    assert extract_endpoint("http://h:1/v1/chat/completions") == \
        "http://h:1/v1/chat/completions"
    assert parse_extraction('```json\n{"semantic": []}\n```') == \
        {"semantic": []}


# -- Aiko-chan recall shape: FTS5 + graph + RRF + temporal ----------
def test_fts_keyword_pass_finds_exact_term(tmp_path):
    mem = store(tmp_path)
    mem.add_semantic("User keeps a xylophone in the spare room")
    mem.add_semantic("User likes jasmine tea", kind="preference")
    hits = mem.recall("xylophone")
    assert hits and "xylophone" in hits[0]["text"]
    assert "fts" in hits[0]["passes"]


def test_graph_spreading_reaches_linked_entity(tmp_path):
    mem = store(tmp_path)
    mem.upsert_entity("Louis", kind="cat", notes="black cat")
    mem.upsert_entity("riverside", kind="place", notes="quiet bench")
    mem.link_entities("Louis", "riverside", "hangs out at")
    mem.add_semantic("The riverside bench is green")
    hits = mem.recall("Louis")
    graph_hits = [h for h in hits if "graph" in h["passes"]]
    assert any("riverside" in h["text"] for h in graph_hits)


def test_rrf_fusion_ranks_multi_pass_hit_first(tmp_path):
    mem = store(tmp_path)
    mem.upsert_entity("Louis", kind="cat", notes="black park cat")
    mem.add_semantic("Louis the black cat sleeps in the park")
    mem.add_semantic("The park gate opens at dawn")
    hits = mem.recall("Louis black cat park")
    assert hits and len(hits[0]["passes"]) >= 2
    assert "Louis" in hits[0]["text"]


def test_temporal_rerank_newest_strong_hit_first(tmp_path):
    mem = store(tmp_path)
    mem.add_semantic("User drinks coffee in the morning")
    mem.add_semantic("User drinks tea in the morning")
    now = time.time()
    mem.db.execute(
        "UPDATE semantic SET ts=? WHERE text LIKE '%coffee%'",
        (now - 86400 * 60,))
    mem.db.execute(
        "UPDATE semantic SET ts=? WHERE text LIKE '%tea%'", (now,))
    mem.db.commit()
    hits = mem.recall("morning drink", now=now)
    assert hits and "tea" in hits[0]["text"]


def test_fts_backfill_for_pre_fts_database(tmp_path):
    mem = store(tmp_path)
    if not mem._fts:  # SQLite without FTS5: lexical fallback covers it
        return
    mem.add_semantic("User keeps a xylophone in the spare room")
    mem.db.execute("DELETE FROM memories_fts")
    mem.db.commit()
    mem.close()
    reopened = MemoryStore(tmp_path / "memory.db")
    hits = reopened.recall("xylophone")
    assert hits and "fts" in hits[0]["passes"]


def test_optional_reranker_hook(tmp_path):
    mem = MemoryStore(tmp_path / "memory.db",
                      reranker=lambda _q, hits: list(reversed(hits)))
    mem.add_semantic("User likes jasmine tea", kind="preference")
    mem.add_semantic("User likes green tea", kind="preference")
    plain = MemoryStore(tmp_path / "memory.db").recall("tea")
    reranked = mem.recall("tea")
    assert [h["text"] for h in reranked] == \
        [h["text"] for h in reversed(plain)]


def test_fts_reopen_repairs_incomplete_index(tmp_path):
    mem = store(tmp_path)
    if not mem._fts:
        return
    mem.add_semantic("User drinks tea")
    mem.add_semantic("User keeps a xylophone")
    # Simulate a failed index write: base row kept, index entry gone,
    # index still nonempty so an empty-only backfill would skip repair.
    mem.db.execute(
        "DELETE FROM memories_fts WHERE text LIKE '%xylophone%'")
    mem.db.commit()
    mem.close()
    reopened = MemoryStore(tmp_path / "memory.db")
    hits = reopened.recall("xylophone")
    assert hits and "fts" in hits[0]["passes"]


def test_fts_query_tokens_match_index_tokenizer(tmp_path):
    mem = store(tmp_path)
    if not mem._fts:
        return
    mem.add_semantic("User studies 日本語 every morning")
    mem.add_semantic("User drinks café au lait")
    hits = mem.recall("日本語")
    assert hits and "fts" in hits[0]["passes"]
    hits = mem.recall("café")
    assert hits and "fts" in hits[0]["passes"]


def test_graph_needs_whole_entity_name(tmp_path):
    mem = store(tmp_path)
    mem.upsert_entity("Ann", kind="person", notes="gardener")
    mem.upsert_entity("New York", kind="place", notes="big city")
    mem.add_semantic("The annual budget planning is done")
    mem.add_semantic("A new recipe for soup")
    for query in ("planning", "new recipe"):
        graph = [h for h in mem.recall(query) if "graph" in h["passes"]]
        assert not graph, (query, graph)
    hits = mem.recall("Ann")
    assert any("graph" in h["passes"] and "Ann" in h["text"]
               for h in hits)


def test_reranker_mutation_then_raise_keeps_hits(tmp_path):
    def bad_hook(_query, hits):
        hits[0]["text"] = "corrupted"
        raise RuntimeError("hook failed")
    mem = MemoryStore(tmp_path / "memory.db", reranker=bad_hook)
    mem.add_semantic("User likes jasmine tea", kind="preference")
    hits = mem.recall("jasmine tea")
    assert hits and "jasmine" in hits[0]["text"]
