import json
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


# -- forgetting / conflict resolution / aliases / reminders / repair --
def test_forgetting_archives_decayed_but_keeps_recent_and_protected(tmp_path):
    mem = store(tmp_path)
    now = time.time()
    old_turn = mem.save_turn("User once tried fencing", "How was it?",
                             ts=now - 200 * 86400)
    old_fact = mem.add_semantic("User once tried fencing", kind="fact")
    protected = mem.add_semantic("My birthday is January 1", kind="fact")
    recent = mem.save_turn("User likes tea today", "Nice.", ts=now)
    mem.db.execute("UPDATE semantic SET ts=?, last_access=NULL WHERE text=?",
                   (now - 200 * 86400, "User once tried fencing"))
    mem.db.execute("UPDATE semantic SET ts=?, last_access=NULL WHERE text=?",
                   (now - 200 * 86400, "My birthday is January 1"))
    mem.db.commit()
    dry = mem.forget(now=now, dry_run=True)
    assert dry["archived"] == 0 and len(dry["candidates"]) == 2
    way_old = mem.save_turn("User old archived note", "ok",
                            ts=now - 10 * 86400)
    mem.db.execute("UPDATE episodic SET ts=? WHERE id=?",
                   (now - 200 * 86400, way_old))
    mem.db.commit()
    result = mem.forget(now=now)
    assert result["archived"] >= 3
    rows = dict((r[0], r[1]) for r in mem.db.execute(
        "SELECT id,status FROM episodic"))
    assert rows[old_turn] == "archived"
    assert rows[way_old] == "archived"
    assert rows[recent] == "active"
    sem = dict((r[0], r[1]) for r in mem.db.execute(
        "SELECT text,status FROM semantic"))
    assert sem["User once tried fencing"] == "archived"
    assert sem["My birthday is January 1"] == "active"
    # archived rows no longer enter recall
    assert "fencing" not in mem.context_for("fencing")
    # restating an archived fact reactivates it
    assert mem.add_semantic("User once tried fencing", kind="fact") is True
    assert any(h["layer"] == "semantic" and "fencing" in h["text"]
               for h in mem.recall("fencing"))


def test_recall_refreshes_retention_and_spaced_days(tmp_path):
    mem = store(tmp_path)
    now = time.time()
    old_id = mem.save_turn("User talked about sailing", "Love it.",
                           ts=now - 200 * 86400)
    mem.recall("sailing", now=now)
    row = mem.db.execute(
        "SELECT access_count,access_days,last_access FROM episodic WHERE id=?",
        (old_id,)).fetchone()
    assert row[0] == 1 and row[1] == 1 and row[2] == now
    result = mem.forget(now=now)
    assert result["archived"] == 0
    assert mem.db.execute(
        "SELECT status FROM episodic WHERE id=?", (old_id,)).fetchone()[0] \
        == "active"


def test_extraction_supersedes_conflicting_fact(tmp_path):
    mem = store(tmp_path)
    mem.add_semantic("User lives in Vancouver", kind="fact")
    payload = {
        "semantic": [{
            "kind": "fact", "text": "User lives in Tokyo",
            "supersedes": "User lives in Vancouver"}],
        "entities": [], "links": [], "procedural": [],
        "prospective": [], "emotion": 0.0, "salience": 0.0,
    }
    ext = MemoryExtractor(mem, "http://127.0.0.1:18061", "fake-model",
                          transport=_fake_transport(_json.dumps(payload)),
                          log=lambda *_: None)
    counts = ext.extract_turn(None, "Actually I moved to Tokyo", "Oh!")
    assert counts["semantic"] == 1
    rows = {r[0]: (r[1], r[2]) for r in mem.db.execute(
        "SELECT text,status,superseded_by FROM semantic")}
    assert rows["User lives in Vancouver"][0] == "superseded"
    assert rows["User lives in Vancouver"][1] is not None
    assert rows["User lives in Tokyo"][0] == "active"
    hits = mem.recall("where does user live")
    assert not any("Vancouver" in h["text"] for h in hits)


def test_entity_alias_and_embedding(tmp_path):
    mem = store(tmp_path)
    mem.upsert_entity("Louis", kind="cat", notes="black cat",
                      aliases=["ルイ"])
    mem.upsert_entity("ルイ", kind="thing", notes="")
    rows = mem.db.execute(
        "SELECT name,kind,notes,aliases,embedding FROM entity").fetchall()
    assert len(rows) == 1
    name, kind, notes, aliases, embedding = rows[0]
    assert name == "Louis" and kind == "cat" and notes == "black cat"
    assert "ルイ" in aliases and embedding
    mem.link_entities("ルイ", "park", "lives near")
    link = mem.db.execute(
        "SELECT src,dst FROM entity_link").fetchone()
    louis_id = mem.db.execute(
        "SELECT id FROM entity WHERE name='Louis'").fetchone()[0]
    assert link[0] == louis_id
    hits = mem.recall("ルイ")
    assert any(h["layer"] == "entity" and "Louis" in h["text"]
               and "graph" in h["passes"] for h in hits)


def test_due_reminders_surface_in_context(tmp_path):
    mem = store(tmp_path)
    now = time.time()
    mem.add_prospective("dentist appointment", due=now + 3600)
    mem.add_prospective("far future trip", due=now + 72 * 3600)
    ctx = mem.context_for("quantum chromodynamics lattice")
    assert "dentist appointment" in ctx
    assert "far future trip" not in ctx
    due = mem.due_prospective(now=now)
    assert [r["text"] for r in due] == ["dentist appointment"]
    assert due[0]["overdue"] is False


def test_reembed_stale_and_maintenance(tmp_path):
    path = tmp_path / "memory.db"
    mem = MemoryStore(path)
    mem.add_semantic("User likes jasmine tea", kind="preference")
    old_model = mem.db.execute(
        "SELECT embed_model FROM semantic").fetchone()[0]
    mem.close()

    class FakeEmbedder:
        model = "new-model"

        def embed_with_model(self, text):
            return [1.0, 0.0], self.model

        def embed_many_with_model(self, texts):
            return [([1.0, 0.0], self.model) for _ in texts]

    mem = MemoryStore(path, embedder=FakeEmbedder())
    assert old_model != "new-model"
    assert mem.reembed_stale() == 1
    row = mem.db.execute(
        "SELECT embed_model,embedding FROM semantic").fetchone()
    assert row[0] == "new-model" and row[1] == "[1.0, 0.0]"
    stats = mem.maintenance()
    assert set(stats) == {"consolidated", "reembedded", "archived"}


def test_sqlite_vec_index_syncs_with_recall_and_forget(tmp_path):
    mem = store(tmp_path)
    mem.add_semantic("User likes jasmine tea", kind="preference")
    if mem._vec_mod is None:
        return  # Python cosine fallback still covered by other tests
    assert mem._vec_ready
    count = mem.db.execute(
        "SELECT count(*) FROM semantic_vec").fetchone()[0]
    assert count == 1
    hits = mem.recall("jasmine tea")
    assert any(h["layer"] == "semantic" and "jasmine" in h["text"]
               and "vector" in h["passes"] for h in hits)
    now = time.time()
    mem.db.execute(
        "UPDATE semantic SET ts=?, last_access=NULL, access_count=0,"
        " access_days=0, last_access_day=0 WHERE text=?",
        (now - 200 * 86400, "User likes jasmine tea"))
    mem.db.commit()
    assert mem.forget(now=now)["archived"] == 1
    assert mem.db.execute(
        "SELECT count(*) FROM semantic_vec").fetchone()[0] == 0
    assert not any("jasmine" in h["text"] for h in mem.recall("jasmine"))


def test_observations_profile_and_synthesis(tmp_path):
    mem = store(tmp_path)
    mem.add_semantic("User likes jasmine tea", kind="preference")
    mem.add_semantic("User has a cat named Louis", kind="fact")
    calls = []

    def transport(url, payload, headers, timeout):
        calls.append(payload)
        content = _json.dumps({"observations": [
            {"text": "User likes jasmine tea and has a black cat Louis.",
             "evidence": 2},
        ]})
        return {"choices": [{"message": {"content": content}}]}

    ext = MemoryExtractor(mem, "http://127.0.0.1:18061", "fake-model",
                          transport=transport, log=lambda *_: None)
    assert ext.synthesize_observations() == 1
    assert len(calls) == 1
    assert "Known facts" in calls[0]["messages"][1]["content"]
    assert "jasmine tea" in calls[0]["messages"][1]["content"]
    assert mem.active_observations()[0]["evidence"] == 2
    hits = mem.recall("jasmine tea cat profile")
    assert any(h["layer"] == "observation" and "Louis" in h["text"]
               for h in hits)
    if mem._vec_mod is not None:
        assert mem.db.execute(
            "SELECT count(*) FROM observation_vec").fetchone()[0] == 1
    # unchanged facts: no second LLM call
    assert ext.synthesize_observations() == 0
    assert len(calls) == 1
    # new fact -> synthesized list replaces stale observation
    mem.add_semantic("User moved to Tokyo", kind="fact")

    def transport2(url, payload, headers, timeout):
        calls.append(payload)
        content = _json.dumps({"observations": [
            {"text": "User lives in Tokyo.", "evidence": 1},
        ]})
        return {"choices": [{"message": {"content": content}}]}

    ext2 = MemoryExtractor(mem, "http://127.0.0.1:18061", "fake-model",
                           transport=transport2, log=lambda *_: None)
    assert ext2.synthesize_observations() == 1
    assert [o["text"] for o in mem.active_observations()] == \
        ["User lives in Tokyo."]
    old = mem.db.execute(
        "SELECT status FROM observation WHERE text LIKE '%jasmine%'"
    ).fetchone()
    assert old is not None and old[0] == "superseded"


def test_similar_fact_pairs_uses_vec_knn(tmp_path):
    mem = store(tmp_path)
    if mem._vec_mod is None:
        return  # needs sqlite-vec for the KNN pass
    for text in ("User likes jasmine tea",
                 "User likes jasmine tea."):  # differs only by period
        mem.db.execute(
            "INSERT INTO semantic (ts,kind,text,emotion,salience,"
            "embedding,embed_model) VALUES (?,?,?,?,?,?,?)",
            (time.time(), "fact", text, 0.0, 0.4,
             json.dumps([1.0, 0.0, 0.0, 0.0]), "hash-256"))
    mem.db.execute(
        "INSERT INTO semantic (ts,kind,text,emotion,salience,"
        "embedding,embed_model) VALUES (?,?,?,?,?,?,?)",
        (time.time(), "fact", "User lives in Vancouver", 0.0, 0.4,
         json.dumps([0.0, 1.0, 0.0, 0.0]), "hash-256"))  # orthogonal
    mem.db.commit()
    assert mem._rebuild_vec("hash-256", 4) == 3
    pairs = mem.similar_fact_pairs(threshold=0.80)
    assert len(pairs) == 1
    a, b, sim = pairs[0]
    assert {a.rstrip("."), b.rstrip(".")} == {"User likes jasmine tea"}
    assert sim >= 0.99


def test_reflect_merges_and_supersedes(tmp_path):
    mem = store(tmp_path)
    mem.add_semantic("User lives in Vancouver", kind="fact")
    mem.add_semantic("User moved to Tokyo", kind="fact")
    mem.add_semantic("User has a cat named Louis", kind="fact")
    mem.add_semantic("Louis is a black cat", kind="fact")
    mem.set_meta("obs_facts_hash", "stale-fingerprint")
    mem.similar_fact_pairs = lambda **_kw: [  # monkeypatch the finder
        ("User lives in Vancouver", "User moved to Tokyo", 0.91),
        ("User has a cat named Louis", "Louis is a black cat", 0.88),
    ]
    content = _json.dumps({"actions": [
        {"op": "supersede", "old": "User lives in Vancouver",
         "new": "User moved to Tokyo"},
        {"op": "merge",
         "olds": ["User has a cat named Louis", "Louis is a black cat"],
         "new": "User has a black cat named Louis"},
    ]})

    def transport(url, payload, headers, timeout):
        assert "Similar fact pairs" in payload["messages"][1]["content"]
        return {"choices": [{"message": {"content": content}}]}

    ext = MemoryExtractor(mem, "http://127.0.0.1:18061", "fake-model",
                          transport=transport, log=lambda *_: None)
    result = ext.reflect()
    assert result == {"pairs": 2, "supersede": 1, "merge": 1}
    rows = {r[0]: (r[1], r[2]) for r in mem.db.execute(
        "SELECT text,status,superseded_by FROM semantic")}
    assert rows["User lives in Vancouver"][0] == "superseded"
    assert rows["User has a cat named Louis"][0] == "superseded"
    assert rows["Louis is a black cat"][0] == "superseded"
    assert rows["User has a black cat named Louis"][0] == "active"
    assert "User moved to Tokyo" in rows
    # reflect invalidated the profile fingerprint so observe re-runs
    assert mem.get_meta("obs_facts_hash") == ""
    # a model that returns garbage never raises and changes nothing
    bad = MemoryExtractor(mem, "http://127.0.0.1:18061", "fake-model",
                          transport=_fake_transport("no json here"),
                          log=lambda *_: None)
    assert bad.reflect() == {"pairs": 0, "supersede": 0, "merge": 0}


def test_context_for_reranks_a_wider_pool(tmp_path):
    seen_sizes = []

    def hook(_query, hits):
        seen_sizes.append(len(hits))
        # promote the last hit to the front, cut happens in context_for
        return list(reversed(hits))

    mem = MemoryStore(tmp_path / "memory.db", reranker=hook)
    for i in range(15):
        mem.add_semantic(f"User fact number {i}", kind="fact")
    ctx = mem.context_for("User fact", top=5)
    assert seen_sizes == [13]  # top + _RERANK_POOL_EXTRA pool
    lines = [l for l in ctx.splitlines() if l.startswith("- ")]
    assert len(lines) == 5  # cut back to top after reranking


def test_episodic_memory_survives_reopening(tmp_path):
    path = tmp_path / 'persistent.db'
    first = MemoryStore(path)
    first.save_turn('My favorite color is teal.', 'I will remember teal.')
    first.close()
    second = MemoryStore(path)
    rows = second.db.execute('SELECT user_text, reply_text FROM episodic').fetchall()
    assert rows == [('My favorite color is teal.', 'I will remember teal.')]
    assert any('teal' in hit['text'].lower() for hit in second.recall('favorite color teal'))
    second.close()
