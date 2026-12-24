import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory import MemoryStore, WorkingMemory, emotion_score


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
    assert any("Jonathan" in t for t in texts)
    assert any("jasmine tea" in t for t in texts)


def test_context_and_emotion(tmp_path):
    mem = store(tmp_path)
    mem.save_turn("I love walking with Louis!", "Me too!")
    assert "Louis" in mem.context_for("walking Louis")
    assert mem.context_for("quantum chromodynamics lattice") == "" \
        or "quantum" not in mem.context_for("quantum chromodynamics")
    assert emotion_score("I love this, thank you!") > emotion_score("ok")
