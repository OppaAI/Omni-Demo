import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rerank import Reranker


def _response(yes_logprob=None, no_logprob=None, text=""):
    """Fake llama-server chat completion with top-2 logprobs."""
    top = []
    if yes_logprob is not None:
        top.append({"token": "yes", "logprob": yes_logprob})
    if no_logprob is not None:
        top.append({"token": "no", "logprob": no_logprob})
    return {
        "choices": [{
            "message": {"content": text},
            "logprobs": {"content": [{"top_logprobs": top}]},
        }],
    }


def test_score_is_softmax_of_yes_no_logprobs():
    rr = Reranker("http://127.0.0.1:18063")
    score = rr._score_from_response(_response(-0.1, -3.0))
    expected = math.exp(-0.1) / (math.exp(-0.1) + math.exp(-3.0))
    assert abs(score - expected) < 1e-9
    assert score > 0.9
    # "no" dominant
    score = rr._score_from_response(_response(-4.0, -0.2))
    assert score < 0.05


def test_rerank_orders_documents_and_skips_japanese_queries():
    scores = {0: 0.9, 1: 0.1, 2: 0.6}

    def transport(payload):
        doc = payload["messages"][1]["content"]
        which = [i for i, d in enumerate(docs) if f"Document: {d}" in doc]
        s = scores[which[0]]
        return _response(math.log(s) if s else -50.0,
                         math.log(1 - s) if s < 1 else -50.0)

    docs = ["User has a black cat named Louis",
            "User likes jasmine tea",
            "The park is quiet in the morning"]
    rr = Reranker("http://127.0.0.1:18063", transport=transport,
                  log=lambda *_: None)
    ranked = rr.rerank("black cat", docs)
    assert [i for i, _ in ranked] == [0, 2, 1]
    # Japanese queries keep the embedding ranking instead.
    assert rr.rerank("黒猫 の公園", docs) == []
    assert rr.rerank("", docs) == []


def test_hook_reorders_hits_and_passes_through_failures():
    def transport(payload):
        raise RuntimeError("reranker down")

    rr = Reranker("http://127.0.0.1:9", transport=transport,
                  retry_seconds=60.0, log=lambda *_: None)
    hook = rr.as_hook()
    hits = [{"text": "a", "n": 0}, {"text": "b", "n": 1}]
    assert hook("query", hits) == hits  # failure keeps order
    # circuit breaker: no further attempts until retry_seconds passes
    assert rr._retry_at > 0.0
    assert rr.rerank("query", ["a"]) == []


def test_hook_orders_scored_hits_and_appends_unscored():
    def transport(payload):
        doc = payload["messages"][1]["content"]
        document = doc.split("<|doc_end|>")[0]
        if "black cat" in document:
            return _response(-0.05, -3.0)   # strong yes
        return _response(-5.0, -0.05)       # strong no

    rr = Reranker("http://127.0.0.1:18063", transport=transport,
                  log=lambda *_: None)
    hook = rr.as_hook()
    hits = [{"text": "User likes jasmine tea"},
            {"text": "User has a black cat named Louis"},
            {"text": ""}]  # empty text is never scored
    out = hook("black cat", hits)
    assert out[0]["text"] == "User has a black cat named Louis"
    assert out[1]["text"] == "User likes jasmine tea"
    assert out[2]["text"] == ""  # unscored keeps original order at end
