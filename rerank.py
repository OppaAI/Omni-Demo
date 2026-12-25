#!/usr/bin/env python3
"""Local reranker client shared by memory.py and knowledge.py.

Serves the Qwen3-Reranker-0.6B GGUF through the plain llama-server
chat endpoint (llama-server's --reranking endpoint builds the wrong
prompt for this model family, so scoring is done client-side in the
documented Qwen3-Reranker format): given (query, document) the model
must answer "yes" or "no", and the graded score is the softmax over
the yes/no token logprobs.

Fast (~30ms per pair on a 0.6B Q8), multilingual with one caveat:
Japanese queries hitting English documents score poorly (the model is
trained mainly on English/Chinese), so queries containing Japanese
characters skip the reranker and keep the Voyage embedding ranking,
which is strongly cross-lingual. Failures disable the reranker for a
minute (circuit breaker) and leave the caller's order untouched.
Nothing leaves the machine.
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

_CJK = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
_JUDGE_SYSTEM = (
    "Judge whether the Document meets the requirements based on the "
    "Query and the Instruction provided. Note that the answer can only "
    'be "yes" or "no".')


class Reranker:
    """Client for a local llama-server serving Qwen3-Reranker GGUF."""

    def __init__(self, url: str, model: str = "qwen3-reranker",
                 timeout: float = 5.0, workers: int = 8,
                 retry_seconds: float = 60.0, log=print, transport=None):
        self.url = (url or "").strip().rstrip("/")
        self.model = model or "qwen3-reranker"
        self.timeout = timeout
        self.retry_seconds = retry_seconds
        self.log = log
        self._transport = transport  # tests: payload -> response dict
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(workers)))
        self._retry_at = 0.0
        self._warned = False

    # -- scoring -----------------------------------------------------
    @staticmethod
    def _score_from_response(data: dict) -> float:
        """Softmax over the yes/no logprobs of the first token."""
        choice = (data.get("choices") or [{}])[0]
        text = ((choice.get("message") or {}).get("content")
                or choice.get("text") or "").strip().lower()
        yes = no = None
        logprobs = ((choice.get("logprobs") or {})
                    .get("content") or [{}])[0]
        for entry in (logprobs.get("top_logprobs") or [])[:20]:
            token = (entry.get("token") or "").strip().lower()
            if token == "yes" and yes is None:
                yes = float(entry.get("logprob", -50.0))
            elif token == "no" and no is None:
                no = float(entry.get("logprob", -50.0))
        if yes is None and no is None:
            # Model did not consider yes/no: fall back to the text.
            return 1.0 if text.startswith("yes") else 0.0
        yes = -50.0 if yes is None else yes
        no = -50.0 if no is None else no
        return math.exp(yes) / (math.exp(yes) + math.exp(no))

    def _pair_payload(self, query: str, doc: str) -> dict:
        return {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 1,
            "logprobs": 20,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user", "content":
                 f"<|doc_start|>Document: {doc}<|doc_end|>\n"
                 f"Query: {query}"},
            ],
        }

    def _score_one(self, query: str, doc: str) -> tuple[int, float] | None:
        if self._transport is not None:
            data = self._transport(self._pair_payload(query, doc))
        else:
            body = json.dumps(self._pair_payload(query, doc)).encode()
            req = urllib.request.Request(
                f"{self.url}/v1/chat/completions", data=body,
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        return self._score_from_response(data)

    def rerank(self, query: str, texts: list[str]) -> list[tuple[int, float]]:
        """Score (index, relevance) pairs, best first.

        Returns [] when reranking does not apply (Japanese query, empty
        input, server unreachable after the circuit breaker tripped)."""
        if not query or not texts:
            return []
        if _CJK.search(query):
            return []  # Voyage's cross-lingual ranking is better here
        if time.monotonic() < self._retry_at:
            return []
        futures = []
        for idx, doc in enumerate(texts):
            if not doc:
                continue
            futures.append((idx, self._pool.submit(
                self._score_one, query, doc[:1500])))
        scored: list[tuple[int, float]] = []
        failed = False
        for idx, future in futures:
            try:
                result = future.result()
            except Exception:  # noqa: BLE001 - one bad pair must not
                failed = True  # poison the whole recall order
                continue
            if result is not None:
                scored.append((idx, float(result)))
        if failed and not scored:
            self._trip()
        scored.sort(key=lambda p: p[1], reverse=True)
        return scored

    def _trip(self) -> None:
        self._retry_at = time.monotonic() + self.retry_seconds
        if not self._warned:
            self._warned = True
            self.log(f"reranker unavailable ({self.url}); skipping "
                     f"reranking, will retry in "
                     f"{int(self.retry_seconds)}s")

    # -- hooks -------------------------------------------------------
    def as_hook(self):
        """reranker(query, hits) -> hits: reorder dicts with a 'text'
        field (memory recall and knowledge search share this shape).
        Unscored/failed items keep their original order at the end."""
        def hook(query: str, hits: list[dict]) -> list[dict]:
            if not hits:
                return hits
            scored = self.rerank(query, [h.get("text", "") for h in hits])
            if not scored:
                return hits
            ranked = [hits[i] for i, _ in scored]
            used = {i for i, _ in scored}
            ranked.extend(h for i, h in enumerate(hits) if i not in used)
            return ranked
        return hook
