import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import relay


def test_conversation_history_is_per_connection(monkeypatch):
    seen = {}

    async def fake_turn(conn, config, tts, brain, history):
        if conn in seen:
            assert history == [conn]
            raise EOFError()
        seen[conn] = history
        assert history == []
        history.append(conn)
        await asyncio.sleep(0)

    monkeypatch.setattr(relay, "page_turn", fake_turn)

    async def run():
        await asyncio.gather(relay.handler("first", {}, None, None),
                             relay.handler("second", {}, None, None))

    asyncio.run(run())
    assert seen["first"] is not seen["second"]


def test_brain_uses_supplied_history(monkeypatch):
    requests = []

    class Response:
        def __enter__(self):
            return iter([b'data: {"choices":[{"delta":{"content":"Hello."}}]}\n',
                         b'data: [DONE]\n'])

        def __exit__(self, *args):
            pass

    def urlopen(request, timeout):
        requests.append(json.loads(request.data))
        return Response()

    monkeypatch.setattr(relay.urllib.request, "urlopen", urlopen)
    brain = relay.GemmaBrain("http://example", "")
    first, second = [], []
    list(brain.iter_pieces(b"\0\0" * 240, said="[en] hi", history=first))
    list(brain.iter_pieces(b"\0\0" * 240, said="[en] hello", history=second))
    list(brain.iter_pieces(b"\0\0" * 240, said="[en] again", history=first))
    assert len(requests[0]["messages"]) == 1
    assert len(requests[1]["messages"]) == 1
    assert len(requests[2]["messages"]) == 3
