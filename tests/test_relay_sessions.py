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


def test_blank_brain_response_retries_and_keeps_history_text_only(monkeypatch):
    requests = []

    class Response:
        def __init__(self, body):
            self.body = body
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def __iter__(self):
            return iter(self.body.splitlines(keepends=True))
        def read(self, *args):
            return self.body

    def urlopen(request, timeout):
        requests.append(json.loads(request.data))
        if requests[-1]['stream']:
            return Response(b'data: {"choices":[{"delta":{"content":"[calm, gentle]"}}]}\n\ndata: [DONE]\n')
        return Response(b'{"choices":[{"message":{"content":"Hello there."}}]}')

    monkeypatch.setattr(relay.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(relay, 'pcm24_to_wav16', lambda pcm: b'wav')
    history = []
    brain = relay.GemmaBrain('http://example', '')
    assert list(brain.iter_pieces(b'xx', said='[en] hello', history=history)) == ['Hello there.']
    assert len(requests) == 2
    assert history[0]['content'] == 'hello'


def test_transcribe_uses_detected_language_and_reports_failure(monkeypatch, capsys):
    class Result:
        returncode = 0
        stdout = b'[00:00:00 --> 00:00:01] <|ja|><|NEUTRAL|>\xe6\x9d\xb1\xe4\xba\xac\n'
        stderr = b''

    monkeypatch.setattr(relay, 'pcm24_to_wav16', lambda pcm: b'wav')
    monkeypatch.setattr(relay.subprocess, 'run', lambda *a, **k: Result())
    assert relay.transcribe(b'pcm', 'auto') == '[ja] 東京'
    assert relay.transcribe(b'pcm', 'en') == '[en] 東京'
    Result.returncode = 1
    Result.stderr = b'model load failed'
    assert relay.transcribe(b'pcm', 'auto') == ''
    assert 'model load failed' in capsys.readouterr().out


def test_empty_reply_and_tts_failure_are_visible_and_session_completes(monkeypatch):
    class Connection:
        def __init__(self):
            import base64
            self.incoming = iter([json.dumps({'type': 'audio_chunk', 'data': base64.b64encode(b'00').decode()}),
                                  json.dumps({'type': 'end_turn'})])
            self.sent = []
        async def recv(self):
            return next(self.incoming)
        async def send(self, text):
            self.sent.append(json.loads(text))

    class Brain:
        def iter_pieces(self, *args, **kwargs):
            yield '[calm, gentle]'

    class TTS:
        def speak(self, text):
            raise RuntimeError('offline')

    monkeypatch.setattr(relay, 'transcribe', lambda pcm, language: '[en] hello')
    conn = Connection()
    asyncio.run(relay.page_turn(conn, {'ASR_LANGUAGE': 'en'}, TTS(), Brain(), []))
    assert any(f['type'] == 'status' and 'Voice generation failed' in f['status'] for f in conn.sent)
    assert conn.sent[-1]['type'] == 'transcript_done'
    assert conn.sent[-1]['text'] == "Sorry, I couldn't respond. Please try again."
