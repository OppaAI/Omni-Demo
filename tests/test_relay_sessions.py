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


def test_display_preserves_leading_emoji_and_punctuation():
    assert relay.display_reply("😊: [bright, cheerful] Hello!") == "😊: Hello!"
    assert relay.display_reply("😊; [calm, gentle] Hello!") == "😊; Hello!"


def test_irodori_sends_english_words_without_delivery_markup(monkeypatch):
    payloads = []
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return b'wav'
    def urlopen(req, timeout):
        payloads.append(json.loads(req.data))
        return Response()
    monkeypatch.setattr(relay.urllib.request, 'urlopen', urlopen)
    voice = relay.IrodoriTTS('http://example', 'aiko')
    voice.speak('😊: [bright, cheerful] Hello, how are you?')
    assert payloads[0]['input'] == 'Hello, how are you?'


def test_greeting_is_english_and_sent_before_audio():
    class Connection:
        def __init__(self): self.sent = []
        async def recv(self): return json.dumps({'type': 'greeting'})
        async def send(self, value): self.sent.append(json.loads(value))
    class Voice:
        def speak(self, text):
            assert 'Hello!' in text
            return b'wav'
    conn = Connection()
    asyncio.run(relay.page_turn(conn, {}, Voice(), None, []))
    assert [frame['type'] for frame in conn.sent] == ['transcript', 'audio', 'transcript_done']
    assert 'Hello!' in conn.sent[0]['text']


def test_realtime_interrupt_discards_old_turn(monkeypatch):
    class Connection:
        def __init__(self):
            self.frames = asyncio.Queue()
            self.sent = []
        def __aiter__(self): return self
        async def __anext__(self):
            value = await self.frames.get()
            if value is None: raise StopAsyncIteration
            return json.dumps(value)
        async def send(self, value): self.sent.append(json.loads(value))
    async def fake_turn(conn, config, tts, brain, history):
        frame = json.loads(await conn.recv())
        if frame['type'] == 'audio_chunk' and conn.turn_id == 1:
            await asyncio.sleep(10)
        await conn.send(json.dumps({'type': 'transcript_done', 'text': 'done'}))
    monkeypatch.setattr(relay, 'page_turn', fake_turn)
    async def run():
        conn = Connection()
        task = asyncio.create_task(relay.realtime_handler(conn, {}, None, None))
        for frame in [{'type':'start_turn','turn_id':1}, {'type':'audio_chunk','turn_id':1},
                      {'type':'start_turn','turn_id':2}, {'type':'audio_chunk','turn_id':2}]:
            await conn.frames.put(frame)
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.03)
        await conn.frames.put(None)
        await task
        assert conn.sent == [{'type':'transcript_done', 'text':'done', 'turn_id':2}]
    asyncio.run(run())


def test_irodori_skips_empty_delivery_fragments(monkeypatch):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("empty fragment must not reach the TTS server")
    monkeypatch.setattr(relay.urllib.request, "urlopen", fail_if_called)
    voice = relay.IrodoriTTS("http://example", "aiko")
    for fragment in ("😊", "[bright, cheerful]", "😊: [calm, gentle]", "</slow>"):
        assert voice.speak(fragment) == b""


def test_reply_skips_empty_audio_fragments(monkeypatch):
    class Connection:
        def __init__(self):
            self.frames = iter([json.dumps({"type":"audio_chunk", "data":"MDA="}), json.dumps({"type":"end_turn"})])
            self.sent = []
        async def recv(self): return next(self.frames)
        async def send(self, data): self.sent.append(json.loads(data))
    class Brain:
        def iter_pieces(self, *args, **kwargs): yield "Hello there. [calm, gentle]"
    class Voice:
        def speak(self, text): return b"" if text.startswith("[") else b"wav"
    monkeypatch.setattr(relay, "transcribe", lambda *args: "[en] hi")
    conn = Connection()
    asyncio.run(relay.page_turn(conn, {}, Voice(), Brain(), []))
    assert len([f for f in conn.sent if f["type"] == "audio"]) == 1
