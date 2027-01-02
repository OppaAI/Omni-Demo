import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import relay


def test_partial_transcript_is_not_used_as_an_instruction(monkeypatch):
    import base64

    async def run():
        class Connection:
            def __init__(self):
                self.incoming = asyncio.Queue()
                self.sent = []
                self.preview = asyncio.Event()
            async def recv(self):
                return await self.incoming.get()
            async def send(self, text):
                frame = json.loads(text)
                self.sent.append(frame)
                if frame['type'] == 'heard_partial':
                    self.preview.set()

        worker = object.__new__(relay.OmniRiceWorker)
        worker.try_transcribe_preview = lambda pcm, language: '[en] send it'
        seen = []
        class Brain:
            def iter_pieces(self, pcm, **kwargs):
                seen.append(kwargs['said'])
                yield 'Okay.'
        brain = Brain()
        brain.worker = worker
        class TTS:
            def speak(self, text): return b''

        monkeypatch.setattr(relay, 'transcribe', lambda *args: '[en] do not send it')
        conn = Connection()
        task = asyncio.create_task(relay.page_turn(conn, {}, TTS(), brain, []))
        await conn.incoming.put(json.dumps({'type': 'audio_chunk', 'data': base64.b64encode(b'\0' * (4 * relay.MIC_RATE)).decode()}))
        await asyncio.wait_for(conn.preview.wait(), 2)
        assert not seen
        await conn.incoming.put(json.dumps({'type': 'end_turn'}))
        await asyncio.wait_for(task, 2)
        assert seen == ['[en] do not send it']
        assert [f['text'] for f in conn.sent if f['type'] == 'heard_partial'] == ['send it']
        assert [f['text'] for f in conn.sent if f['type'] == 'heard'] == ['do not send it']

    asyncio.run(run())


def test_preview_skips_busy_worker():
    import threading
    worker = object.__new__(relay.OmniRiceWorker)
    worker.lock = threading.RLock()
    acquired = threading.Event()
    release = threading.Event()
    def hold_lock():
        with worker.lock:
            acquired.set()
            release.wait(2)
    thread = threading.Thread(target=hold_lock)
    thread.start()
    assert acquired.wait(2)
    try:
        assert worker.try_transcribe_preview(b'00', 'en') == ''
    finally:
        release.set()
        thread.join()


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
    class Worker:
        failed = False

        def transcribe(self, wav, language):
            assert wav == b'wav'
            if self.failed:
                raise RuntimeError('model load failed')
            return '[0] <|ja|><|NEUTRAL|>東京'

    worker = Worker()
    monkeypatch.setattr(relay, 'pcm24_to_wav16', lambda pcm: b'wav')
    assert relay.transcribe(b'pcm', 'auto', worker) == '[ja] 東京'
    assert relay.transcribe(b'pcm', 'en', worker) == '[en] 東京'
    worker.failed = True
    assert relay.transcribe(b'pcm', 'auto', worker) == ''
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
        worker = None
        def iter_pieces(self, *args, **kwargs):
            yield '[calm, gentle]'

    class TTS:
        def speak(self, text):
            raise RuntimeError('offline')

    monkeypatch.setattr(relay, 'transcribe', lambda pcm, language, worker: '[en] hello')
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
    class Worker:
        def speak(self, text, voice):
            payloads.append({'input': text, 'voice': voice})
            return b'wav'

    voice = relay.IrodoriTTS(Worker(), 'bundled')
    voice.speak('😊: [bright, cheerful] Hello, how are you?')
    assert payloads[0]['input'] == 'Hello, how are you?'


def test_greeting_is_english_and_sent_before_audio(monkeypatch):
    monkeypatch.setattr(relay, 'next_greeting', lambda: '😊: Hello!')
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
        worker = None
        def iter_pieces(self, *args, **kwargs): yield "Hello there. [calm, gentle]"
    class Voice:
        def speak(self, text): return b"" if text.startswith("[") else b"wav"
    monkeypatch.setattr(relay, "transcribe", lambda *args: "[en] hi")
    conn = Connection()
    asyncio.run(relay.page_turn(conn, {}, Voice(), Brain(), []))
    assert len([f for f in conn.sent if f["type"] == "audio"]) == 1


def test_user_profile_is_optional_and_reads_configured_path(tmp_path):
    profile = tmp_path / 'USER.md'
    assert relay.load_user_profile({'USER_FILE': str(profile)}) == ''
    profile.write_text('# User\nPreferred address: Oppa.\n', encoding='utf-8')
    assert relay.load_user_profile({'USER_FILE': str(profile)}) == '# User\nPreferred address: Oppa.'


def test_clock_questions_are_grounded_and_use_configured_timezone(monkeypatch):
    seen = []
    def fake_clock(name, args, **kwargs):
        seen.append((name, kwargs.get('timezone_name')))
        return '2026-12-25T18:00:00-08:00'
    monkeypatch.setattr(relay, 'run_tool', fake_clock)
    monkeypatch.setattr(relay, 'pcm24_to_wav16', lambda _: (_ for _ in ()).throw(AssertionError('unnecessary model call')))
    brain = relay.GemmaBrain('http://example', '', timezone_name='America/Vancouver')
    history = []
    result = list(brain.iter_pieces(b'pcm', said='[en] do you know what day is it today', history=history))
    assert result == ['😊: Today is Friday, December 25, 2026.']
    assert seen == [('check_time', 'America/Vancouver')]
    assert history[-1]['content'] == result[0]
    assert '金曜日' in relay.clock_answer('2026-12-25T18:00:00-08:00', 'date', True)


def test_clock_routing_does_not_capture_unrelated_questions():
    assert relay.clock_question('[en] what day is it today') == 'date'
    assert relay.clock_question('[en] what time is it') == 'time'
    assert relay.clock_question('[ja] 今日何曜日ですか') == 'date'
    assert relay.clock_question('[en] what day is the party') == ''
    assert relay.clock_question('[en] how was your day') == ''
    assert relay.clock_question('[en] what day is it and what is the weather') == ''


def test_clock_tool_reports_dst_in_vancouver():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    result = relay.run_tool('check_time', {}, timezone_name='America/Vancouver')
    actual = datetime.fromisoformat(result)
    assert actual.utcoffset() == actual.astimezone(ZoneInfo('America/Vancouver')).utcoffset()


def test_irodori_removes_emoji_separator_from_japanese(monkeypatch):
    payloads = []
    class Worker:
        def speak(self, text, voice):
            payloads.append({'input': text, 'voice': voice})
            return b'wav'

    relay.IrodoriTTS(Worker(), 'bundled').speak('😊: [calm, gentle] そう言ってくれるの、すごく嬉しい。')
    assert payloads[0]['voice'] == 'bundled'
    assert payloads[0]['input'] == '[calm, gentle] そう言ってくれるの、すごく嬉しい。'


def test_speech_language_can_be_selected_per_turn(monkeypatch):
    import base64
    class Connection:
        def __init__(self, lang):
            self.frames = iter([json.dumps({'type':'audio_chunk', 'language':lang, 'data':base64.b64encode(b'00').decode()}), json.dumps({'type':'end_turn'})])
            self.sent = []
        async def recv(self): return next(self.frames)
        async def send(self, data): self.sent.append(json.loads(data))
    class Brain:
        worker = None
        def iter_pieces(self, *args, **kwargs): yield 'Hello.'
    class TTS:
        def speak(self, text): return b'wav'
    languages = []
    def transcribe(pcm, language, worker):
        languages.append(language)
        return '[en] hello'
    monkeypatch.setattr(relay, 'transcribe', transcribe)
    for selected in ('en', 'ja', 'auto', 'invalid'):
        asyncio.run(relay.page_turn(Connection(selected), {'ASR_LANGUAGE':'en'}, TTS(), Brain(), []))
    assert languages == ['en', 'ja', 'auto', 'en']


def test_goodbye_wave_module_is_served():
    from types import SimpleNamespace
    response = relay.serve_static(None, SimpleNamespace(path='/goodbye-wave.mjs'), {})
    assert response.status_code == 200
    assert b'export function isGoodbye' in response.body
    assert response.headers['Content-Type'].startswith('text/javascript')


def test_spoken_camera_frame_uses_transcript_and_does_not_retain_image(monkeypatch):
    import base64
    requests = []

    class Response:
        def __enter__(self):
            return iter([b'data: {"choices":[{"delta":{"content":"A cup."}}]}\n', b'data: [DONE]\n'])
        def __exit__(self, *args):
            pass

    def urlopen(request, timeout):
        requests.append(json.loads(request.data))
        return Response()

    monkeypatch.setattr(relay.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(relay, 'pcm24_to_wav16', lambda _: b'wav')
    history = []
    image = base64.b64encode(b'\xff\xd8test').decode()
    brain = relay.GemmaBrain('http://example', '')
    list(brain.iter_pieces(b'pcm', said='[en] What is this?', history=history, image_data=image))
    content = requests[0]['messages'][-1]['content']
    assert content[0]['type'] == 'image_url'
    assert 'What is this?' in content[1]['text']
    assert history[0]['content'] == 'What is this?'


def test_live_frame_is_attached_to_spoken_turn(monkeypatch):
    import base64
    frames = [
        {'type': 'audio_chunk', 'data': base64.b64encode(b'pcm0').decode()},
        {'type': 'end_turn', 'image': base64.b64encode(b'\xff\xd8test').decode()},
    ]
    class Connection:
        def __init__(self): self.sent = []
        async def recv(self): return json.dumps(frames.pop(0))
        async def send(self, message): self.sent.append(json.loads(message))
    class Brain:
        worker = None
        def iter_pieces(self, pcm, **kwargs):
            assert pcm == b'pcm0'
            assert kwargs['said'] == '[en] What is this?'
            assert kwargs['image_data'] == base64.b64encode(b'\xff\xd8test').decode()
            yield 'A cup.'
    class TTS:
        def speak(self, sentence): return b'wav'
    monkeypatch.setattr(relay, 'transcribe', lambda *args: '[en] What is this?')
    conn = Connection()
    asyncio.run(relay.page_turn(conn, {}, TTS(), Brain(), []))
    assert any(frame.get('text') == 'What is this?' for frame in conn.sent)


def test_proactive_prompt_uses_current_frame_without_retaining_it(monkeypatch):
    import base64
    requests = []
    class Response:
        def __enter__(self):
            return iter([b'data: {"choices":[{"delta":{"content":"How is it going?"}}]}\n', b'data: [DONE]\n'])
        def __exit__(self, *args): pass
    def urlopen(request, timeout):
        requests.append(json.loads(request.data))
        return Response()
    monkeypatch.setattr(relay.urllib.request, 'urlopen', urlopen)
    brain = relay.GemmaBrain('http://example', '')
    history = []
    image = base64.b64encode(b'\xff\xd8test').decode()
    list(brain.iter_pieces(b'', said='[en]', history=history, image_data=image, proactive=True))
    content = requests[0]['messages'][-1]['content']
    assert content[0]['type'] == 'image_url'
    assert 'quiet pause' in content[1]['text']
    assert 'intentionally shared a camera snapshot' not in content[1]['text']
    assert isinstance(history[0]['content'], str)
    assert image not in json.dumps(history)


def test_proactive_text_only_prompt_omits_audio_and_camera(monkeypatch):
    requests = []
    class Response:
        def __enter__(self):
            return iter([b'data: {"choices":[{"delta":{"content":"Hello."}}]}\n', b'data: [DONE]\n'])
        def __exit__(self, *args): pass
    def urlopen(request, timeout):
        requests.append(json.loads(request.data))
        return Response()
    monkeypatch.setattr(relay.urllib.request, 'urlopen', urlopen)
    list(relay.GemmaBrain('http://example', '').iter_pieces(b'', said='[en]', history=[], proactive=True))
    content = requests[0]['messages'][-1]['content']
    assert [part['type'] for part in content] == ['text']
    assert 'No current camera frame' in content[0]['text']


def test_proactive_turn_does_not_transcribe_or_store_memory(monkeypatch):
    class Connection:
        async def recv(self): return json.dumps({'type': 'proactive_turn', 'language': 'en'})
        async def send(self, text): sent.append(json.loads(text))
    class Brain:
        memory = object()
        def iter_pieces(self, pcm, **kwargs):
            assert not pcm and kwargs['proactive'] is True
            assert kwargs['image_data'] is None
            yield 'How is it going?'
    class Voice:
        def speak(self, text): return b'wav'
    def no_transcribe(*args): raise AssertionError('Unexpected transcription')
    monkeypatch.setattr(relay, 'transcribe', no_transcribe)
    sent = []
    asyncio.run(relay.page_turn(Connection(), {}, Voice(), Brain(), []))
    assert any(frame['type'] == 'audio' for frame in sent)
    assert not any(frame['type'] == 'heard' for frame in sent)


def test_typed_turn_bypasses_asr_and_preserves_camera(monkeypatch):
    import base64
    image = base64.b64encode(b'\xff\xd8test').decode()
    class Connection:
        def __init__(self): self.sent = []
        async def recv(self): return json.dumps({'type': 'text_turn', 'text': '  What is this?  ', 'image': image})
        async def send(self, message): self.sent.append(json.loads(message))
    class Brain:
        def iter_pieces(self, pcm, **kwargs):
            assert pcm == b'' and kwargs['said'] == '[en] What is this?'
            assert kwargs['text_input'] is True and kwargs['image_data'] == image
            yield 'A cup.'
    class Voice:
        def speak(self, sentence): return b'wav'
    def no_asr(*args): raise AssertionError('typed turn must not call ASR')
    monkeypatch.setattr(relay, 'transcribe', no_asr)
    conn = Connection()
    asyncio.run(relay.page_turn(conn, {}, Voice(), Brain(), []))
    assert any(item['type'] == 'audio' for item in conn.sent)
    assert not any(item['type'] == 'heard' for item in conn.sent)


def test_typed_model_request_has_no_audio_and_keeps_text_history(monkeypatch):
    requests = []
    class Response:
        def __enter__(self):
            return iter([b'data: {"choices":[{"delta":{"content":"Hello."}}]}\n', b'data: [DONE]\n'])
        def __exit__(self, *args): pass
    def urlopen(request, timeout):
        requests.append(json.loads(request.data))
        return Response()
    monkeypatch.setattr(relay.urllib.request, 'urlopen', urlopen)
    history = []
    brain = relay.GemmaBrain('http://example', '')
    list(brain.iter_pieces(b'', said='[en] Hello Aiko', history=history, text_input=True))
    content = requests[0]['messages'][-1]['content']
    assert [part['type'] for part in content] == ['text']
    assert 'Hello Aiko' in content[0]['text'] and 'transcript' not in content[0]['text']
    assert history[0]['content'] == 'Hello Aiko'


def test_typed_camera_turn_does_not_retain_image(monkeypatch):
    import base64
    requests = []
    class Response:
        def __enter__(self):
            return iter([b'data: {"choices":[{"delta":{"content":"A cup."}}]}\n', b'data: [DONE]\n'])
        def __exit__(self, *args): pass
    def urlopen(request, timeout):
        requests.append(json.loads(request.data)); return Response()
    monkeypatch.setattr(relay.urllib.request, 'urlopen', urlopen)
    history = []
    image = base64.b64encode(b'\xff\xd8test').decode()
    list(relay.GemmaBrain('http://example', '').iter_pieces(b'', said='[en] What is this?', history=history, image_data=image, text_input=True))
    content = requests[0]['messages'][-1]['content']
    assert content[0]['type'] == 'image_url' and 'What is this?' in content[1]['text']
    assert image not in json.dumps(history) and history[0]['content'] == 'What is this?'


def test_invalid_typed_message_is_rejected():
    class Connection:
        def __init__(self, text): self.text, self.sent = text, []
        async def recv(self): return json.dumps({'type': 'text_turn', 'text': self.text})
        async def send(self, message): self.sent.append(json.loads(message))
    for text in (' ', 'x' * 2001, None):
        conn = Connection(text)
        asyncio.run(relay.page_turn(conn, {}, None, None, []))
        assert '1–2000' in conn.sent[0]['text']


def test_typed_turn_interrupts_running_voice_turn(monkeypatch):
    class Connection:
        def __init__(self): self.frames, self.sent = asyncio.Queue(), []
        def __aiter__(self): return self
        async def __anext__(self):
            frame = await self.frames.get()
            if frame is None: raise StopAsyncIteration
            return json.dumps(frame)
        async def send(self, text): self.sent.append(json.loads(text))
    async def fake_turn(conn, config, tts, brain, history):
        frame = json.loads(await conn.recv())
        if frame['type'] == 'audio_chunk': await asyncio.sleep(10)
        else: await conn.send(json.dumps({'type': 'transcript_done', 'text': frame['text']}))
    monkeypatch.setattr(relay, 'page_turn', fake_turn)
    async def run():
        conn = Connection()
        task = asyncio.create_task(relay.realtime_handler(conn, {}, None, None))
        for frame in ({'type':'start_turn', 'turn_id':1}, {'type':'audio_chunk', 'turn_id':1},
                      {'type':'text_turn', 'turn_id':2, 'text':'Hello'}):
            await conn.frames.put(frame); await asyncio.sleep(0.01)
        await asyncio.sleep(0.03); await conn.frames.put(None); await task
        assert conn.sent == [{'type':'transcript_done', 'text':'Hello', 'turn_id':2}]
    asyncio.run(run())


def test_irodori_removes_slow_tags_without_changing_japanese_voice(monkeypatch):
    payloads = []
    class Worker:
        def speak(self, text, voice):
            payloads.append({'input': text, 'voice': voice})
            return b'wav'

    voice = relay.IrodoriTTS(Worker(), 'bundled')
    voice.speak('[calm, gentle] <SLOW>こんにちは</slow>、<soft>元気ですか？</soft>')
    assert payloads[0]['voice'] == 'bundled'
    assert payloads[0]['input'] == '[calm, gentle] こんにちは、元気ですか？'


def test_japanese_speech_removes_all_angle_tags_and_preserves_words(monkeypatch):
    payloads = []
    class Worker:
        def speak(self, text, voice):
            payloads.append({'input': text, 'voice': voice})
            return b'wav'

    voice = relay.IrodoriTTS(Worker(), 'bundled')
    voice.speak('[calm, gentle] <fast><emphasis>大丈夫</emphasis></fast>、<custom style="x">元気？</custom>')
    assert payloads[0]['input'] == '[calm, gentle] 大丈夫、元気？'
    assert payloads[0]['voice'] == 'bundled'
    assert voice.speak('<custom></custom>') == b''
    assert relay.display_reply('<custom>大丈夫</custom>') == '大丈夫'
