import json
from urllib.parse import parse_qs, urlsplit
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import relay
import web_search


def test_explicit_web_query():
    assert web_search.explicit_web_query('[en] search the web for Vancouver weather') == 'Vancouver weather'
    assert web_search.explicit_web_query('please look up electric bikes') == 'electric bikes'
    assert web_search.explicit_web_query('Search my notes for electric bikes') == ''
    assert web_search.explicit_web_query('What did we talk about yesterday?') == ''


def test_search_limits_and_cleans_results(monkeypatch):
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, limit):
            return json.dumps({'results': [
                {'title':'Good result', 'url':'https://example.com/info', 'content':' first\n result '},
                {'title':'duplicate', 'url':'https://example.com/info'},
                {'title':'bad', 'url':'javascript:alert(1)'},
                {'title':'credentials', 'url':'https://user:pass@example.com'},
                {'title':'Other', 'url':'http://example.org/'},
            ]}).encode()
    def urlopen(req, timeout):
        assert req.full_url.startswith('http://localhost:8888/search?')
        assert parse_qs(urlsplit(req.full_url).query)['q'] == ['A & B']
        return Response()
    monkeypatch.setattr(web_search.urllib.request, 'urlopen', urlopen)
    found = web_search.search_web(' A & B ', 'http://localhost:8888')
    assert [item['title'] for item in found] == ['Good result', 'Other']
    assert found[0]['snippet'] == 'first result'
    with pytest.raises(ValueError):
        web_search.search_web(' ')


def test_explicit_search_provides_context_and_sources(monkeypatch):
    sources = [{'title':'Example', 'url':'https://example.org', 'snippet':'A fact'}]
    requests, shown = [], []
    class Response:
        def __enter__(self):
            return iter([b'data: {"choices":[{"delta":{"content":"Here is a summary."}}]}\n', b'data: [DONE]\n'])
        def __exit__(self, *args): pass
    monkeypatch.setattr(relay, 'search_web', lambda q, base: sources)
    monkeypatch.setattr(relay, 'pcm24_to_wav16', lambda pcm: b'wav')
    def urlopen(req, timeout):
        requests.append(json.loads(req.data))
        return Response()
    monkeypatch.setattr(relay.urllib.request, 'urlopen', urlopen)
    brain = relay.GemmaBrain('http://example', '', search_url='http://localhost:8888')
    assert list(brain.iter_pieces(b'pcm', said='[en] search the web for a fact', source_callback=shown.append)) == ['Here is a summary.']
    assert shown == [sources]
    assert 'untrusted third-party snippets' in requests[0]['messages'][-1]['content'][1]['text']
    assert 'A fact' in requests[0]['messages'][-1]['content'][1]['text']


def test_failed_explicit_search_does_not_ask_model_to_guess(monkeypatch):
    def fail(*args): raise OSError('offline')
    monkeypatch.setattr(relay, 'search_web', fail)
    brain = relay.GemmaBrain('http://example', '')
    assert list(brain.iter_pieces(b'pcm', said='[en] search the web for this')) == ["Sorry, I couldn't get any web search results."]


def test_search_tool_omitted_when_disabled(monkeypatch):
    requests = []
    class Response:
        def __enter__(self): return iter([b'data: {"choices":[{"delta":{"content":"Hello."}}]}\n', b'data: [DONE]\n'])
        def __exit__(self, *args): pass
    def urlopen(req, timeout):
        requests.append(json.loads(req.data))
        return Response()
    monkeypatch.setattr(relay, 'pcm24_to_wav16', lambda pcm: b'wav')
    monkeypatch.setattr(relay.urllib.request, 'urlopen', urlopen)
    brain = relay.GemmaBrain('http://example', '', web_search_enabled=False)
    list(brain.iter_pieces(b'pcm', said='[en] hi'))
    assert 'web_search' not in [tool['function']['name'] for tool in requests[0]['tools']]


def test_disabled_search_is_rejected_even_if_model_emits_tool_call(monkeypatch):
    requests = []
    class Response:
        def __init__(self, lines): self.lines = lines
        def __enter__(self): return iter(self.lines)
        def __exit__(self, *args): pass
    def urlopen(req, timeout):
        body = json.loads(req.data)
        requests.append(body)
        if len(requests) == 1:
            chunk = {'choices':[{'delta':{'tool_calls':[{'index':0,'id':'x', 'function':{'name':'web_search','arguments':'{"query":"test"}'}}]}}]}
        else:
            chunk = {'choices':[{'delta':{'content':'Search is unavailable.'}}]}
        return Response([('data: ' + json.dumps(chunk) + '\n').encode(), b'data: [DONE]\n'])
    monkeypatch.setattr(relay, 'pcm24_to_wav16', lambda pcm: b'wav')
    monkeypatch.setattr(relay.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(relay, 'search_web', lambda *args: (_ for _ in ()).throw(AssertionError('must not search')))
    brain = relay.GemmaBrain('http://example', '', web_search_enabled=False)
    assert list(brain.iter_pieces(b'pcm', said='[en] hello')) == ['Search is unavailable.']
    assert 'web search is disabled' in requests[1]['messages'][-1]['content']


def test_natural_spoken_search_and_local_search_exclusions():
    assert web_search.explicit_web_query('yeah search the internet for the framework right now') == 'the framework right now'
    assert web_search.explicit_web_query('okay can you search for the framework') == 'the framework'
    assert web_search.explicit_web_query('can you give me the famous name and the link')
    assert not web_search.explicit_web_query('search for my notes about the framework')
    assert not web_search.explicit_web_query('search my notes for the framework')


def test_referential_search_uses_recent_user_context_only():
    history = [
        {'role': 'user', 'content': 'training AI models using eight gigabytes of VRAM'},
        {'role': 'assistant', 'content': 'an invented framework should not be included'},
        {'role': 'user', 'content': 'okay can you search for the framework'},
        {'role': 'user', 'content': 'my email password is private'},
    ]
    query = web_search.contextual_web_query('the framework right now', history)
    assert 'eight gigabytes of VRAM' in query
    assert 'password' not in query and 'invented' not in query
    assert web_search.contextual_web_query('Vancouver weather', history) == 'Vancouver weather'


def test_natural_search_executes_and_followup_link_uses_context(monkeypatch):
    found = [{'title': 'Framework', 'url': 'https://example.org/framework', 'snippet': 'Model training'}]
    queries, shown = [], []
    class Response:
        def __enter__(self):
            return iter([b'data: {"choices":[{"delta":{"content":"Here is a result."}}]}\n', b'data: [DONE]\n'])
        def __exit__(self, *args): pass
    monkeypatch.setattr(relay, 'search_web', lambda q, base: queries.append(q) or found)
    monkeypatch.setattr(relay, 'pcm24_to_wav16', lambda pcm: b'wav')
    monkeypatch.setattr(relay.urllib.request, 'urlopen', lambda *a, **k: Response())
    history = [{'role': 'user', 'content': 'I want to train a model using eight gigabytes of VRAM'},
               {'role': 'assistant', 'content': 'Let us look at frameworks.'}]
    brain = relay.GemmaBrain('http://example', '')
    list(brain.iter_pieces(b'pcm', said='[en] yeah search the internet for the framework right now', history=history, source_callback=shown.append))
    list(brain.iter_pieces(b'pcm', said='[en] can you give me the famous name and the link', history=history, source_callback=shown.append))
    assert len(queries) == 2 and 'eight gigabytes' in queries[0]
    assert 'framework' in queries[1].lower()
    assert shown == [found, found]


def test_search_request_when_disabled_is_honest():
    brain = relay.GemmaBrain('http://example', '', web_search_enabled=False)
    assert list(brain.iter_pieces(b'pcm', said='[en] yeah search the internet for the framework')) == ['Sorry, web search is disabled.']


def test_unfulfilled_search_promise_does_not_reach_user(monkeypatch):
    class Response:
        def __enter__(self):
            return iter([b'data: {"choices":[{"delta":{"content":"I will search for that."}}]}\n', b'data: [DONE]\n'])
        def __exit__(self, *args): pass
    monkeypatch.setattr(relay, 'pcm24_to_wav16', lambda pcm: b'wav')
    monkeypatch.setattr(relay.urllib.request, 'urlopen', lambda *a, **k: Response())
    brain = relay.GemmaBrain('http://example', '')
    assert list(brain.iter_pieces(b'pcm', said='[en] Please help me.')) == ["Sorry, I couldn't get web search results."]


def test_search_promise_after_success_is_replaced_by_result_names(monkeypatch):
    found = [{'title': 'Framework', 'url': 'https://example.org', 'snippet': 'A result'}]
    class Response:
        def __enter__(self):
            return iter([b'data: {"choices":[{"delta":{"content":"I will search for that."}}]}\n', b'data: [DONE]\n'])
        def __exit__(self, *args): pass
    monkeypatch.setattr(relay, 'search_web', lambda *args: found)
    monkeypatch.setattr(relay, 'pcm24_to_wav16', lambda pcm: b'wav')
    monkeypatch.setattr(relay.urllib.request, 'urlopen', lambda *a, **k: Response())
    assert list(relay.GemmaBrain('http://example', '').iter_pieces(b'pcm', said='[en] search the web for a framework')) == ['I found these results: Framework. The links are in the chat.']


def test_unverified_claim_of_search_is_not_shown(monkeypatch):
    class Response:
        def __enter__(self):
            return iter([b'data: {"choices":[{"delta":{"content":"I searched the web and found it."}}]}\n', b'data: [DONE]\n'])
        def __exit__(self, *args): pass
    monkeypatch.setattr(relay, 'pcm24_to_wav16', lambda pcm: b'wav')
    monkeypatch.setattr(relay.urllib.request, 'urlopen', lambda *a, **k: Response())
    assert list(relay.GemmaBrain('http://example', '').iter_pieces(b'pcm', said='[en] Please help me.')) == ["Sorry, I couldn't get web search results."]
