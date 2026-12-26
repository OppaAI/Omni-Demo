import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import mcp_bridge
import relay


def test_email_intent_requires_read_request():
    assert mcp_bridge.email_requested('Please check my email')
    assert mcp_bridge.email_requested('What is in my inbox?')
    assert mcp_bridge.email_requested('未読メールを確認して')
    assert not mcp_bridge.email_requested('Write an email for my new job')
    assert not mcp_bridge.email_requested('What is my email address?')
    assert not mcp_bridge.email_requested('Draft an email and check the weather')
    assert not mcp_bridge.email_requested('Find my favorite restaurant')


def test_bridge_limits_tool_and_defaults_to_headers(monkeypatch):
    calls = []
    def run(cmd, **kwargs):
        calls.extend(json.loads(line) for line in kwargs['input'].splitlines())
        request = calls[-1]
        return SimpleNamespace(returncode=0, stdout=json.dumps({
            'jsonrpc':'2.0', 'id':2, 'result':{'structuredContent':{'ok':True,'messages':[]}}})+'\n', stderr='')
    monkeypatch.setattr(mcp_bridge.subprocess, 'run', run)
    bridge = mcp_bridge.ReadOnlyEmailMCP('/fake/python')
    assert bridge.read_email({'query':'meeting'})['ok']
    call = next(item for item in calls if item.get('method') == 'tools/call')
    args = call['params']['arguments']
    assert args['list_only'] is True and args['max_results'] == 5
    assert call['params']['name'] == 'read_email'
    before = len(calls)
    assert not bridge.read_email({'command':'delete'})['ok']
    assert not bridge.read_email({'max_results':100})['ok']
    assert len(calls) == before
    bridge.read_email({'message_id':'abc', 'list_only':False})
    call = next(item for item in calls[before:] if item.get('method') == 'tools/call')
    assert call['params']['arguments']['list_only'] is False


def test_bridge_fails_closed_and_does_not_return_stderr(monkeypatch):
    monkeypatch.setattr(mcp_bridge.subprocess, 'run', lambda *a, **k:
                        SimpleNamespace(returncode=1, stdout='', stderr='secret'))
    result = mcp_bridge.ReadOnlyEmailMCP('/fake/python').read_email({})
    assert result['ok'] is False
    assert 'secret' not in str(result)


def test_email_tool_result_is_untrusted_and_network_tools_are_blocked(monkeypatch):
    requests = []
    class Bridge:
        def __init__(self): self.calls = []
        def read_email(self, args):
            self.calls.append(args)
            return {'ok':True, 'messages':[{'subject':'Meeting'}]}
    class Response:
        def __init__(self, chunk): self.chunk = chunk
        def __enter__(self): return iter([('data: ' + json.dumps(self.chunk) + '\n').encode(), b'data: [DONE]\n'])
        def __exit__(self, *args): pass
    def urlopen(req, timeout):
        requests.append(json.loads(req.data))
        if len(requests) == 1:
            chunk = {'choices':[{'delta':{'tool_calls':[{'index':0,'id':'mail', 'function':{'name':'read_email','arguments':'{}'}}, {'index':1,'id':'web', 'function':{'name':'web_search','arguments':'{"query":"private email"}'}}]}}]}
        else:
            chunk = {'choices':[{'delta':{'content':'You have a meeting message.'}}]}
        return Response(chunk)
    monkeypatch.setattr(relay, 'pcm24_to_wav16', lambda pcm: b'wav')
    monkeypatch.setattr(relay.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(relay, 'search_web', lambda *args: (_ for _ in ()).throw(AssertionError('web must be blocked')))
    bridge = Bridge()
    history = []
    brain = relay.GemmaBrain('http://example', '', email_bridge=bridge)
    assert list(brain.iter_pieces(b'pcm', said='[en] check my email', history=history)) == ['You have a meeting message.']
    assert len(bridge.calls) == 1
    names = [t['function']['name'] for t in requests[0]['tools']]
    assert 'read_email' in names and 'web_search' not in names and 'get_weather' not in names
    assert 'external search is disabled' in requests[1]['messages'][-1]['content']
    assert history[-1]['content'] == '[Email response omitted for privacy.]'


def test_email_failure_is_reported_without_guessing(monkeypatch):
    class Bridge:
        def read_email(self, args): return {'ok':False, 'error':'unavailable'}
    class Response:
        def __init__(self, chunk): self.chunk = chunk
        def __enter__(self): return iter([('data: ' + json.dumps(self.chunk) + '\n').encode(), b'data: [DONE]\n'])
        def __exit__(self, *args): pass
    calls = []
    def urlopen(req, timeout):
        calls.append(json.loads(req.data))
        chunk = ({'choices':[{'delta':{'tool_calls':[{'index':0,'id':'m','function':{'name':'read_email','arguments':'{}'}}]}}]}
                 if len(calls)==1 else {'choices':[{'delta':{'content':'Your inbox is empty.'}}]})
        return Response(chunk)
    monkeypatch.setattr(relay, 'pcm24_to_wav16', lambda pcm: b'wav')
    monkeypatch.setattr(relay.urllib.request, 'urlopen', urlopen)
    result = list(relay.GemmaBrain('http://example', '', email_bridge=Bridge()).iter_pieces(b'pcm', said='[en] check my email'))
    assert result == ["Sorry, I couldn't access your email. Please check the email connection."]


def test_local_mcp_stdio_is_self_contained():
    bridge = mcp_bridge.ReadOnlyEmailMCP(sys.executable, settings={
        'IMAP_HOST':'', 'IMAP_USERNAME':'', 'IMAP_PASSWORD':''}, timeout=10)
    assert bridge.list_tools() == ['read_email']
    result = bridge.read_email({'query':'fixture'})
    assert result['ok'] is False
    assert 'Configure IMAP' in result['error']
