"""Small stdio MCP client for this demo's local, read-only IMAP server."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

SERVER = Path(__file__).resolve().with_name('mcp_email_server.py')


def mentions_email(text: str) -> bool:
    return bool(re.search(r'\b(?:e[ -]?mails?|inbox|mailbox)\b|メール|受信箱', text or '', re.I))


def email_requested(text: str) -> bool:
    """Require a request to inspect mail, not just a request to draft it."""
    if not mentions_email(text):
        return False
    return bool(re.search(r'\b(?:read|check|show|search|find|list|summari[sz]e|open|review)\b.{0,40}'
                          r'\b(?:e[ -]?mails?|inbox|mailbox)\b'
                          r'|\b(?:any|what|do i have)\b.{0,30}\b(?:unread|new|received)\s+(?:e[ -]?mails?|messages?)\b'
                          r'|\bwhat(?:\'s| is) in (?:my |the )?(?:inbox|mailbox)\b'
                          r'|(?:メール|受信箱).{0,30}(?:読ん|読み|確認|調べ|検索|見せ|見て|新着|未読)'
                          r'|(?:読ん|読み|確認|調べ|検索|見せ|見て|新着|未読).{0,30}(?:メール|受信箱)', text, re.I))


class ReadOnlyEmailMCP:
    def __init__(self, python: str = sys.executable, settings: dict | None = None, timeout: int = 45):
        self.python = str(Path(python).expanduser())
        self.settings = settings or {}
        self.timeout = timeout

    def _request(self, method: str, params: dict | None = None):
        # Use MCP's standard newline-delimited JSON-RPC stdio transport. The
        # server receives mailbox settings only in its private process env.
        messages = [
            {"jsonrpc":"2.0", "id":1, "method":"initialize", "params":{
                "protocolVersion":"2025-03-26", "capabilities":{}, "clientInfo":{"name":"omni-demo","version":"1"}}},
            {"jsonrpc":"2.0", "method":"notifications/initialized", "params":{}},
            {"jsonrpc":"2.0", "id":2, "method":method, "params":params or {}},
        ]
        env = os.environ.copy()
        env.update({f"OMNI_MCP_{key}": str(value) for key, value in self.settings.items() if value is not None})
        try:
            proc = subprocess.run([self.python, str(SERVER)], input=''.join(json.dumps(m) + '\n' for m in messages),
                                  capture_output=True, text=True, timeout=self.timeout, check=False, env=env)
            if proc.returncode != 0:
                return None
            replies = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
            response = next((item for item in replies if item.get('id') == 2), None)
            return response.get('result') if response and 'error' not in response else None
        except (OSError, subprocess.TimeoutExpired, ValueError):
            return None

    def list_tools(self) -> list[str]:
        result = self._request('tools/list') or {}
        return [tool.get('name') for tool in result.get('tools', []) if tool.get('name') == 'read_email']

    def read_email(self, arguments: dict) -> dict:
        if not isinstance(arguments, dict):
            return {'ok':False, 'error':'Invalid email arguments.'}
        allowed = {'message_id', 'folder', 'query', 'unread', 'list_only', 'max_results'}
        if set(arguments) - allowed:
            return {'ok':False, 'error':'Unsupported email argument.'}
        args = {}
        for key in ('message_id', 'folder', 'query'):
            if key in arguments:
                if not isinstance(arguments[key], str) or len(arguments[key]) > 300:
                    return {'ok':False, 'error':f'Invalid {key}.'}
                args[key] = arguments[key]
        for key in ('unread', 'list_only'):
            if key in arguments:
                if not isinstance(arguments[key], bool):
                    return {'ok':False, 'error':f'Invalid {key}.'}
                args[key] = arguments[key]
        count = arguments.get('max_results', 5)
        if type(count) is not int or not 1 <= count <= 10:
            return {'ok':False, 'error':'max_results must be between 1 and 10.'}
        args['max_results'] = count
        if not args.get('message_id'):
            args['list_only'] = True
        result = self._request('tools/call', {'name':'read_email', 'arguments':args})
        if not isinstance(result, dict):
            return {'ok':False, 'error':'Email MCP service is unavailable; check its configuration.'}
        content = result.get('structuredContent') or result.get('structured_content')
        if content is None:
            for block in result.get('content', []):
                if block.get('type') == 'text':
                    try:
                        content = json.loads(block['text'])
                    except (ValueError, TypeError):
                        pass
        if not isinstance(content, dict):
            return {'ok':False, 'error':'Email provider could not complete the request; check its configuration.'}
        if result.get('isError') and content.get('ok') is not False:
            return {'ok':False, 'error':'Email provider could not complete the request; check its configuration.'}
        if len(json.dumps(content, ensure_ascii=False)) > 16000:
            return {'ok':False, 'error':'Email response is too large; narrow the request.'}
        return content
