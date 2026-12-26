"""Local read-only IMAP MCP server over stdio (newline-delimited JSON-RPC)."""
import email
from email.header import decode_header, make_header
import imaplib
import json
import os
import re
import sys

PROTOCOL = '2025-03-26'
TOOL = {
    'name':'read_email',
    'description':'Read mailbox headers or a specific message body. This tool is read-only.',
    'inputSchema':{'type':'object','properties':{
        'message_id':{'type':'string','description':'UID returned by a previous list'},
        'folder':{'type':'string','description':'Mailbox folder; defaults to INBOX'},
        'query':{'type':'string','description':'Case-insensitive search over sender, subject, and snippet'},
        'unread':{'type':'boolean'}, 'list_only':{'type':'boolean'},
        'max_results':{'type':'integer','minimum':1,'maximum':10}},'additionalProperties':False}
}


def header(value):
    try:
        return str(make_header(decode_header(value or '')))
    except Exception:
        return value or ''


def read_mail(args):
    host = os.environ.get('OMNI_MCP_IMAP_HOST', '')
    username = os.environ.get('OMNI_MCP_IMAP_USERNAME', '')
    password = os.environ.get('OMNI_MCP_IMAP_PASSWORD', '')
    if not (host and username and password):
        return {'ok':False, 'error':'Configure IMAP host, username, and password in this demo .env.'}
    port = int(os.environ.get('OMNI_MCP_IMAP_PORT', '993'))
    folder = args.get('folder') or os.environ.get('OMNI_MCP_IMAP_FOLDER', 'INBOX')
    if any(ord(ch) < 32 for ch in folder) or len(folder) > 200:
        return {'ok':False, 'error':'Invalid mailbox folder.'}
    count = args.get('max_results', 5)
    if type(count) is not int or not 1 <= count <= 10:
        return {'ok':False, 'error':'max_results must be between 1 and 10.'}
    list_only = args.get('list_only', not bool(args.get('message_id')))
    if args.get('message_id') and not re.fullmatch(r'\d{1,20}', args['message_id']):
        return {'ok':False, 'error':'Invalid message ID.'}
    client = None
    try:
        client = imaplib.IMAP4_SSL(host, port, timeout=20)
        client.login(username, password)
        status, _ = client.select(folder, readonly=True)
        if status != 'OK':
            return {'ok':False, 'error':'Mailbox folder is unavailable.'}
        if args.get('message_id'):
            uids = [args['message_id'].encode()]
        else:
            status, data = client.uid('search', None, 'UNSEEN' if args.get('unread') else 'ALL')
            if status != 'OK':
                return {'ok':False, 'error':'Mailbox search failed.'}
            uids = (data[0] or b'').split()
        query = (args.get('query') or '').casefold()
        messages = []
        for uid in reversed(uids):
            fetch_type = '(BODY.PEEK[HEADER] BODY.PEEK[TEXT])' if not list_only else '(BODY.PEEK[HEADER])'
            status, data = client.uid('fetch', uid, fetch_type)
            if status != 'OK' or not data:
                continue
            raw = b''.join(part[1] for part in data if isinstance(part, tuple) and isinstance(part[1], bytes))
            msg = email.message_from_bytes(raw)
            item = {'message_id':uid.decode(errors='replace'), 'from':header(msg.get('From')),
                    'subject':header(msg.get('Subject')), 'date':header(msg.get('Date'))}
            if not list_only:
                body = ''
                if msg.is_multipart():
                    for part in msg.walk():
                        if part.get_content_type() == 'text/plain' and part.get_content_disposition() != 'attachment':
                            payload = part.get_payload(decode=True) or b''
                            body = payload.decode(part.get_content_charset() or 'utf-8', errors='replace')
                            break
                elif msg.get_content_maintype() == 'text':
                    payload = msg.get_payload(decode=True) or b''
                    body = payload.decode(msg.get_content_charset() or 'utf-8', errors='replace')
                item['body'] = body[:6000]
            searchable = ' '.join(str(item.get(k,'')) for k in ('from','subject','body')).casefold()
            if not query or query in searchable:
                messages.append(item)
            if len(messages) >= count:
                break
        return {'ok':True, 'messages':messages}
    except Exception:
        # Never emit provider errors: many include server or account details.
        return {'ok':False, 'error':'Could not connect to the configured IMAP mailbox.'}
    finally:
        if client:
            try: client.logout()
            except Exception: pass


def response(request_id, result=None, error=None):
    payload = {'jsonrpc':'2.0', 'id':request_id}
    payload['error' if error else 'result'] = error if error else result
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + '\n')
    sys.stdout.flush()


def main():
    for line in sys.stdin:
        try:
            message = json.loads(line)
            method, request_id = message.get('method'), message.get('id')
            if method == 'initialize':
                response(request_id, {'protocolVersion':PROTOCOL, 'capabilities':{'tools':{}},
                                      'serverInfo':{'name':'omni-demo-email','version':'1.0.0'}})
            elif method == 'tools/list':
                response(request_id, {'tools':[TOOL]})
            elif method == 'tools/call':
                params = message.get('params') or {}
                if params.get('name') != 'read_email':
                    response(request_id, error={'code':-32602,'message':'Tool not available'})
                else:
                    result = read_mail(params.get('arguments') or {})
                    response(request_id, {'content':[{'type':'text','text':json.dumps(result, ensure_ascii=False)}],
                                           'structuredContent':result, 'isError':not result.get('ok',False)})
            elif method == 'ping':
                response(request_id, {})
            elif request_id is not None:
                response(request_id, error={'code':-32601,'message':'Method not found'})
        except Exception:
            # Protocol errors are generic; never echo input or account settings.
            try: response(message.get('id'), error={'code':-32600,'message':'Invalid request'})
            except Exception: pass

if __name__ == '__main__':
    main()
