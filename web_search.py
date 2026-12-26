"""Bounded read-only search through a configured SearXNG instance."""
import json
import re
import urllib.parse
import urllib.request


def explicit_web_query(text: str) -> str:
    """Return a query only for a clear request to search the web."""
    text = re.sub(r'^\[[a-z]{2}\]\s*', '', text or '', flags=re.I).strip()
    text = re.sub(r'^(?:(?:well|so|first|hey)[,\s]+)+', '', text, flags=re.I)
    patterns = [
        r'^(?:please\s+)?(?:can you\s+|could you\s+)?(?:search|look|find)\s+(?:the\s+)?(?:web|internet|online)\s+(?:for|about)\s+(.+)$',
        r'^(?:please\s+)?(?:can you\s+|could you\s+)?(?:check|look)\s+(?:the\s+)?(?:web|internet|online)(?:\s+for)?\s+(.+)$',
        r'^(?:please\s+)?(?:can you\s+|could you\s+)?(?:search|look)\s+up\s+(.+)$',
        r'^(?:please\s+)?(?:can you\s+|could you\s+)?find\s+out\s+(.+)$',
        r'^(?:please\s+)?(?:can you\s+|could you\s+)?google\s+(.+)$',
        r'^(?:what(?:\'s|\s+is)\s+)?(?:the\s+)?(?:latest|newest|most recent|current)\s+(.+)$',
        r'^what(?:\'s|\s+is)\s+the\s+(?:latest|newest|most recent|current)\s+(.+)$',
        r'^(?:ネット|ウェブ|インターネット)で(.+?)(?:を)?検索(?:して|してください)?[。？?]*$',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.I)
        if match:
            query = match.group(1).strip(' .?!。？！')
            # ASR sometimes renders “and find out” as “and final”.
            query = re.sub(r'^(?:and\s+)?(?:find\s+out|final(?:ly)?|tell\s+me)\s+',
                           '', query, flags=re.I)
            return query[:300]
    return ''


def search_web(query: str, base_url: str = 'http://127.0.0.1:8888', limit: int = 3) -> list[dict]:
    query = ' '.join((query or '').split())
    if not query or len(query) > 300:
        raise ValueError('Search query must be between 1 and 300 characters.')
    url = base_url.rstrip('/') + '/search?' + urllib.parse.urlencode({'q': query, 'format': 'json'})
    req = urllib.request.Request(url, headers={'Accept': 'application/json'})
    with urllib.request.urlopen(req, timeout=10) as response:
        raw = response.read(1_000_001)
    if len(raw) > 1_000_000:
        raise ValueError('Search response is too large.')
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get('results'), list):
        raise ValueError('Search service returned an unexpected response.')
    results, seen = [], set()
    for item in data['results']:
        if not isinstance(item, dict):
            continue
        link = str(item.get('url') or '')
        try:
            parsed = urllib.parse.urlsplit(link)
            hostname = parsed.hostname
        except ValueError:
            continue
        if (len(link) > 2048 or parsed.scheme not in ('http', 'https') or not hostname
                or parsed.username or parsed.password or link in seen):
            continue
        seen.add(link)
        results.append({'title': ' '.join(str(item.get('title') or 'Untitled').split())[:200],
                        'url': link,
                        'snippet': ' '.join(str(item.get('content') or '').split())[:600]})
        if len(results) >= max(1, min(limit, 5)):
            break
    return results
