from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from examples.create_demo_config import create_config
from knowledge import KnowledgeBase
import relay


def test_demo_config_isolates_personal_settings(tmp_path, monkeypatch):
    (tmp_path / '.env').write_text('MEMORY_ENABLED=1\nUSER_FILE=/private/USER.md\nKNOWLEDGE_DIR=/private/notes\nSOUL_FILE=/private/soul\n')
    config = tmp_path / 'demo.env'
    create_config(tmp_path, 'hotel', config)
    monkeypatch.setenv('AIKO_CONFIG', str(config))
    env = relay.load_env()
    assert env['MEMORY_ENABLED'] == '0'
    assert env['WEB_SEARCH_ENABLED'] == '0'
    assert env['MCP_EMAIL_ENABLED'] == '0'
    assert env['USER_NAME'] == 'visitor'
    assert env['USER_FILE'].endswith('examples/industrial/visitor.md')
    assert env['SOUL_FILE'].endswith('examples/industrial/hotel/SOUL.md')
    assert env['KNOWLEDGE_DIR'].endswith('examples/industrial/hotel/knowledge')
    assert env['KNOWLEDGE_DB'].endswith('examples/.runtime/hotel.db')


def test_each_demo_retrieves_its_own_fictional_guide():
    cases = [('manufacturing', 'visitor parking', 'Northstar'),
             ('hotel', 'check in check out', 'Cedar Bay'),
             ('facilities', 'meeting rooms', 'Harbour Point')]
    for name, query, expected in cases:
        demo = ROOT / 'examples' / 'industrial' / name
        assert len((demo / 'SOUL.md').read_text()) > 200
        kb = KnowledgeBase(demo / 'knowledge')
        hits = kb.search(query)
        assert hits and expected.lower() in ' '.join(str(h) for h in hits).lower()
        kb.db.close()


def test_demo_launcher_uses_temporary_isolated_config(tmp_path):
    import os
    import shutil
    import subprocess
    (tmp_path / 'examples').mkdir()
    shutil.copy(ROOT / 'launch-demo.sh', tmp_path / 'launch-demo.sh')
    shutil.copy(ROOT / 'examples/create_demo_config.py', tmp_path / 'examples/create_demo_config.py')
    (tmp_path / '.env').write_text('MEMORY_ENABLED=1\nUSER_FILE=/personal/profile\n')
    output = tmp_path / 'capture.txt'
    child = tmp_path / 'launch.sh'
    child.write_text('#!/usr/bin/env bash\ncat "$AIKO_CONFIG" > "$CAPTURE_PATH"\n')
    child.chmod(0o755)
    env = {**os.environ, 'CAPTURE_PATH': str(output), 'TMPDIR': str(tmp_path)}
    subprocess.run(['bash', str(tmp_path / 'launch-demo.sh'), 'hotel'], env=env, check=True, capture_output=True)
    result = output.read_text()
    assert 'MEMORY_ENABLED=0' in result
    assert '/personal/profile' not in result
    assert 'industrial/hotel/knowledge' in result
    assert not list(tmp_path.glob('aiko-demo.*'))


def test_demo_config_handles_spaces_and_apostrophes(tmp_path, monkeypatch):
    root = tmp_path / "Aiko's demo"
    root.mkdir()
    (root / '.env').write_text('MEMORY_ENABLED=1\n')
    config = tmp_path / 'demo.env'
    create_config(root, 'hotel', config)
    monkeypatch.setenv('AIKO_CONFIG', str(config))
    env = relay.load_env()
    assert env['KNOWLEDGE_DIR'] == str(root / 'examples/industrial/hotel/knowledge')


def test_hotel_room_and_amenity_questions_find_specific_answers():
    from embeddings import Embedder
    guide = ROOT / 'examples' / 'industrial' / 'hotel' / 'knowledge'
    kb = KnowledgeBase(guide, embedder=Embedder(url=''))
    try:
        for query, expected in [
            ('what kinds of rooms do you have', 'family suite'),
            ("okay what's your amenities", 'fitness room'),
        ]:
            assert expected in ' '.join(str(hit) for hit in kb.search(query)).lower()
    finally:
        kb.db.close()


def test_detailed_guides_retrieve_common_questions():
    from embeddings import Embedder
    cases = {
        'hotel': [('what are your amenities', 'fitness room'),
                  ('what kinds of rooms do you have', 'family suite'),
                  ('what time is breakfast', '7:00')],
        'manufacturing': [('where do visitors park', 'main entrance'),
                          ('where do delivery drivers go', 'shipping desk'),
                          ('who handles equipment safety', 'supervisor')],
        'facilities': [('where are meeting rooms', 'floors two and three'),
                       ('how do I book a meeting room', 'facilities desk'),
                       ('how do I report a maintenance problem', 'facilities desk')],
    }
    for scenario, queries in cases.items():
        kb = KnowledgeBase(ROOT / 'examples' / 'industrial' / scenario / 'knowledge',
                           embedder=Embedder(url=''))
        try:
            for query, expected in queries:
                assert expected in ' '.join(str(hit) for hit in kb.search(query)).lower(), (scenario, query)
        finally:
            kb.db.close()
