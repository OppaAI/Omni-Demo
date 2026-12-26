"""Create an isolated configuration for a fictional Aiko industry demo."""
from pathlib import Path
import shlex
import sys

SCENARIOS = {'manufacturing', 'hotel', 'facilities'}
OVERRIDES = {'SOUL_FILE', 'USER_FILE', 'USER_NAME', 'MEMORY_ENABLED',
             'KNOWLEDGE_ENABLED', 'KNOWLEDGE_DIR', 'KNOWLEDGE_DB', 'WEB_SEARCH_ENABLED', 'MCP_EMAIL_ENABLED'}


def create_config(root: Path, scenario: str, output: Path) -> None:
    if scenario not in SCENARIOS:
        raise ValueError(f'Unknown demonstration: {scenario}')
    root = root.resolve()
    base = (root / '.env').read_text(encoding='utf-8')
    lines = [line for line in base.splitlines()
             if line.partition('=')[0].strip() not in OVERRIDES]
    demo = root / 'examples' / 'industrial' / scenario
    runtime = root / 'examples' / '.runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    settings = {
        'SOUL_FILE': demo / 'SOUL.md',
        'USER_FILE': root / 'examples' / 'industrial' / 'visitor.md',
        'USER_NAME': 'visitor',
        'MEMORY_ENABLED': '0',
        'KNOWLEDGE_ENABLED': '1',
        'WEB_SEARCH_ENABLED': '0',
        'MCP_EMAIL_ENABLED': '0',
        'KNOWLEDGE_DIR': demo / 'knowledge',
        'KNOWLEDGE_DB': runtime / f'{scenario}.db',
    }
    lines += [f'{key}={shlex.quote(str(value))}' for key, value in settings.items()]
    output.write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    create_config(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
