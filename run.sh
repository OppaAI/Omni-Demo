#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec .venv/bin/python relay.py --port "${PORT:-8092}"
