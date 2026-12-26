#!/usr/bin/env bash
# Start a fictional industry demonstration with its own persona and knowledge.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
scenario="${1:-}"
case "$scenario" in
  manufacturing|hotel|facilities) ;;
  *) echo "Usage: ./launch-demo.sh {manufacturing|hotel|facilities}" >&2; exit 2 ;;
esac
if [ ! -f "$ROOT/.env" ]; then
  echo "Run ./setup.sh first to create .env." >&2; exit 1
fi
config_file="$(mktemp "${TMPDIR:-/tmp}/aiko-demo.XXXXXXXX")"
cleanup_demo() { rm -f "$config_file"; }
trap cleanup_demo EXIT
python3 "$ROOT/examples/create_demo_config.py" "$ROOT" "$scenario" "$config_file"
echo "Starting fictional $scenario demo (personal memory disabled)."
AIKO_CONFIG="$config_file" "$ROOT/launch.sh"
