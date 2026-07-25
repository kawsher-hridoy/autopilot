#!/usr/bin/env bash
# Live cluster state in the terminal.
#
#   ./scripts/watch.sh          # refresh until Ctrl-C
#   ./scripts/watch.sh once     # print one snapshot and exit
set -uo pipefail

cd "$(dirname "$0")/.."
API="${AUTOPILOT_API:-http://localhost:8000}"
PY="./.venv/bin/python"

snapshot() {
  local json
  json="$(curl -s --max-time 5 "${API}/api/state" 2>/dev/null)" || {
    echo "  cannot reach the API at ${API} — is it running? (make api)"; return 1; }
  [ -z "$json" ] && { echo "  no response from ${API}"; return 1; }

  printf '%s' "$json" | "$PY" scripts/_render_state.py
}

if [ "${1:-}" = "once" ]; then
  snapshot
  exit $?
fi

echo "watching ${API} — Ctrl-C to stop"
while true; do
  printf '\033[H\033[J'          # clear screen
  echo "  $(date '+%H:%M:%S')"
  snapshot || sleep 2
  sleep 2
done
