#!/usr/bin/env bash
# Start the whole Autopilot stack: API + dashboard + portal.
#
#   ./scripts/demo.sh
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
PY="${ROOT}/.venv/bin/python"

[ -x "${PY}" ] || { echo "No venv. Run: uv venv && uv pip install -e '.[dev]'"; exit 1; }

if [ ! -f "${ROOT}/models/failure_model.joblib" ]; then
  echo "==> No trained model found. Training now (~2 min)…"
  "${PY}" -m autopilot.model.train
fi

mkdir -p "${ROOT}/.run"
cleanup() {
  echo
  echo "==> Shutting down…"
  for pidfile in "${ROOT}"/.run/*.pid; do
    [ -f "$pidfile" ] || continue
    kill "$(cat "$pidfile")" 2>/dev/null || true
    rm -f "$pidfile"
  done
}
trap cleanup EXIT INT TERM

echo "==> Starting API on :8000"
"${ROOT}/.venv/bin/uvicorn" autopilot.api.server:app \
  --host 0.0.0.0 --port 8000 > "${ROOT}/.run/api.log" 2>&1 &
echo $! > "${ROOT}/.run/api.pid"

for _ in $(seq 1 30); do
  curl -sf localhost:8000/health >/dev/null 2>&1 && break
  sleep 1
done
curl -sf localhost:8000/health >/dev/null || {
  echo "API failed to start:"; tail -20 "${ROOT}/.run/api.log"; exit 1;
}

echo "==> Starting Streamlit dashboard on :8501"
"${ROOT}/.venv/bin/streamlit" run dashboard/app.py \
  --server.port 8501 --server.headless true > "${ROOT}/.run/dashboard.log" 2>&1 &
echo $! > "${ROOT}/.run/dashboard.pid"

if [ -d "${ROOT}/portal/node_modules" ]; then
  echo "==> Starting portal on :5173"
  (cd portal && bun run dev > "${ROOT}/.run/portal.log" 2>&1 & echo $! > "${ROOT}/.run/portal.pid")
else
  echo "==> Skipping portal (run: cd portal && bun install)"
fi

cat <<EOF

  Autopilot is running.

    Public portal      http://localhost:5173
    Ops dashboard      http://localhost:8501
    API docs           http://localhost:8000/docs

  Demo: open the portal, click INJECT FAULT on a GPU, watch it heal.
  Press Ctrl-C to stop everything.

EOF

wait
