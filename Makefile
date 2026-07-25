.PHONY: help install train verify demo api dashboard portal watch kind clean

help:
	@echo "Autopilot — the self-healing GPU cluster"
	@echo
	@echo "  make install    Create the venv and install dependencies"
	@echo "  make train      Train the failure model (~2 min, CPU only)"
	@echo "  make verify     End-to-end check: inject -> predict -> heal"
	@echo "  make demo       Start API + dashboard + portal"
	@echo
	@echo "  make api        API only        (:8000)"
	@echo "  make dashboard  Streamlit only  (:8501)"
	@echo "  make portal     React portal    (:5173)"
	@echo "  make watch      Live cluster state in the terminal"
	@echo "  make kind       Real Kubernetes cluster for live cordon/evict"

# Installs into ./.venv regardless of any virtualenv already active in your
# shell — without VIRTUAL_ENV pinned, `uv pip install` would silently install
# into that other environment and leave this one empty.
install:
	uv venv
	VIRTUAL_ENV="$(CURDIR)/.venv" uv pip install -e .
	cd portal && bun install

train:
	.venv/bin/python -m autopilot.model.train

verify:
	.venv/bin/python -m autopilot.verify


demo:
	./scripts/demo.sh

api:
	.venv/bin/uvicorn autopilot.api.server:app --host 0.0.0.0 --port 8000 --reload

dashboard:
	.venv/bin/streamlit run dashboard/app.py --server.port 8501

portal:
	cd portal && bun run dev

watch:
	./scripts/watch.sh

kind:
	./scripts/kind-up.sh 4

clean:
	rm -rf data/*.db data/*.db-journal .run
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
