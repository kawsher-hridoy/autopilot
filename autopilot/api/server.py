"""FastAPI application — the single backend behind both frontends.

The Streamlit dashboard and the React portal read the same endpoints, so they
can never disagree about what the cluster is doing.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ..config import settings
from ..controller.engine import ControlEngine
from ..model.scorer import Scorer
from ..orchestrator.kubernetes import build_orchestrator
from ..store.db import Store
from ..telemetry.base import FaultMode
from ..telemetry.dcgm import build_source

log = logging.getLogger(__name__)

engine: ControlEngine | None = None
store: Store | None = None


def get_engine() -> ControlEngine:
    if engine is None:
        raise HTTPException(503, "control engine not started")
    return engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, store

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    store = Store()
    store.clear_runtime()

    telemetry = build_source()
    orchestrator = build_orchestrator()
    try:
        scorer = Scorer()
    except FileNotFoundError:
        log.error("No trained model — run: python -m autopilot.model.train")
        raise

    engine = ControlEngine(telemetry, scorer, orchestrator, store)
    engine._seed_jobs()
    engine.start()

    log.info(
        "Autopilot online — telemetry=%s orchestrator=%s control=%s",
        settings.telemetry_label(), orchestrator.backend, settings.control_mode,
    )
    yield

    engine.stop()
    store.close()


app = FastAPI(
    title="Autopilot",
    description="The self-healing GPU cluster — predict failure, heal autonomously.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # demo tool on a private network
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- models ------------------------------------------------------------------

class InjectRequest(BaseModel):
    gpu_id: int
    mode: str = "ecc_memory"


class CheckpointRequest(BaseModel):
    gpu_id: int


class ModeRequest(BaseModel):
    mode: str


# --- read endpoints ----------------------------------------------------------

@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "running": engine.running if engine else False,
        "telemetry": settings.telemetry_label(),
        "orchestrator": engine.orchestrator.backend if engine else None,
    }


@app.get("/api/state")
async def state() -> dict:
    """Full cluster state. The primary polling endpoint."""
    return get_engine().state()


@app.get("/api/gpus/{gpu_id}/history")
async def gpu_history(gpu_id: int, limit: int = 150) -> dict:
    if store is None:
        raise HTTPException(503, "store unavailable")
    return {
        "gpu_id": gpu_id,
        "samples": store.history(gpu_id, limit),
        "predictions": store.prediction_history(gpu_id, limit),
    }


@app.get("/api/events")
async def events(limit: int = 50) -> dict:
    if store is None:
        raise HTTPException(503, "store unavailable")
    return {"events": store.recent_events(limit)}


@app.get("/api/audit")
async def audit(limit: int = 50) -> dict:
    """The audit log — every action and the prediction that caused it."""
    if store is None:
        raise HTTPException(503, "store unavailable")
    return {"actions": store.recent_actions(limit)}


@app.get("/api/incidents")
async def incidents(limit: int = 25) -> dict:
    if store is None:
        raise HTTPException(503, "store unavailable")
    return {"incidents": store.incidents(limit)}


@app.get("/api/impact")
async def impact() -> dict:
    if store is None:
        raise HTTPException(503, "store unavailable")
    return store.impact_summary()


@app.get("/api/decisions")
async def decisions(limit: int = 50) -> dict:
    """The decision log — trigger, prediction score, chosen target, result, reason.

    This is the audit table the Decision Auditor exposes: every action the
    system took, and enough context to argue about whether it was right.
    """
    if store is None:
        raise HTTPException(503, "store unavailable")
    return {"decisions": store.decisions(limit)}


@app.get("/api/false-alarms")
async def false_alarms() -> dict:
    """False-alarm rate, with the counts behind it.

    Predictions still awaiting an outcome are reported as pending rather than
    counted as correct.
    """
    if store is None:
        raise HTTPException(503, "store unavailable")
    return store.false_alarm_report()


@app.get("/api/metrics")
async def metrics() -> dict:
    """Held-out model evaluation, including the threshold-baseline comparison."""
    if not settings.metrics_path.exists():
        raise HTTPException(404, "no metrics — run: python -m autopilot.model.train")
    return json.loads(settings.metrics_path.read_text())


# --- control endpoints -------------------------------------------------------

@app.post("/api/inject")
async def inject(req: InjectRequest) -> dict:
    """Trigger a fault. The on-stage moment."""
    eng = get_engine()
    try:
        mode = FaultMode(req.mode)
    except ValueError:
        raise HTTPException(400, f"unknown fault mode: {req.mode}") from None

    ok = eng.inject_fault(req.gpu_id, mode)
    if not ok:
        raise HTTPException(409, f"could not inject into GPU-{req.gpu_id}")
    return {"ok": True, "gpu_id": req.gpu_id, "mode": mode.value}


@app.post("/api/approve/{gpu_id}")
async def approve(gpu_id: int) -> dict:
    """Operator approves a pending drain (recommend-only mode)."""
    if not get_engine().approve(gpu_id):
        raise HTTPException(404, f"no pending recommendation for GPU-{gpu_id}")
    return {"ok": True, "gpu_id": gpu_id}


@app.post("/api/checkpoint")
async def checkpoint(req: CheckpointRequest) -> dict:
    """Mark a job as having just saved its progress.

    With almost no work at risk, the cost model should decline to migrate — the
    migration would cost more than the failure. This is how the "decides to
    wait" case is demonstrated on command rather than waited for.
    """
    if not get_engine().checkpoint_job(req.gpu_id):
        raise HTTPException(404, f"no job running on GPU-{req.gpu_id}")
    return {"ok": True, "gpu_id": req.gpu_id}


@app.post("/api/mode")
async def set_mode(req: ModeRequest) -> dict:
    if req.mode not in ("autonomous", "recommend_only"):
        raise HTTPException(400, "mode must be 'autonomous' or 'recommend_only'")
    get_engine().set_mode(req.mode)
    return {"ok": True, "mode": req.mode}


@app.post("/api/reset")
async def reset() -> dict:
    """Return the cluster to healthy. Makes the demo repeatable."""
    get_engine().reset()
    return {"ok": True}


# --- live stream -------------------------------------------------------------

@app.get("/api/stream")
async def stream() -> StreamingResponse:
    """Server-sent events — pushes state and lifecycle events to both frontends."""
    eng = get_engine()
    queue: asyncio.Queue = asyncio.Queue(maxsize=100)
    loop = asyncio.get_running_loop()

    def on_event(event: dict) -> None:
        # Called from the control-loop thread; hop back onto the event loop.
        try:
            loop.call_soon_threadsafe(queue.put_nowait, event)
        except (asyncio.QueueFull, RuntimeError):
            pass  # slow client — drop rather than stall the control loop

    unsubscribe = eng.subscribe(on_event)

    async def generate():
        try:
            yield f"data: {json.dumps({'type': 'state', 'data': eng.state()})}\n\n"
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {json.dumps(event)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            unsubscribe()

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
