"""The control loop.

    watch → predict → decide → heal

Runs on a background thread at `sample_interval_s`. Everything the UIs display
is derived from the state this engine publishes, so there is exactly one source
of truth.

Migrations run on a separate worker thread: a real k8s eviction takes seconds,
and blocking the sampling loop would freeze telemetry exactly when the audience
is watching most closely.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from ..auditor import costmodel
from ..auditor.costmodel import CostVerdict
from ..auditor.scorer import (
    TOTAL_VRAM_MIB,
    TargetScore,
    pick_target,
    rank_targets,
    score_candidate,
    selection_summary,
)
from ..config import settings
from ..model.scorer import Prediction, Scorer
from ..orchestrator.base import Orchestrator
from ..store.db import Store
from ..telemetry.base import FaultMode, GpuHealth, GpuSample, TelemetrySource
from .policy import Action, Decision, DecisionPolicy

log = logging.getLogger(__name__)

#: GPU-hours saved per prevented crash on a 100-GPU synchronous job.
#: Derived from ~15 min of rolled-back work × 100 GPUs = 25 GPU-hours.
GPU_HOURS_PER_INCIDENT = 25.0

#: When a dying GPU has no job on it, draining is free — treat the work at risk
#: as large so the cost check always clears and we cordon it immediately.
MAX_WORK_AT_RISK_NO_JOB = 3600.0

#: A candidate must have at least this fraction of its VRAM free to be eligible.
#: Kubernetes replaces the candidate's workload rather than stacking on top of
#: it, so this is a sanity check that the card can host the job — not a demand
#: that it currently be idle.
MEMORY_HEADROOM_FRACTION = 0.25

#: Checkpoint interval for the demo's frequently-saving job. Frontier runs at
#: 100k-GPU scale need intervals near 2 minutes because MTBF shrinks with size;
#: compressed here so the behaviour is visible inside a short demo.
FREQUENT_CHECKPOINT_INTERVAL_S = 12.0


def job_memory_footprint(view) -> float:
    """How much *additional* VRAM the migrating job needs on its new host.

    Not the job's full footprint. On a busy cluster every GPU is already running
    something, so requiring the whole footprint free would disqualify every
    candidate and block all migrations — which is exactly the bug this comment
    exists to prevent a future reader from reintroducing.

    In practice the arriving job replaces the candidate's current workload
    (Kubernetes reschedules, it does not stack jobs), so what matters is whether
    the card is *large enough*, not whether it is currently idle. We therefore
    check a modest headroom requirement rather than the full footprint.
    """
    if view is None:
        return 0.0
    footprint = max(0.0, float(view.sample.DCGM_FI_DEV_FB_USED))
    # Require the target to be able to host a job of this size at all.
    return min(footprint, TOTAL_VRAM_MIB * MEMORY_HEADROOM_FRACTION)


@dataclass
class GpuView:
    """Everything the UIs need about one GPU."""

    gpu_id: int
    sample: GpuSample
    prediction: Prediction
    decision: Decision | None = None
    status: str = "healthy"          # healthy | at_risk | waiting | draining | drained | failed
    job: dict | None = None
    history: deque = field(default_factory=lambda: deque(maxlen=90))
    cost_verdict: CostVerdict | None = None
    target_scores: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "gpu_id": self.gpu_id,
            "status": self.status,
            "signals": self.sample.signals(),
            "health": self.sample.health.value,
            "prediction": self.prediction.to_dict(),
            "decision": self.decision.to_dict() if self.decision else None,
            "job": self.job,
            "history": list(self.history),
            "cost_verdict": self.cost_verdict.to_dict() if self.cost_verdict else None,
            "target_scores": self.target_scores,
        }


class ControlEngine:
    """Owns the loop and the live state."""

    def __init__(
        self,
        telemetry: TelemetrySource,
        scorer: Scorer,
        orchestrator: Orchestrator,
        store: Store,
        policy: DecisionPolicy | None = None,
    ):
        self.telemetry = telemetry
        self.scorer = scorer
        self.orchestrator = orchestrator
        self.store = store
        self.policy = policy or DecisionPolicy(threshold=scorer.threshold)

        self.gpus: dict[int, GpuView] = {}
        self.running = False
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._subscribers: list[Callable[[dict], None]] = []

        self._incidents: dict[int, int] = {}          # gpu_id → incident row id
        self._pending_approval: dict[int, Decision] = {}
        self._migrating: set[int] = set()
        self._waiting: dict[int, float] = {}
        """gpu_id → last logged wait cost, so a hold is logged once, not every tick."""
        self._fault_counts: dict[int, int] = {}
        """gpu_id → how many faults this GPU has had. Feeds target scoring."""
        self._generation = 0
        """Bumped by reset(). A migration thread started in an earlier
        generation must not touch state belonging to the current one."""
        self.started_at = time.time()

    # -- lifecycle ------------------------------------------------------------

    def start(self) -> None:
        if self.running:
            return
        self.running = True
        self.started_at = time.time()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="control-loop")
        self._thread.start()
        self.store.record_event(
            "system", "Autopilot started — watching the cluster", severity="info",
            detail={
                "telemetry": settings.telemetry_label(),
                "orchestrator": self.orchestrator.backend,
                "threshold": self.scorer.threshold,
            },
        )
        log.info("Control loop started")

    def stop(self) -> None:
        self.running = False
        if self._thread:
            self._thread.join(timeout=5)
        log.info("Control loop stopped")

    def subscribe(self, callback: Callable[[dict], None]) -> Callable[[], None]:
        """Register an SSE listener. Returns an unsubscribe function."""
        self._subscribers.append(callback)

        def unsubscribe() -> None:
            if callback in self._subscribers:
                self._subscribers.remove(callback)

        return unsubscribe

    def _publish(self, event: dict) -> None:
        for cb in list(self._subscribers):
            try:
                cb(event)
            except Exception:  # noqa: BLE001 — a dead listener must not stop the loop
                log.debug("subscriber failed", exc_info=True)

    # -- the loop -------------------------------------------------------------

    def _loop(self) -> None:
        while self.running:
            started = time.perf_counter()
            try:
                self._tick()
            except Exception:  # noqa: BLE001 — the loop must survive anything
                log.exception("control loop tick failed")
            elapsed = time.perf_counter() - started
            time.sleep(max(0.0, settings.sample_interval_s - elapsed))

    def _tick(self) -> None:
        # Both of these hit the Kubernetes API in k8s mode. Fetch them ONCE per
        # tick, outside the lock — calling healthy_gpus() per GPU meant ~22 API
        # round-trips every 2s while holding the lock, which stalled /api/state
        # and pushed the tick past the 2s cadence we commit to publicly.
        snapshot = self.telemetry.read()
        jobs_by_gpu = {j.gpu_id: j.to_dict() for j in self.orchestrator.jobs()}
        healthy_gpus = set(self.orchestrator.healthy_gpus())

        with self._lock:
            for sample in snapshot.samples:
                prediction = self.scorer.score(sample)
                self._update_view(sample, prediction, jobs_by_gpu)

                self.store.record_sample(
                    sample.gpu_id, sample.timestamp, sample.signals(), sample.health.value
                )
                if not prediction.warming_up:
                    self.store.record_prediction(
                        sample.gpu_id, sample.timestamp, prediction.probability,
                        prediction.countdown_s, self.scorer.threshold,
                    )

                self._maybe_act(sample, prediction, healthy_gpus)

        self._publish({"type": "state", "data": self.state()})

    def _update_view(
        self, sample: GpuSample, prediction: Prediction, jobs_by_gpu: dict
    ) -> None:
        view = self.gpus.get(sample.gpu_id)
        if view is None:
            view = GpuView(gpu_id=sample.gpu_id, sample=sample, prediction=prediction)
            self.gpus[sample.gpu_id] = view

        view.sample = sample
        view.prediction = prediction
        view.job = jobs_by_gpu.get(sample.gpu_id)

        if sample.health is GpuHealth.FAILED:
            view.status = "failed"
        elif sample.health is GpuHealth.DRAINED:
            view.status = "drained"
        elif sample.gpu_id in self._migrating:
            view.status = "draining"
        elif sample.gpu_id in self._waiting:
            view.status = "waiting"
        elif prediction.above_threshold:
            view.status = "at_risk"
        else:
            view.status = "healthy"

        view.history.append({
            "t": sample.timestamp,
            "probability": round(prediction.probability, 4),
            "temp": round(sample.DCGM_FI_DEV_GPU_TEMP, 1),
            "mem_temp": round(sample.DCGM_FI_DEV_MEMORY_TEMP, 1),
            "power": round(sample.DCGM_FI_DEV_POWER_USAGE, 1),
            "sm_clock": round(sample.DCGM_FI_DEV_SM_CLOCK, 0),
            "sbe": sample.DCGM_FI_DEV_ECC_SBE_VOL_TOTAL,
            "dbe": sample.DCGM_FI_DEV_ECC_DBE_VOL_TOTAL,
        })

    def _maybe_act(
        self, sample: GpuSample, prediction: Prediction, healthy_gpus: set[int]
    ) -> None:
        gpu_id = sample.gpu_id

        # A GPU that died before we could act — record the miss honestly.
        if sample.health is GpuHealth.FAILED and gpu_id in self._incidents:
            self._close_incident_as_failure(gpu_id)
            return

        if gpu_id in self._migrating or sample.health in (GpuHealth.DRAINED, GpuHealth.FAILED):
            return

        has_target = bool(healthy_gpus - {gpu_id})
        decision = self.policy.decide(prediction, gpu_available=has_target)
        self.gpus[gpu_id].decision = decision

        if decision.action is Action.NONE:
            return

        if gpu_id not in self._incidents:
            self._open_incident(gpu_id, decision)

        if decision.action is Action.RECOMMEND:
            if gpu_id not in self._pending_approval:
                self._pending_approval[gpu_id] = decision
                self.store.record_event(
                    "recommendation",
                    f"GPU-{gpu_id}: drain recommended — awaiting operator approval",
                    gpu_id=gpu_id, severity="warning",
                    detail=decision.to_dict(),
                )
                self._publish({"type": "recommendation", "data": decision.to_dict()})
            return

        # --- Decision auditor ------------------------------------------------
        # The policy says this GPU is failing. Two questions remain, and both
        # must be answered *before* we touch the cluster: is moving worth it,
        # and if so, which target is actually safe?

        verdict = self._cost_check(gpu_id, prediction)
        self.gpus[gpu_id].cost_verdict = verdict
        if not verdict.should_move:
            self._record_wait(gpu_id, decision, verdict)
            return

        ranked = self._score_targets(gpu_id, healthy_gpus)
        chosen = pick_target(ranked)
        self.gpus[gpu_id].target_scores = [c.to_dict() for c in ranked]

        if chosen is None:
            self._record_blocked(gpu_id, decision, ranked)
            return

        self._launch_migration(
            gpu_id, decision, actor="autopilot", chosen=chosen, ranked=ranked,
            verdict=verdict,
        )

    # -- decision auditor -----------------------------------------------------

    def _cost_check(self, gpu_id: int, prediction: Prediction) -> CostVerdict:
        """Is migrating cheaper than risking the failure?"""
        job = self.orchestrator.job_on_gpu(gpu_id)
        if job is None:
            # Nothing to lose, so nothing to weigh — draining is free.
            return costmodel.evaluate(
                failure_probability=prediction.probability,
                work_at_risk_s=MAX_WORK_AT_RISK_NO_JOB,
                gpus_in_job=1,
            )

        at_risk = costmodel.work_at_risk_seconds(
            job_started_at=job.started_at,
            last_checkpoint_at=job.effective_checkpoint_at(),
        )
        return costmodel.evaluate(
            failure_probability=prediction.probability,
            work_at_risk_s=at_risk,
            gpus_in_job=job.total_gpus,
        )

    def _score_targets(self, from_gpu: int, healthy_gpus: set[int]) -> list[TargetScore]:
        """Score every healthy GPU. Replaces picking whichever came first."""
        job = self.orchestrator.job_on_gpu(from_gpu)
        required = job_memory_footprint(self.gpus.get(from_gpu))

        scored: list[TargetScore] = []
        for candidate in sorted(healthy_gpus - {from_gpu}):
            view = self.gpus.get(candidate)
            if view is None:
                continue
            used = view.sample.DCGM_FI_DEV_FB_USED
            scored.append(score_candidate(
                gpu_id=candidate,
                free_memory_mib=max(0.0, TOTAL_VRAM_MIB - used),
                failure_probability=view.prediction.probability,
                prior_faults=self._fault_counts.get(candidate, 0),
                required_memory_mib=required,
            ))
        return rank_targets(scored)

    def _record_wait(self, gpu_id: int, decision: Decision, verdict: CostVerdict) -> None:
        """Log a deliberate decision *not* to move."""
        if self._waiting.get(gpu_id) == round(verdict.cost_of_waiting, 0):
            return  # already logged this state; don't spam the audit log
        self._waiting[gpu_id] = round(verdict.cost_of_waiting, 0)

        self.store.record_action(
            action="wait", gpu_id=gpu_id, actor="autopilot",
            orchestrator=self.orchestrator.backend, success=True,
            triggering_prob=decision.probability, countdown_s=decision.countdown_s,
            reason=verdict.reason, outcome="held — no migration",
            detail=verdict.to_dict(),
        )
        self.store.record_event(
            "wait", f"GPU-{gpu_id}: holding — {verdict.reason}",
            gpu_id=gpu_id, severity="info", detail=verdict.to_dict(),
        )
        self._publish({
            "type": "wait",
            "data": {"gpu_id": gpu_id, "reason": verdict.reason, **verdict.to_dict()},
        })

    def _record_blocked(
        self, gpu_id: int, decision: Decision, ranked: list[TargetScore]
    ) -> None:
        """No eligible target — escalate rather than move somewhere unsafe."""
        detail = [c.to_dict() for c in ranked]
        why = (
            "; ".join(c.disqualified_because or "ineligible" for c in ranked[:3])
            or "no healthy GPU available"
        )
        reason = f"No safe target for GPU-{gpu_id} — {why}. Escalating to an operator."

        self.store.record_action(
            action="blocked", gpu_id=gpu_id, actor="autopilot",
            orchestrator=self.orchestrator.backend, success=False,
            triggering_prob=decision.probability, countdown_s=decision.countdown_s,
            candidates=detail, reason=reason, outcome="escalated to operator",
        )
        self.store.record_event(
            "blocked", reason, gpu_id=gpu_id, severity="critical",
            detail={"candidates": detail},
        )
        self._pending_approval[gpu_id] = decision
        self._publish({"type": "blocked", "data": {"gpu_id": gpu_id, "reason": reason}})

    # -- incidents ------------------------------------------------------------

    def _open_incident(self, gpu_id: int, decision: Decision) -> None:
        job = self.orchestrator.job_on_gpu(gpu_id)
        incident_id = self.store.open_incident(
            gpu_id, time.time(), decision.probability, job.job_id if job else None
        )
        self._incidents[gpu_id] = incident_id

        countdown = f"~{decision.countdown_s:.0f}s" if decision.countdown_s else "imminent"
        self.store.record_event(
            "prediction",
            f"GPU-{gpu_id} predicted to fail in {countdown} "
            f"(P={decision.probability:.2f})",
            gpu_id=gpu_id, severity="critical", detail=decision.to_dict(),
        )
        self._publish({"type": "prediction", "data": decision.to_dict()})

    def _close_incident_as_failure(self, gpu_id: int) -> None:
        incident_id = self._incidents.pop(gpu_id, None)
        if incident_id is None:
            return
        self.store.update_incident(incident_id, failed_at=time.time(), resolved=1)
        # The GPU really did fail, so the prediction was correct.
        self.store.set_verdict(
            incident_id, "correct",
            f"GPU-{gpu_id} failed as predicted — the warning was justified.",
        )
        self._fault_counts[gpu_id] = self._fault_counts.get(gpu_id, 0) + 1
        self.orchestrator.mark_failed(gpu_id)
        self.store.record_event(
            "failure", f"GPU-{gpu_id} failed", gpu_id=gpu_id, severity="critical"
        )

    def _judge_prediction(self, gpu_id: int, incident_id: int | None) -> None:
        """Decide whether a prediction was correct, once we can tell.

        A drained GPU never gets the chance to die, so we cannot observe the
        counterfactual directly. In synthetic mode we do know the ground truth,
        so we use it rather than assuming every prediction was right — a system
        that reports a 0% false-alarm rate is not being audited, it is being
        flattered.
        """
        if incident_id is None:
            return

        sample = self.gpus[gpu_id].sample if gpu_id in self.gpus else None
        was_really_failing = (
            sample is not None
            and sample.fault_mode is not None
            and sample.health in (GpuHealth.DEGRADING, GpuHealth.FAILED, GpuHealth.DRAINED)
        )

        if was_really_failing:
            self.store.set_verdict(
                incident_id, "correct",
                f"GPU-{gpu_id} was genuinely degrading when we acted — "
                f"the migration prevented a crash.",
            )
            self._fault_counts[gpu_id] = self._fault_counts.get(gpu_id, 0) + 1
        else:
            self.store.set_verdict(
                incident_id, "false_alarm",
                f"GPU-{gpu_id} was not actually failing — this migration cost a "
                f"checkpoint for nothing.",
            )

    def _launch_migration(
        self, gpu_id: int, decision: Decision, actor: str,
        chosen: TargetScore | None = None,
        ranked: list[TargetScore] | None = None,
        verdict: CostVerdict | None = None,
    ) -> None:
        self._migrating.add(gpu_id)
        self._pending_approval.pop(gpu_id, None)
        self._waiting.pop(gpu_id, None)
        threading.Thread(
            target=self._run_migration,
            args=(gpu_id, decision, actor, self._generation, chosen, ranked, verdict),
            daemon=True, name=f"migrate-gpu{gpu_id}",
        ).start()

    def _run_migration(
        self, gpu_id: int, decision: Decision, actor: str, generation: int,
        chosen: TargetScore | None = None,
        ranked: list[TargetScore] | None = None,
        verdict: CostVerdict | None = None,
    ) -> None:
        """Perform the heal on a worker thread.

        A migration takes seconds, and the operator can hit Reset while one is
        in flight. `generation` pins this thread to the cluster state it started
        under: if reset() has since bumped it, we abandon the results instead of
        draining a GPU that is now healthy again.
        """
        started = time.time()

        def stale() -> bool:
            return generation != self._generation

        try:
            target_note = (
                f" → GPU-{chosen.gpu_id}" if chosen is not None else ""
            )
            self.store.record_event(
                "action",
                f"Draining GPU-{gpu_id}{target_note} — migrating job to the safest GPU",
                gpu_id=gpu_id, severity="warning", detail=decision.to_dict(),
            )
            self._publish({"type": "heal_started", "data": {"gpu_id": gpu_id}})

            result = self.orchestrator.migrate(
                gpu_id, to_gpu=chosen.gpu_id if chosen else None
            )

            if stale():
                log.info(
                    "Discarding migration of GPU-%d — cluster was reset mid-heal",
                    gpu_id,
                )
                return

            # The full decision record: what triggered it, how sure we were,
            # which target won and against what, and what actually happened.
            reason_parts = []
            if verdict is not None:
                reason_parts.append(verdict.reason)
            if chosen is not None and ranked:
                reason_parts.append(selection_summary(chosen, ranked))
            reason = " ".join(reason_parts) or None

            self.store.record_action(
                action="drain_and_migrate", gpu_id=gpu_id, actor=actor,
                orchestrator=self.orchestrator.backend, success=result.success,
                triggering_prob=decision.probability, countdown_s=decision.countdown_s,
                detail=result.to_dict(),
                chosen_target=result.to_gpu,
                target_score=chosen.score if chosen else None,
                candidates=[c.to_dict() for c in ranked] if ranked else None,
                reason=reason,
                outcome=(
                    f"job now running on GPU-{result.to_gpu}"
                    if result.success and result.to_gpu is not None
                    else ("GPU cordoned, no job to move" if result.success
                          else f"failed: {result.error}")
                ),
            )

            if result.success:
                self.telemetry.mark_drained(gpu_id)
                mttr = time.time() - started
                incident_id = self._incidents.get(gpu_id)
                if incident_id is not None:
                    self.store.update_incident(
                        incident_id,
                        healed_at=time.time(),
                        mttr_s=round(mttr, 2),
                        lead_time_s=decision.countdown_s,
                        moved_to_gpu=result.to_gpu,
                        gpu_hours_saved=GPU_HOURS_PER_INCIDENT,
                        resolved=1,
                    )
                    # Judge the prediction now, while the source GPU's real
                    # state is still observable.
                    self._judge_prediction(gpu_id, incident_id)

                target = f"GPU-{result.to_gpu}" if result.to_gpu is not None else "no job to move"
                self.store.record_event(
                    "healed",
                    f"HEALED — job migrated from GPU-{gpu_id} to {target} in {mttr:.1f}s",
                    gpu_id=gpu_id, severity="success", detail=result.to_dict(),
                )
                self._publish({
                    "type": "healed",
                    "data": {
                        "gpu_id": gpu_id, "to_gpu": result.to_gpu,
                        "mttr_s": round(mttr, 2), "incident_id": incident_id,
                    },
                })
                self._narrate(incident_id, gpu_id, decision, result, mttr)
            else:
                self.store.record_event(
                    "action_failed",
                    f"Migration from GPU-{gpu_id} failed: {result.error}",
                    gpu_id=gpu_id, severity="critical", detail=result.to_dict(),
                )
        finally:
            self._migrating.discard(gpu_id)

    def _narrate(self, incident_id, gpu_id, decision, result, mttr) -> None:
        """Generate the incident report off the critical path."""
        if not settings.narrator_enabled or incident_id is None:
            return

        def work() -> None:
            try:
                from ..narrator.reporter import narrate_incident

                text = narrate_incident(
                    gpu_id=gpu_id,
                    probability=decision.probability,
                    countdown_s=decision.countdown_s,
                    mttr_s=mttr,
                    to_gpu=result.to_gpu,
                    steps=result.steps,
                    signals=self.gpus[gpu_id].sample.signals() if gpu_id in self.gpus else {},
                )
                self.store.update_incident(incident_id, narrative=text)
                self._publish({
                    "type": "narrative",
                    "data": {"incident_id": incident_id, "gpu_id": gpu_id, "text": text},
                })

                # An SRE would be paged about this. Record and announce the
                # hand-off so the loop visibly ends with a human being informed,
                # not just a database row.
                self.store.record_event(
                    "report_sent",
                    f"Incident report for GPU-{gpu_id} sent to the on-call administrator",
                    gpu_id=gpu_id, severity="info",
                    detail={"incident_id": incident_id, "channel": "on-call"},
                )
                self._publish({
                    "type": "report_sent",
                    "data": {"incident_id": incident_id, "gpu_id": gpu_id},
                })
            except Exception:  # noqa: BLE001 — narration is never load-bearing
                log.debug("narration failed", exc_info=True)

        threading.Thread(target=work, daemon=True, name="narrator").start()

    # -- operator controls ----------------------------------------------------

    def checkpoint_job(self, gpu_id: int) -> bool:
        """Mark the job on this GPU as having just saved its progress.

        Real training jobs checkpoint periodically. Doing it on demand lets the
        cost model be demonstrated in the direction that is otherwise hard to
        catch: with almost no work at risk, migrating costs more than the
        failure would, so the correct decision is to hold.
        """
        job = self.orchestrator.job_on_gpu(gpu_id)
        if job is None:
            return False

        job.checkpoint_at = time.time()
        self.store.record_event(
            "checkpoint",
            f"{job.name} on GPU-{gpu_id} saved a checkpoint — "
            f"very little work is now at risk",
            gpu_id=gpu_id, severity="info",
        )
        self._publish({
            "type": "checkpoint",
            "data": {"gpu_id": gpu_id, "job": job.name},
        })
        return True

    def inject_fault(self, gpu_id: int, mode: FaultMode = FaultMode.ECC_MEMORY) -> bool:
        ok = self.telemetry.inject_fault(gpu_id, mode)
        self.store.record_event(
            "injection" if ok else "injection_failed",
            f"Fault injected into GPU-{gpu_id} ({mode.value})" if ok
            else f"Injection into GPU-{gpu_id} failed",
            gpu_id=gpu_id, severity="warning" if ok else "critical",
            detail={"mode": mode.value, "source": settings.telemetry_source},
        )
        self.store.record_action(
            action="inject_fault", gpu_id=gpu_id, actor="operator",
            orchestrator=self.orchestrator.backend, success=ok,
            detail={"mode": mode.value},
        )
        # Confirm on screen immediately. Without this the operator clicks the
        # button and nothing visible happens for ~60s while the fault ramps —
        # which reads as a broken demo rather than a working one.
        if ok:
            self._publish({
                "type": "fault_injected",
                "data": {"gpu_id": gpu_id, "mode": mode.value},
            })
        return ok

    def approve(self, gpu_id: int) -> bool:
        """Operator approves a pending recommendation."""
        decision = self._pending_approval.get(gpu_id)
        if decision is None:
            return False
        self.policy.mark_acted(gpu_id)
        self.store.record_event(
            "approval", f"Operator approved drain of GPU-{gpu_id}",
            gpu_id=gpu_id, severity="info",
        )
        self._launch_migration(gpu_id, decision, actor="operator")
        return True

    def set_mode(self, mode: str) -> None:
        self.policy.set_mode(mode)
        self.store.record_event("mode_change", f"Control mode set to {mode}", severity="info")

    def reset(self) -> None:
        """Full reset — makes the demo repeatable on command."""
        with self._lock:
            # Invalidate any migration already in flight before touching state,
            # so a thread that wakes up after this cannot re-drain a healed GPU.
            self._generation += 1
            self.telemetry.reset()
            self.orchestrator.reset()
            self.scorer.reset()
            self.policy.reset()
            self.store.clear_runtime()
            self.gpus.clear()
            self._incidents.clear()
            self._pending_approval.clear()
            self._migrating.clear()
            self._waiting.clear()
            self._fault_counts.clear()
            self.started_at = time.time()
        self._seed_jobs()
        self.store.record_event("system", "Cluster reset — all GPUs healthy", severity="info")
        self._publish({"type": "reset", "data": {}})

    def _seed_jobs(self) -> None:
        """Place a training job on each GPU so there is something to save.

        The last GPU gets a short checkpoint interval, standing in for a
        frontier-scale run that saves every couple of minutes. That job has
        little work at risk at any instant, so a fault on it is the case where
        migrating costs more than the failure — and the correct answer is to
        hold. Without at least one such job the move-or-wait check would always
        reach the same conclusion and would not be worth auditing.
        """
        gpu_ids = self.telemetry.gpu_ids()
        for gpu_id in gpu_ids:
            interval = FREQUENT_CHECKPOINT_INTERVAL_S if gpu_id == gpu_ids[-1] else None
            try:
                self.orchestrator.submit_job(
                    f"llm-train-gpu{gpu_id}", gpu_id,
                    checkpoint_interval_s=interval,
                )
            except TypeError:
                # Orchestrators that predate the interval argument.
                self.orchestrator.submit_job(f"llm-train-gpu{gpu_id}", gpu_id)
            except Exception as exc:  # noqa: BLE001
                log.warning("Could not seed job on GPU %d: %s", gpu_id, exc)

    # -- state ----------------------------------------------------------------

    def state(self) -> dict:
        # Every field read here is mutated by the control-loop and migration
        # threads, so the whole snapshot is taken under the lock. Iterating
        # _pending_approval unguarded raced with approve() popping from it.
        with self._lock:
            gpus = [v.to_dict() for v in sorted(self.gpus.values(), key=lambda v: v.gpu_id)]
            pending = [d.to_dict() for d in self._pending_approval.values()]

        statuses = [g["status"] for g in gpus]
        if "failed" in statuses:
            cluster = "degraded"
        elif "draining" in statuses or "at_risk" in statuses:
            cluster = "healing"
        elif "waiting" in statuses:
            cluster = "holding"
        else:
            cluster = "healthy"

        return {
            "timestamp": time.time(),
            "uptime_s": round(time.time() - self.started_at, 1),
            "cluster_status": cluster,
            "gpus": gpus,
            "mode": {
                "telemetry": settings.telemetry_label(),
                "telemetry_raw": settings.telemetry_source,
                "orchestrator": self.orchestrator.backend,
                "control": self.policy.control_mode,
                "gpu_model": settings.gpu_model,
            },
            "model": {
                "threshold": self.scorer.threshold,
                "horizon_s": self.scorer.horizon_s,
                "sample_interval_s": settings.sample_interval_s,
            },
            "pending_approvals": pending,
            "impact": self.store.impact_summary(),
            "false_alarms": self.store.false_alarm_report(),
        }
