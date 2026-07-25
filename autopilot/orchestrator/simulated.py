"""In-memory orchestrator.

Used when no Kubernetes cluster is attached. It models the same steps the real
one performs — cordon, checkpoint, evict, reschedule — with realistic timings,
so the demo timeline matches what real k8s does.

It is labelled `SIMULATED` everywhere in the UI. We do not blur that line.
"""

from __future__ import annotations

import logging
import time
import uuid

from ..config import settings
from .base import Job, JobState, MigrationResult, Orchestrator

log = logging.getLogger(__name__)

# Step durations chosen to match observed kind/k8s behaviour on a small cluster.
STEP_TIMINGS = {
    "cordon": 0.25,
    "checkpoint": 1.6,
    "evict": 0.9,
    "schedule": 0.7,
    "resume": 1.1,
}


class SimulatedOrchestrator(Orchestrator):
    def __init__(self, gpu_count: int | None = None):
        self.gpu_count = gpu_count or settings.gpu_count
        self._jobs: dict[str, Job] = {}
        self._cordoned: set[int] = set()
        self._failed: set[int] = set()

    @property
    def backend(self) -> str:
        return "simulated"

    def jobs(self) -> list[Job]:
        return list(self._jobs.values())

    def job_on_gpu(self, gpu_id: int) -> Job | None:
        return next(
            (j for j in self._jobs.values()
             if j.gpu_id == gpu_id and j.state is not JobState.FAILED),
            None,
        )

    def healthy_gpus(self) -> list[int]:
        return [
            g for g in range(self.gpu_count)
            if g not in self._cordoned and g not in self._failed
        ]

    def submit_job(
        self, name: str, gpu_id: int, checkpoint_interval_s: float | None = None
    ) -> Job:
        job = Job(
            job_id=f"job-{uuid.uuid4().hex[:8]}", name=name, gpu_id=gpu_id,
            checkpoint_interval_s=checkpoint_interval_s,
        )
        self._jobs[job.job_id] = job
        log.info("Scheduled %s (%s) on GPU %d", job.name, job.job_id, gpu_id)
        return job

    def cordon(self, gpu_id: int) -> bool:
        self._cordoned.add(gpu_id)
        log.info("Cordoned GPU %d", gpu_id)
        return True

    def uncordon(self, gpu_id: int) -> bool:
        self._cordoned.discard(gpu_id)
        return True

    def migrate(self, from_gpu: int, to_gpu: int | None = None) -> MigrationResult:
        started = time.time()
        steps: list[dict] = []

        def step(name: str, detail: str) -> None:
            time.sleep(STEP_TIMINGS.get(name, 0.3))
            steps.append({"step": name, "detail": detail, "at": time.time()})
            log.info("  [%s] %s", name, detail)

        job = self.job_on_gpu(from_gpu)
        if job is None:
            self.cordon(from_gpu)
            return MigrationResult(
                success=True, job_id=None, from_gpu=from_gpu, to_gpu=None,
                duration_s=time.time() - started,
                steps=[{"step": "cordon", "detail": f"GPU {from_gpu} cordoned (no job)",
                        "at": time.time()}],
            )

        candidates = [g for g in self.healthy_gpus() if g != from_gpu]
        target = to_gpu if to_gpu is not None else (candidates[0] if candidates else None)
        if target is None:
            return MigrationResult(
                success=False, job_id=job.job_id, from_gpu=from_gpu, to_gpu=None,
                duration_s=time.time() - started, steps=steps,
                error="no healthy GPU available to migrate onto",
            )

        step("cordon", f"GPU {from_gpu} marked unschedulable")
        self.cordon(from_gpu)

        job.state = JobState.CHECKPOINTING
        step("checkpoint", f"{job.name} checkpointed to shared storage")
        job.checkpoint_at = time.time()

        job.state = JobState.MIGRATING
        step("evict", f"{job.name} evicted from GPU {from_gpu}")
        step("schedule", f"{job.name} scheduled onto GPU {target}")

        job.gpu_id = target
        job.migrations += 1
        step("resume", f"{job.name} resumed from checkpoint on GPU {target}")
        job.state = JobState.RUNNING

        return MigrationResult(
            success=True, job_id=job.job_id, from_gpu=from_gpu, to_gpu=target,
            duration_s=time.time() - started, steps=steps,
        )

    def mark_failed(self, gpu_id: int) -> None:
        self._failed.add(gpu_id)
        for job in self._jobs.values():
            if job.gpu_id == gpu_id and job.state is not JobState.FAILED:
                job.state = JobState.FAILED
                log.warning("Job %s lost — GPU %d died beneath it", job.name, gpu_id)

    def reset(self) -> None:
        self._jobs.clear()
        self._cordoned.clear()
        self._failed.clear()
