"""Orchestrator contract — the layer that actually moves jobs.

Two implementations:
  * `SimulatedOrchestrator` — an in-memory placement table. Honest about being
    simulated; the UI always says so.
  * `KubernetesOrchestrator` — real `cordon` → `evict` → reschedule against a
    real cluster API.

Both satisfy this interface, so the controller above them is identical.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum


class JobState(str, Enum):
    RUNNING = "running"
    MIGRATING = "migrating"
    CHECKPOINTING = "checkpointing"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    name: str
    gpu_id: int
    state: JobState = JobState.RUNNING
    started_at: float = field(default_factory=time.time)
    checkpoint_at: float | None = None
    migrations: int = 0
    total_gpus: int = 1
    checkpoint_interval_s: float | None = None
    """How often this job saves its progress.

    Frontier training runs checkpoint every few minutes; at 100k-GPU scale the
    recommended interval is closer to 2 minutes, because the mean time between
    failures shrinks with cluster size. A job with a short interval has little
    work at risk at any moment, which is precisely when migrating costs more
    than the failure would — so this is what makes the move-or-wait decision
    meaningful rather than always-move.
    """

    def effective_checkpoint_at(self, now: float | None = None) -> float | None:
        """When this job last saved, accounting for its periodic interval.

        Checkpoints land on the interval boundary, so at any instant the work at
        risk is however long ago the last boundary was — usually a few seconds,
        not zero. Reporting a clean zero would look contrived; this reflects
        what a periodically-checkpointing job actually looks like.
        """
        now = now if now is not None else time.time()
        explicit = self.checkpoint_at
        if self.checkpoint_interval_s is None or self.checkpoint_interval_s <= 0:
            return explicit

        elapsed = now - self.started_at
        completed = int(elapsed // self.checkpoint_interval_s)
        periodic = self.started_at + completed * self.checkpoint_interval_s
        return max(explicit, periodic) if explicit is not None else periodic

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "name": self.name,
            "gpu_id": self.gpu_id,
            "state": self.state.value,
            "started_at": self.started_at,
            "runtime_s": round(time.time() - self.started_at, 1),
            "checkpoint_at": self.checkpoint_at,
            "checkpoint_interval_s": self.checkpoint_interval_s,
            "migrations": self.migrations,
            "total_gpus": self.total_gpus,
        }


@dataclass
class MigrationResult:
    success: bool
    job_id: str | None
    from_gpu: int
    to_gpu: int | None
    duration_s: float
    steps: list[dict]
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "job_id": self.job_id,
            "from_gpu": self.from_gpu,
            "to_gpu": self.to_gpu,
            "duration_s": round(self.duration_s, 2),
            "steps": self.steps,
            "error": self.error,
        }


class Orchestrator(ABC):
    """Job placement and migration."""

    @property
    @abstractmethod
    def backend(self) -> str:
        """'simulated' or 'kubernetes' — surfaced in the UI, never hidden."""

    @abstractmethod
    def jobs(self) -> list[Job]:
        ...

    @abstractmethod
    def job_on_gpu(self, gpu_id: int) -> Job | None:
        ...

    @abstractmethod
    def healthy_gpus(self) -> list[int]:
        ...

    @abstractmethod
    def cordon(self, gpu_id: int) -> bool:
        """Mark a GPU unschedulable. New work stops landing here."""

    @abstractmethod
    def uncordon(self, gpu_id: int) -> bool:
        ...

    @abstractmethod
    def migrate(self, from_gpu: int, to_gpu: int | None = None) -> MigrationResult:
        """Checkpoint and move whatever runs on `from_gpu` to a healthy GPU."""

    @abstractmethod
    def submit_job(
        self, name: str, gpu_id: int, checkpoint_interval_s: float | None = None
    ) -> Job:
        ...

    def mark_failed(self, gpu_id: int) -> None:
        """The GPU actually died — anything still on it is lost."""

    @abstractmethod
    def reset(self) -> None:
        ...
