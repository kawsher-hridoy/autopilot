"""Move-or-wait — is migrating even worth it?

A migration is not free. It costs a checkpoint, an eviction, a reschedule and a
resume, and during that window the job makes no progress. If the job saved its
progress five seconds ago, a failure would cost five seconds of work — and
moving costs more than that. Moving anyway is a needless loss.

Both sides are expressed in the same unit, **GPU-seconds of lost work**, so they
can be compared directly:

    cost of moving   = migration_duration x gpus_in_job
    cost of waiting  = P(fail) x work_since_checkpoint x gpus_in_job

We move only when waiting is the more expensive option. The comparison is
deliberately simple arithmetic rather than a learned policy — an operator has to
be able to check it, and "the model decided" is not an auditable answer.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

#: Measured end-to-end migration time on our stack (cordon -> checkpoint ->
#: evict -> schedule -> resume). See orchestrator/simulated.py STEP_TIMINGS.
DEFAULT_MIGRATION_SECONDS = 4.6

#: How much more expensive waiting must be before we act. At 1.0 we would move
#: on a coin flip; requiring a clear margin avoids churn on marginal cases.
DECISION_MARGIN = 1.25

#: If a failure happens, the job restarts from its last checkpoint. Beyond this
#: horizon the lost work is capped by the checkpoint interval, not by uptime.
MAX_RECOVERABLE_SECONDS = 3600.0


@dataclass
class CostVerdict:
    """The move-or-wait decision, with the arithmetic that produced it."""

    should_move: bool
    cost_of_moving: float          # GPU-seconds
    cost_of_waiting: float         # GPU-seconds
    ratio: float                   # waiting / moving
    failure_probability: float
    work_at_risk_s: float
    gpus_in_job: int
    reason: str

    def to_dict(self) -> dict:
        return {
            "should_move": self.should_move,
            "cost_of_moving_gpu_s": round(self.cost_of_moving, 1),
            "cost_of_waiting_gpu_s": round(self.cost_of_waiting, 1),
            "ratio": round(self.ratio, 2),
            "failure_probability": round(self.failure_probability, 4),
            "work_at_risk_s": round(self.work_at_risk_s, 1),
            "gpus_in_job": self.gpus_in_job,
            "reason": self.reason,
        }


def work_at_risk_seconds(
    job_started_at: float,
    last_checkpoint_at: float | None,
    now: float | None = None,
) -> float:
    """Seconds of work that a failure right now would destroy.

    Work since the last checkpoint is what gets lost. With no checkpoint yet,
    everything since the job started is at risk.
    """
    now = now if now is not None else time.time()
    since = last_checkpoint_at if last_checkpoint_at is not None else job_started_at
    return max(0.0, min(now - since, MAX_RECOVERABLE_SECONDS))


def evaluate(
    failure_probability: float,
    work_at_risk_s: float,
    gpus_in_job: int = 1,
    migration_seconds: float = DEFAULT_MIGRATION_SECONDS,
    margin: float = DECISION_MARGIN,
) -> CostVerdict:
    """Decide whether to migrate now or hold."""
    gpus = max(1, gpus_in_job)

    cost_move = migration_seconds * gpus
    cost_wait = max(0.0, failure_probability) * work_at_risk_s * gpus
    ratio = (cost_wait / cost_move) if cost_move > 0 else float("inf")

    should_move = ratio >= margin

    if should_move:
        reason = (
            f"Moving now — waiting risks {cost_wait:.0f} GPU-seconds of work, "
            f"the migration costs {cost_move:.0f}. "
            f"Waiting is {ratio:.1f}x more expensive."
        )
    else:
        at_risk_unit = "second" if round(cost_wait) == 1 else "seconds"
        reason = (
            f"Waiting — the migration would cost {cost_move:.0f} GPU-seconds "
            f"but only {cost_wait:.0f} GPU-{at_risk_unit} of work "
            f"{'is' if round(cost_wait) == 1 else 'are'} at risk "
            f"({work_at_risk_s:.0f}s since the last checkpoint, "
            f"{failure_probability * 100:.0f}% failure risk). "
            f"Moving now would lose more than it saves."
        )

    return CostVerdict(
        should_move=should_move,
        cost_of_moving=cost_move,
        cost_of_waiting=cost_wait,
        ratio=ratio,
        failure_probability=failure_probability,
        work_at_risk_s=work_at_risk_s,
        gpus_in_job=gpus,
        reason=reason,
    )
