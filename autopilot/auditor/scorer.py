"""Target scoring — pick the *safest* GPU to migrate onto, not the first free one.

Before this module the orchestrator did `candidates[0]` — whichever healthy GPU
happened to come first. That is a real weakness: moving a job onto a GPU that is
itself degrading causes a second failure minutes later, and the job pays the
migration cost twice.

Each candidate is scored 0-100 from three factors the task names explicitly:

    free memory      35 pts   a job needs room, or it OOMs on arrival
    current health   45 pts   never move onto a GPU that is itself dying
    fault history    20 pts   a GPU that failed before is likelier to fail again

Health carries the most weight because it is the failure mode we are trying to
avoid. Free memory is a hard constraint dressed as a soft one — below the
job's footprint the candidate is disqualified outright, not merely penalised.

Every score carries a one-sentence explanation, because a number alone does not
let an operator audit the decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: Total VRAM per GPU (MiB). RTX A4000 = 16 GB.
TOTAL_VRAM_MIB = 16376.0

#: Weights. They sum to 100 so the score reads as a percentage.
W_FREE_MEMORY = 35.0
W_HEALTH = 45.0
W_FAULT_HISTORY = 20.0

#: A candidate needs at least this much headroom above the job's footprint.
#: Without it the job arrives and immediately runs out of memory.
MEMORY_SAFETY_MARGIN_MIB = 512.0

#: Fault count at which the history score reaches zero. Two prior faults on one
#: GPU is enough to treat it as unreliable.
FAULT_HISTORY_FLOOR = 3.0


@dataclass
class TargetScore:
    """One candidate GPU, scored and explained."""

    gpu_id: int
    score: float
    free_memory_mib: float
    failure_probability: float
    prior_faults: int
    eligible: bool = True
    disqualified_because: str | None = None
    breakdown: dict = field(default_factory=dict)

    @property
    def reason(self) -> str:
        """The one sentence that explains this score to an operator."""
        if not self.eligible:
            return f"GPU-{self.gpu_id} is not eligible — {self.disqualified_because}."

        free_gb = self.free_memory_mib / 1024.0
        history = (
            "no previous faults" if self.prior_faults == 0
            else f"{self.prior_faults} previous fault"
            + ("s" if self.prior_faults > 1 else "")
        )
        return (
            f"GPU-{self.gpu_id} scored {self.score:.0f}/100 — "
            f"{free_gb:.1f} GB free, "
            f"failure risk {self.failure_probability * 100:.0f}%, "
            f"{history}."
        )

    def to_dict(self) -> dict:
        return {
            "gpu_id": self.gpu_id,
            "score": round(self.score, 1),
            "free_memory_mib": round(self.free_memory_mib, 0),
            "free_memory_gb": round(self.free_memory_mib / 1024.0, 1),
            "failure_probability": round(self.failure_probability, 4),
            "prior_faults": self.prior_faults,
            "eligible": self.eligible,
            "disqualified_because": self.disqualified_because,
            "reason": self.reason,
            "breakdown": {k: round(v, 1) for k, v in self.breakdown.items()},
        }


def _memory_points(free_mib: float) -> float:
    """More free memory is better, but with diminishing returns.

    Linear in the fraction of the card that is free — a card that is 90% free
    is not meaningfully safer than one that is 80% free, but both are clearly
    safer than one at 20%.
    """
    fraction = max(0.0, min(free_mib / TOTAL_VRAM_MIB, 1.0))
    return W_FREE_MEMORY * fraction


def _health_points(failure_probability: float) -> float:
    """Squared so a moderately risky GPU is punished harder than linearly.

    A candidate at 40% failure risk is not "60% as good" as a healthy one —
    it is much worse, because migrating onto it likely means migrating again.
    """
    healthy = max(0.0, 1.0 - max(0.0, min(failure_probability, 1.0)))
    return W_HEALTH * (healthy ** 2)


def _history_points(prior_faults: int) -> float:
    """Past faults on this GPU reduce trust, down to zero at the floor."""
    penalty = min(prior_faults / FAULT_HISTORY_FLOOR, 1.0)
    return W_FAULT_HISTORY * (1.0 - penalty)


def score_candidate(
    gpu_id: int,
    free_memory_mib: float,
    failure_probability: float,
    prior_faults: int = 0,
    required_memory_mib: float = 0.0,
) -> TargetScore:
    """Score one candidate GPU."""
    needed = required_memory_mib + MEMORY_SAFETY_MARGIN_MIB
    if required_memory_mib > 0 and free_memory_mib < needed:
        return TargetScore(
            gpu_id=gpu_id,
            score=0.0,
            free_memory_mib=free_memory_mib,
            failure_probability=failure_probability,
            prior_faults=prior_faults,
            eligible=False,
            disqualified_because=(
                f"only {free_memory_mib / 1024:.1f} GB free, "
                f"the job needs {needed / 1024:.1f} GB"
            ),
        )

    memory = _memory_points(free_memory_mib)
    health = _health_points(failure_probability)
    history = _history_points(prior_faults)

    return TargetScore(
        gpu_id=gpu_id,
        score=memory + health + history,
        free_memory_mib=free_memory_mib,
        failure_probability=failure_probability,
        prior_faults=prior_faults,
        breakdown={"free_memory": memory, "health": health, "fault_history": history},
    )


def rank_targets(candidates: list[TargetScore]) -> list[TargetScore]:
    """Best first. Ineligible candidates sort last regardless of score."""
    return sorted(candidates, key=lambda c: (not c.eligible, -c.score, c.gpu_id))


def pick_target(candidates: list[TargetScore]) -> TargetScore | None:
    """The safest eligible candidate, or None if there is nowhere safe to go."""
    ranked = rank_targets(candidates)
    best = next((c for c in ranked if c.eligible), None)
    return best


def selection_summary(chosen: TargetScore, ranked: list[TargetScore]) -> str:
    """Explain the choice relative to the runner-up.

    "GPU-2 scored 87" is a fact; "GPU-2 scored 87, ahead of GPU-1 at 54" is an
    argument. The task asks the system to justify itself, so we compare.
    """
    others = [c for c in ranked if c.gpu_id != chosen.gpu_id and c.eligible]
    if not others:
        return f"Chose GPU-{chosen.gpu_id} — the only safe target available."

    runner_up = others[0]
    return (
        f"Chose GPU-{chosen.gpu_id} ({chosen.score:.0f}/100) over "
        f"GPU-{runner_up.gpu_id} ({runner_up.score:.0f}/100) — "
        f"{_leading_factor(chosen, runner_up)}."
    )


def _leading_factor(winner: TargetScore, loser: TargetScore) -> str:
    """Name the factor that actually decided it, so the reason is specific."""
    diffs = {
        "lower failure risk": (
            winner.breakdown.get("health", 0) - loser.breakdown.get("health", 0)
        ),
        "more free memory": (
            winner.breakdown.get("free_memory", 0) - loser.breakdown.get("free_memory", 0)
        ),
        "a cleaner fault history": (
            winner.breakdown.get("fault_history", 0)
            - loser.breakdown.get("fault_history", 0)
        ),
    }
    factor, margin = max(diffs.items(), key=lambda kv: kv[1])
    return factor if margin > 0.5 else "a higher overall score"
