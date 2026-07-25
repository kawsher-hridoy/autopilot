"""Decision policy — when a prediction becomes an action.

A raw threshold on a noisy probability would flap: one spike drains a healthy
GPU, and draining a healthy GPU is worse than the failure we were avoiding.
Three guards prevent that:

  * **Hysteresis** — N consecutive breaches before acting.
  * **Cooldown** — no repeat action on the same GPU inside a window.
  * **Terminal states** — never act twice on an already-drained GPU.

The policy is deliberately transparent rather than learned. Every action must be
explainable to an operator in one sentence, and "the model felt like it" does
not qualify.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum

from ..config import settings
from ..model.scorer import Prediction


class Action(str, Enum):
    NONE = "none"
    RECOMMEND = "recommend"   # recommend-only mode: needs human approval
    DRAIN = "drain"           # autonomous: cordon + evict + reschedule
    WAIT = "wait"             # predicted, but moving costs more than it saves


@dataclass
class Decision:
    gpu_id: int
    action: Action
    reason: str
    probability: float
    countdown_s: float | None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "gpu_id": self.gpu_id,
            "action": self.action.value,
            "reason": self.reason,
            "probability": round(self.probability, 4),
            "countdown_s": round(self.countdown_s, 1) if self.countdown_s is not None else None,
            "timestamp": self.timestamp,
        }


@dataclass
class _GpuState:
    consecutive_hits: int = 0
    last_action_at: float = 0.0
    acted: bool = False


class DecisionPolicy:
    def __init__(
        self,
        threshold: float | None = None,
        consecutive_required: int | None = None,
        cooldown_s: float | None = None,
    ):
        self.threshold = threshold if threshold is not None else settings.decision_threshold
        self.consecutive_required = (
            consecutive_required
            if consecutive_required is not None
            else settings.consecutive_hits_required
        )
        self.cooldown_s = cooldown_s if cooldown_s is not None else settings.action_cooldown_s
        self.control_mode = settings.control_mode
        self._state: dict[int, _GpuState] = {}

    def decide(self, prediction: Prediction, gpu_available: bool = True) -> Decision:
        st = self._state.setdefault(prediction.gpu_id, _GpuState())
        now = time.time()

        def none(reason: str) -> Decision:
            return Decision(
                prediction.gpu_id, Action.NONE, reason,
                prediction.probability, prediction.countdown_s,
            )

        if prediction.warming_up:
            return none("collecting telemetry history")

        if prediction.probability < self.threshold:
            st.consecutive_hits = 0
            return none(f"P={prediction.probability:.2f} below threshold {self.threshold:.2f}")

        st.consecutive_hits += 1

        if st.acted:
            return none("already actioned this GPU")

        if st.consecutive_hits < self.consecutive_required:
            return none(
                f"P={prediction.probability:.2f} over threshold, confirming "
                f"({st.consecutive_hits}/{self.consecutive_required})"
            )

        if now - st.last_action_at < self.cooldown_s:
            remaining = self.cooldown_s - (now - st.last_action_at)
            return none(f"cooldown active ({remaining:.0f}s remaining)")

        if not gpu_available:
            return Decision(
                prediction.gpu_id, Action.RECOMMEND,
                "no healthy GPU available to migrate onto — operator decision required",
                prediction.probability, prediction.countdown_s,
            )

        countdown = prediction.countdown_s
        reason = (
            f"P(fail within {settings.horizon_s:.0f}s) = {prediction.probability:.2f} "
            f"≥ {self.threshold:.2f} for {self.consecutive_required} consecutive samples"
            + (f"; ~{countdown:.0f}s remaining" if countdown is not None else "")
        )

        if self.control_mode == "recommend_only":
            return Decision(
                prediction.gpu_id, Action.RECOMMEND,
                reason + " — awaiting operator approval",
                prediction.probability, countdown,
            )

        st.acted = True
        st.last_action_at = now
        return Decision(
            prediction.gpu_id, Action.DRAIN, reason,
            prediction.probability, countdown,
        )

    def mark_acted(self, gpu_id: int) -> None:
        """Called after an approved action so the GPU isn't actioned twice."""
        st = self._state.setdefault(gpu_id, _GpuState())
        st.acted = True
        st.last_action_at = time.time()

    def set_mode(self, mode: str) -> None:
        if mode not in ("autonomous", "recommend_only"):
            raise ValueError(f"unknown control mode: {mode}")
        self.control_mode = mode

    def reset(self) -> None:
        self._state.clear()
