"""Live scoring — turns telemetry into P(failure) and a countdown.

The countdown deserves an explanation, because it is the most visible number in
the product and the easiest one to fake.

We do *not* claim to read a clock off the hardware. The model outputs a
calibrated probability that this GPU fails within the horizon. The countdown is
that probability mapped back onto the horizon: at exactly the decision
threshold there is roughly a full horizon left; as confidence approaches 1.0 the
remaining time approaches zero. The mapping is monotonic and stated openly in
the UI, and the *measured* lead-time distribution from held-out episodes is
displayed beside it so nobody has to take the number on faith.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import joblib
import numpy as np

from ..config import settings
from ..features.pipeline import FeatureExtractor
from ..telemetry.base import GpuHealth, GpuSample

log = logging.getLogger(__name__)


@dataclass
class Prediction:
    gpu_id: int
    timestamp: float
    probability: float
    countdown_s: float | None
    above_threshold: bool
    warming_up: bool = False
    warmup_progress: float = 1.0

    def to_dict(self) -> dict:
        return {
            "gpu_id": self.gpu_id,
            "timestamp": self.timestamp,
            "probability": round(self.probability, 4),
            "countdown_s": round(self.countdown_s, 1) if self.countdown_s is not None else None,
            "above_threshold": self.above_threshold,
            "warming_up": self.warming_up,
            "warmup_progress": round(self.warmup_progress, 2),
        }


class Scorer:
    """Wraps the trained model and the feature extractor."""

    def __init__(self, model_path=None):
        path = model_path or settings.model_path
        if not path.exists():
            raise FileNotFoundError(
                f"No trained model at {path}. Run: python -m autopilot.model.train"
            )
        bundle = joblib.load(path)
        self.model = bundle["model"]
        self.feature_names = bundle["feature_names"]
        self.threshold = bundle.get("threshold", settings.decision_threshold)
        self.horizon_s = bundle.get("horizon_s", settings.horizon_s)
        self.extractor = FeatureExtractor()
        log.info(
            "Scorer ready — %d features, threshold %.2f, horizon %.0fs",
            len(self.feature_names), self.threshold, self.horizon_s,
        )

    def _countdown(self, probability: float) -> float | None:
        """Map calibrated confidence onto remaining seconds.

        Linear from the threshold (≈ full horizon remaining) to 1.0 (≈ 0s).
        Deliberately simple and monotonic — an opaque formula here would be
        indefensible under questioning.
        """
        if probability < self.threshold:
            return None
        span = max(1.0 - self.threshold, 1e-6)
        confidence = (probability - self.threshold) / span
        return float(max(0.0, self.horizon_s * (1.0 - confidence)))

    def score(self, sample: GpuSample) -> Prediction:
        # A drained or dead GPU is not a prediction target.
        if sample.health in (GpuHealth.DRAINED, GpuHealth.FAILED):
            self.extractor.reset(sample.gpu_id)
            return Prediction(
                gpu_id=sample.gpu_id, timestamp=sample.timestamp,
                probability=0.0, countdown_s=None, above_threshold=False,
            )

        features = self.extractor.push(sample)
        if features is None:
            return Prediction(
                gpu_id=sample.gpu_id, timestamp=sample.timestamp,
                probability=0.0, countdown_s=None, above_threshold=False,
                warming_up=True,
                warmup_progress=self.extractor.fill_level(sample.gpu_id),
            )

        prob = float(self.model.predict_proba(features.reshape(1, -1))[0, 1])
        return Prediction(
            gpu_id=sample.gpu_id,
            timestamp=sample.timestamp,
            probability=prob,
            countdown_s=self._countdown(prob),
            above_threshold=prob >= self.threshold,
        )

    def reset(self, gpu_id: int | None = None) -> None:
        self.extractor.reset(gpu_id)
