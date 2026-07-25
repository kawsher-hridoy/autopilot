"""Trend features.

The core modelling idea: *instantaneous values do not predict failure — trends
do.* A GPU at 78 °C might be perfectly healthy or ten seconds from death; what
separates them is whether the temperature is flat or climbing, and how fast the
error rate is accelerating.

For each raw signal we compute, over a trailing window:

  * ``_now``    — current value (a threshold detector would use only this)
  * ``_delta``  — change across the window
  * ``_slope``  — least-squares slope per second (the trend)
  * ``_std``    — volatility (instability shows up here before the mean moves)
  * ``_accel``  — change in slope between window halves (curvature)

Monotonic error counters get an extra treatment: we differentiate them into
*rates* first, because a cumulative count only ever goes up and its raw value
says more about uptime than about health.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from ..config import settings
from ..telemetry.base import SIGNAL_FIELDS, GpuSample

#: Cumulative counters — differentiated into per-second rates before featurising.
COUNTER_FIELDS: tuple[str, ...] = (
    "DCGM_FI_DEV_ECC_SBE_VOL_TOTAL",
    "DCGM_FI_DEV_ECC_DBE_VOL_TOTAL",
    "DCGM_FI_DEV_PCIE_REPLAY_COUNTER",
    "DCGM_FI_DEV_XID_ERRORS",
)

GAUGE_FIELDS: tuple[str, ...] = tuple(f for f in SIGNAL_FIELDS if f not in COUNTER_FIELDS)

STAT_SUFFIXES = ("now", "delta", "slope", "std", "accel")


def feature_names() -> list[str]:
    """Column order. Must stay stable between training and live scoring."""
    names: list[str] = []
    for field in GAUGE_FIELDS:
        names += [f"{field}_{s}" for s in STAT_SUFFIXES]
    for field in COUNTER_FIELDS:
        names += [f"{field}_rate_{s}" for s in STAT_SUFFIXES]
        names.append(f"{field}_total")
    names += ["mem_core_temp_gap", "clock_power_ratio", "thermal_headroom"]
    return names


def _stats(values: np.ndarray, times: np.ndarray) -> tuple[float, float, float, float, float]:
    """(now, delta, slope, std, accel) for one signal over the window."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    now = float(values[-1])
    if n == 1:
        return now, 0.0, 0.0, 0.0, 0.0

    delta = float(values[-1] - values[0])
    std = float(np.std(values))

    span = float(times[-1] - times[0])
    if span > 1e-6:
        slope = float(np.polyfit(times - times[0], values, 1)[0])
    else:
        slope = 0.0

    # Curvature: is the trend itself steepening?
    accel = 0.0
    if n >= 6:
        mid = n // 2
        t1, v1 = times[:mid], values[:mid]
        t2, v2 = times[mid:], values[mid:]
        s1 = float(np.polyfit(t1 - t1[0], v1, 1)[0]) if (t1[-1] - t1[0]) > 1e-6 else 0.0
        s2 = float(np.polyfit(t2 - t2[0], v2, 1)[0]) if (t2[-1] - t2[0]) > 1e-6 else 0.0
        accel = s2 - s1

    return now, delta, slope, std, accel


class FeatureExtractor:
    """Rolling window per GPU → one feature vector per sample.

    The same object serves live scoring and offline dataset generation, so
    there is no chance of train/serve skew.
    """

    def __init__(self, window_samples: int | None = None):
        self.window = window_samples or settings.window_samples
        # +1 so counter differentiation still has a full window of rates
        self._buffers: dict[int, deque[GpuSample]] = {}

    def reset(self, gpu_id: int | None = None) -> None:
        if gpu_id is None:
            self._buffers.clear()
        else:
            self._buffers.pop(gpu_id, None)

    def ready(self, gpu_id: int) -> bool:
        """True once enough history exists for the trend to mean anything."""
        buf = self._buffers.get(gpu_id)
        return buf is not None and len(buf) >= min(self.window, 6)

    def fill_level(self, gpu_id: int) -> float:
        buf = self._buffers.get(gpu_id)
        if not buf:
            return 0.0
        return min(1.0, len(buf) / max(min(self.window, 6), 1))

    def push(self, sample: GpuSample) -> np.ndarray | None:
        """Add a sample; return its feature vector, or None if warming up."""
        buf = self._buffers.setdefault(sample.gpu_id, deque(maxlen=self.window + 1))
        buf.append(sample)
        if not self.ready(sample.gpu_id):
            return None
        return self._compute(list(buf))

    def _compute(self, window: list[GpuSample]) -> np.ndarray:
        times = np.array([s.timestamp for s in window], dtype=float)
        times -= times[0]
        feats: list[float] = []

        for field in GAUGE_FIELDS:
            values = np.array([getattr(s, field) for s in window], dtype=float)
            feats.extend(_stats(values, times))

        for field in COUNTER_FIELDS:
            totals = np.array([getattr(s, field) for s in window], dtype=float)
            dt = np.diff(times)
            dt[dt <= 1e-6] = 1e-6
            # Counters can reset (driver reload) — clamp negatives to zero.
            rates = np.maximum(np.diff(totals), 0.0) / dt
            feats.extend(_stats(rates, times[1:]) if len(rates) else (0.0,) * 5)
            feats.append(float(totals[-1]))

        last = window[-1]
        # Domain-shaped composites: memory failing before the core is the ECC
        # signature; clock-per-watt collapse signals throttling or instability.
        feats.append(float(last.DCGM_FI_DEV_MEMORY_TEMP - last.DCGM_FI_DEV_GPU_TEMP))
        feats.append(float(last.DCGM_FI_DEV_SM_CLOCK / max(last.DCGM_FI_DEV_POWER_USAGE, 1.0)))
        feats.append(float(83.0 - last.DCGM_FI_DEV_GPU_TEMP))  # throttle headroom

        return np.array(feats, dtype=np.float32)
