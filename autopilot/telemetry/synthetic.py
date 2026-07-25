"""Synthetic GPU telemetry with realistic fault physics.

This module exists because we do not have a fleet of dying GPUs to learn from.
It is the honest substitute, and it is deliberately built to be *hard* to
predict — if the simulator were easy, the model's scores would be a lie.

Three things make it non-trivial:

1. **Correct ECC semantics.** Single-bit errors (SBE) are corrected by the
   hardware and occur harmlessly all the time. Double-bit errors (DBE) are
   uncorrectable and fatal. A failing memory bank shows *accelerating* SBE
   rate well before the first DBE — that acceleration is the early warning.
2. **Benign anomalies.** Healthy GPUs also produce scary-looking transients:
   workload phase changes, ambient thermal spikes, and cosmic-ray SBE bursts.
   These never lead to failure. A model that fires on them has bad precision.
3. **Randomised onset and rate.** Every episode degrades on a different
   timeline, so the model cannot memorise a fixed countdown.

Physics grounding: HBM/GDDR error rates rise roughly exponentially with
temperature above ~75 °C, and cards throttle SM clocks near ~83 °C.
"""

from __future__ import annotations

import time

import numpy as np

from ..config import settings
from .base import (
    ClusterSnapshot,
    FaultMode,
    GpuHealth,
    GpuSample,
    TelemetrySource,
)

# --- Nominal operating point ------------------------------------------------
# These are NOT invented numbers. They are the median idle/loaded values
# measured across 74,201 real nvidia-smi samples from the MIT Supercloud
# Dataset (production V100 cluster) — see autopilot/data/supercloud.py.
#
#   idle    core 45 °C · mem 42 °C · power 48 W · util 0 %
#   loaded  core 68 °C · mem 72 °C · power 182 W · util 100 % · mem-copy 52 %
#
# Clocks are not in the Supercloud export, so those come from the RTX A4000
# datasheet (boost 1560 MHz SM, 7000 MHz effective memory).
IDLE = {
    "core_temp": 45.0,
    "mem_temp": 42.0,
    "power": 48.0,
    "sm_clock": 420.0,
    "mem_clock": 810.0,
}
LOADED = {
    "core_temp": 68.0,
    "mem_temp": 72.0,
    "power": 182.0,
    "sm_clock": 1560.0,
    "mem_clock": 7000.0,
}
#: Observed p95 loaded draw in the Supercloud traces was 247 W; the A4000's
#: board limit is 140 W, so we cap at the card we claim to run on.
POWER_CAP = 140.0
THROTTLE_TEMP = 83.0

#: Utilisation of a loaded GPU — Supercloud median 100 %, p05 72 %.
LOADED_UTIL_MEAN, LOADED_UTIL_SD = 96.0, 3.0
#: Memory-copy utilisation — Supercloud median 52 %, p95 69 %.
LOADED_MEM_UTIL_MEAN, LOADED_MEM_UTIL_SD = 52.0, 8.0


class GpuFaultModel:
    """Physics for a single GPU: healthy noise, benign transients, and faults.

    Time is passed in explicitly (`t`, seconds since the GPU started) so the
    same code drives both the live demo and fast-forward episode generation.
    """

    def __init__(self, gpu_id: int, rng: np.random.Generator, *, loaded: bool = True):
        self.gpu_id = gpu_id
        self.rng = rng
        self.loaded = loaded

        self.health = GpuHealth.HEALTHY
        self.fault_mode: FaultMode | None = None

        # Fault timing
        self.fault_start: float | None = None
        self.time_to_failure: float = 0.0

        # Monotonic counters — DCGM reports these as cumulative totals
        self.sbe_total = 0.0
        self.dbe_total = 0.0
        self.pcie_replays = 0.0
        self.xid_errors = 0.0

        # Benign transient state
        self._transient_until = -1.0
        self._transient_kind = ""
        self._transient_mag = 0.0

        # Per-GPU personality so all four GPUs aren't identical
        self._temp_bias = float(rng.normal(0, 2.0))
        self._power_bias = float(rng.normal(0, 5.0))
        self._baseline_sbe_rate = float(rng.uniform(0.002, 0.02))  # errors/sec

        # Slow workload drift
        self._phase = float(rng.uniform(0, 2 * np.pi))

    # -- Fault control --------------------------------------------------------

    def inject(self, t: float, mode: FaultMode) -> None:
        """Begin degradation. Onset speed is randomised per episode."""
        if self.health in (GpuHealth.FAILED, GpuHealth.DRAINED):
            return
        self.fault_mode = mode
        self.fault_start = t
        self.health = GpuHealth.DEGRADING
        # 110–210 s from injection to death: the model must not memorise one number.
        self.time_to_failure = float(self.rng.uniform(110.0, 210.0))

    def drain(self) -> None:
        if self.health != GpuHealth.FAILED:
            self.health = GpuHealth.DRAINED

    def reset(self) -> None:
        self.health = GpuHealth.HEALTHY
        self.fault_mode = None
        self.fault_start = None
        self.time_to_failure = 0.0
        self.sbe_total = 0.0
        self.dbe_total = 0.0
        self.pcie_replays = 0.0
        self.xid_errors = 0.0
        self._transient_until = -1.0

    # -- Benign anomalies -----------------------------------------------------

    def _maybe_start_transient(self, t: float) -> None:
        """Scary-looking but harmless events. These are what create false positives."""
        if t < self._transient_until:
            return
        # ~1.5% chance per sample
        if self.rng.random() > 0.015:
            return
        kind = self.rng.choice(
            ["workload_phase", "ambient_spike", "sbe_burst"], p=[0.5, 0.3, 0.2]
        )
        self._transient_kind = str(kind)
        self._transient_until = t + float(self.rng.uniform(20.0, 60.0))
        self._transient_mag = float(self.rng.uniform(0.5, 1.0))

        if kind == "sbe_burst":
            # A cosmic-ray / transient burst: SBEs jump, but they are corrected,
            # the rate does NOT accelerate, and no DBE ever follows.
            self.sbe_total += float(self.rng.integers(30, 160))

    def _transient_offsets(self, t: float) -> tuple[float, float, float]:
        """Returns (core_temp_delta, mem_temp_delta, power_delta)."""
        if t >= self._transient_until:
            return 0.0, 0.0, 0.0
        m = self._transient_mag
        if self._transient_kind == "workload_phase":
            return 4.0 * m, 5.0 * m, 14.0 * m
        if self._transient_kind == "ambient_spike":
            # Whole-card temperature rise with no error activity at all.
            return 6.5 * m, 6.0 * m, 2.0 * m
        return 0.0, 0.0, 0.0

    # -- Fault progression ----------------------------------------------------

    def _progress(self, t: float) -> float:
        """0.0 at injection → 1.0 at death."""
        if self.fault_start is None or self.time_to_failure <= 0:
            return 0.0
        return float(np.clip((t - self.fault_start) / self.time_to_failure, 0.0, 1.0))

    def _apply_ecc_fault(self, p: float, dt: float, s: dict) -> None:
        """Degrading memory bank.

        SBE rate grows exponentially through the whole ramp; DBEs only begin
        around 55% of the way to death. The accelerating SBE *slope* is the
        signal that buys the lead time — the DBE is already too late.
        """
        # SBE rate climbs from baseline to ~40/s
        sbe_rate = self._baseline_sbe_rate + 40.0 * (p ** 2.6)
        self.sbe_total += float(self.rng.poisson(max(sbe_rate * dt, 0.0)))

        if p > 0.55:
            dbe_rate = 2.2 * ((p - 0.55) / 0.45) ** 2.2
            self.dbe_total += float(self.rng.poisson(max(dbe_rate * dt, 0.0)))

        # Failing memory heats locally, then the core follows more weakly.
        s["mem_temp"] += 15.0 * (p ** 1.5)
        s["core_temp"] += 5.0 * (p ** 1.8)

        # Retry traffic costs bandwidth: memory clock sags late in the ramp.
        if p > 0.7:
            s["mem_clock"] *= 1.0 - 0.16 * ((p - 0.7) / 0.3)
        if p > 0.8:
            self.xid_errors += float(self.rng.random() < 0.25 * dt)

    def _apply_thermal_fault(self, p: float, dt: float, s: dict) -> None:
        """Cooling degradation — fan or thermal-paste failure."""
        s["core_temp"] += 22.0 * (p ** 1.3)
        s["mem_temp"] += 18.0 * (p ** 1.3)

        # Above ~75 °C memory error rate rises exponentially with temperature.
        if s["mem_temp"] > 75.0:
            excess = s["mem_temp"] - 75.0
            self.sbe_total += float(self.rng.poisson(max(0.05 * (excess ** 1.7) * dt, 0)))

        # Hardware protects itself: clocks drop hard past the throttle point.
        if s["core_temp"] > THROTTLE_TEMP:
            over = s["core_temp"] - THROTTLE_TEMP
            s["sm_clock"] *= max(0.45, 1.0 - 0.030 * over)
            s["power"] *= max(0.55, 1.0 - 0.020 * over)
        if p > 0.85:
            self.xid_errors += float(self.rng.random() < 0.3 * dt)

    def _apply_power_fault(self, p: float, dt: float, s: dict) -> None:
        """Failing VRM / unstable power delivery."""
        s["power"] += float(self.rng.normal(0, 16.0 * p))          # erratic draw
        s["sm_clock"] *= 1.0 - 0.22 * (p ** 1.6)                    # clock instability
        s["sm_clock"] += float(self.rng.normal(0, 90.0 * p))        # jitter
        self.pcie_replays += float(self.rng.poisson(max(5.0 * (p ** 2.2) * dt, 0)))
        s["core_temp"] += 4.0 * p
        if p > 0.8:
            self.xid_errors += float(self.rng.random() < 0.2 * dt)

    # -- Sampling -------------------------------------------------------------

    def sample(self, t: float, dt: float) -> GpuSample:
        if self.health == GpuHealth.DRAINED:
            return self._dead_sample(t, GpuHealth.DRAINED)

        p = self._progress(t)
        if self.health == GpuHealth.DEGRADING and p >= 1.0:
            self.health = GpuHealth.FAILED
        if self.health == GpuHealth.FAILED:
            return self._dead_sample(t, GpuHealth.FAILED)

        self._maybe_start_transient(t)

        base = LOADED if self.loaded else IDLE
        s = dict(base)
        s["core_temp"] += self._temp_bias
        s["mem_temp"] += self._temp_bias
        s["power"] += self._power_bias

        # Slow, harmless breathing of a real training loop
        drift = np.sin(t / 45.0 + self._phase)
        s["core_temp"] += 1.6 * drift
        s["power"] += 7.0 * drift

        dc, dm, dp = self._transient_offsets(t)
        s["core_temp"] += dc
        s["mem_temp"] += dm
        s["power"] += dp

        # Baseline corrected-error trickle on every healthy GPU
        self.sbe_total += float(self.rng.poisson(max(self._baseline_sbe_rate * dt, 0)))

        if self.health == GpuHealth.DEGRADING and self.fault_mode:
            {
                FaultMode.ECC_MEMORY: self._apply_ecc_fault,
                FaultMode.THERMAL_RUNAWAY: self._apply_thermal_fault,
                FaultMode.POWER_INSTABILITY: self._apply_power_fault,
            }[self.fault_mode](p, dt, s)

        # Sensor noise
        s["core_temp"] += self.rng.normal(0, 0.45)
        s["mem_temp"] += self.rng.normal(0, 0.55)
        s["power"] += self.rng.normal(0, 2.2)
        s["sm_clock"] += self.rng.normal(0, 12.0)
        s["mem_clock"] += self.rng.normal(0, 20.0)

        util = 0.0 if not self.loaded else float(np.clip(
            LOADED_UTIL_MEAN + self.rng.normal(0, LOADED_UTIL_SD), 0, 100))
        mem_util = 0.0 if not self.loaded else float(np.clip(
            LOADED_MEM_UTIL_MEAN + self.rng.normal(0, LOADED_MEM_UTIL_SD), 0, 100))
        fb_used = 0.0 if not self.loaded else float(np.clip(9400 + self.rng.normal(0, 220), 0, 16376))

        stf = None
        if self.health == GpuHealth.DEGRADING and self.fault_start is not None:
            stf = max(0.0, self.time_to_failure - (t - self.fault_start))

        return GpuSample(
            gpu_id=self.gpu_id,
            timestamp=time.time(),
            DCGM_FI_DEV_GPU_TEMP=float(np.clip(s["core_temp"], 20, 105)),
            DCGM_FI_DEV_MEMORY_TEMP=float(np.clip(s["mem_temp"], 20, 110)),
            DCGM_FI_DEV_POWER_USAGE=float(np.clip(s["power"], 5, POWER_CAP * 1.15)),
            DCGM_FI_DEV_SM_CLOCK=float(np.clip(s["sm_clock"], 210, 2100)),
            DCGM_FI_DEV_MEM_CLOCK=float(np.clip(s["mem_clock"], 405, 8000)),
            DCGM_FI_DEV_GPU_UTIL=util,
            DCGM_FI_DEV_MEM_COPY_UTIL=mem_util,
            DCGM_FI_DEV_FB_USED=fb_used,
            DCGM_FI_DEV_ECC_SBE_VOL_TOTAL=self.sbe_total,
            DCGM_FI_DEV_ECC_DBE_VOL_TOTAL=self.dbe_total,
            DCGM_FI_DEV_PCIE_REPLAY_COUNTER=self.pcie_replays,
            DCGM_FI_DEV_XID_ERRORS=self.xid_errors,
            health=self.health,
            fault_mode=self.fault_mode,
            seconds_to_failure=stf,
        )

    def _dead_sample(self, t: float, health: GpuHealth) -> GpuSample:
        """A failed or drained GPU reports nothing useful — counters freeze."""
        return GpuSample(
            gpu_id=self.gpu_id,
            timestamp=time.time(),
            DCGM_FI_DEV_GPU_TEMP=float(IDLE["core_temp"]),
            DCGM_FI_DEV_MEMORY_TEMP=float(IDLE["mem_temp"]),
            DCGM_FI_DEV_POWER_USAGE=float(IDLE["power"]),
            DCGM_FI_DEV_SM_CLOCK=0.0 if health == GpuHealth.FAILED else float(IDLE["sm_clock"]),
            DCGM_FI_DEV_MEM_CLOCK=0.0 if health == GpuHealth.FAILED else float(IDLE["mem_clock"]),
            DCGM_FI_DEV_GPU_UTIL=0.0,
            DCGM_FI_DEV_MEM_COPY_UTIL=0.0,
            DCGM_FI_DEV_FB_USED=0.0,
            DCGM_FI_DEV_ECC_SBE_VOL_TOTAL=self.sbe_total,
            DCGM_FI_DEV_ECC_DBE_VOL_TOTAL=self.dbe_total,
            DCGM_FI_DEV_PCIE_REPLAY_COUNTER=self.pcie_replays,
            DCGM_FI_DEV_XID_ERRORS=self.xid_errors,
            health=health,
            fault_mode=self.fault_mode,
            seconds_to_failure=0.0 if health == GpuHealth.FAILED else None,
        )


class SyntheticSource(TelemetrySource):
    """Live synthetic cluster. Drop-in replacement for `DcgmSource`."""

    def __init__(self, gpu_count: int | None = None, seed: int | None = None):
        self.gpu_count = gpu_count or settings.gpu_count
        self.rng = np.random.default_rng(seed)
        self._start = time.monotonic()
        self._last_t = 0.0
        self.gpus = {
            i: GpuFaultModel(i, np.random.default_rng(self.rng.integers(1 << 31)))
            for i in range(self.gpu_count)
        }

    def gpu_ids(self) -> list[int]:
        return sorted(self.gpus)

    def read(self) -> ClusterSnapshot:
        t = time.monotonic() - self._start
        dt = max(t - self._last_t, 1e-3)
        self._last_t = t
        return ClusterSnapshot(
            timestamp=time.time(),
            samples=[g.sample(t, dt) for g in self.gpus.values()],
        )

    def inject_fault(self, gpu_id: int, mode: FaultMode) -> bool:
        gpu = self.gpus.get(gpu_id)
        if gpu is None or gpu.health is not GpuHealth.HEALTHY:
            return False
        gpu.inject(time.monotonic() - self._start, mode)
        return True

    def mark_drained(self, gpu_id: int) -> None:
        if gpu := self.gpus.get(gpu_id):
            gpu.drain()

    def reset(self) -> None:
        for gpu in self.gpus.values():
            gpu.reset()
        self._start = time.monotonic()
        self._last_t = 0.0
