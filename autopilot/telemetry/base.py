"""Telemetry contract.

`GpuSample` mirrors the real DCGM field names deliberately. When the synthetic
source is swapped for `dcgm-exporter`, every consumer downstream — features,
model, controller, UI — keeps working unchanged, because they only ever see
this dataclass.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import Enum


class GpuHealth(str, Enum):
    HEALTHY = "healthy"
    DEGRADING = "degrading"
    FAILED = "failed"
    DRAINED = "drained"


class FaultMode(str, Enum):
    """Fault classes we can inject. ECC is the on-stage demo."""

    ECC_MEMORY = "ecc_memory"
    THERMAL_RUNAWAY = "thermal_runaway"
    POWER_INSTABILITY = "power_instability"


#: Signals fed to the model. Names match DCGM field identifiers exactly.
SIGNAL_FIELDS: tuple[str, ...] = (
    "DCGM_FI_DEV_GPU_TEMP",
    "DCGM_FI_DEV_MEMORY_TEMP",
    "DCGM_FI_DEV_POWER_USAGE",
    "DCGM_FI_DEV_SM_CLOCK",
    "DCGM_FI_DEV_MEM_CLOCK",
    "DCGM_FI_DEV_GPU_UTIL",
    "DCGM_FI_DEV_MEM_COPY_UTIL",
    "DCGM_FI_DEV_FB_USED",
    "DCGM_FI_DEV_ECC_SBE_VOL_TOTAL",
    "DCGM_FI_DEV_ECC_DBE_VOL_TOTAL",
    "DCGM_FI_DEV_PCIE_REPLAY_COUNTER",
    "DCGM_FI_DEV_XID_ERRORS",
)


@dataclass
class GpuSample:
    """One telemetry reading from one GPU at one instant."""

    gpu_id: int
    timestamp: float

    # Thermal
    DCGM_FI_DEV_GPU_TEMP: float = 45.0          # °C, core
    DCGM_FI_DEV_MEMORY_TEMP: float = 42.0       # °C, HBM/GDDR

    # Power & clocks
    DCGM_FI_DEV_POWER_USAGE: float = 60.0       # W
    DCGM_FI_DEV_SM_CLOCK: float = 1560.0        # MHz
    DCGM_FI_DEV_MEM_CLOCK: float = 6500.0       # MHz

    # Utilisation
    DCGM_FI_DEV_GPU_UTIL: float = 0.0           # %
    DCGM_FI_DEV_MEM_COPY_UTIL: float = 0.0      # %
    DCGM_FI_DEV_FB_USED: float = 0.0            # MiB

    # Error counters (monotonic, as DCGM reports them)
    DCGM_FI_DEV_ECC_SBE_VOL_TOTAL: float = 0.0  # single-bit: corrected, common
    DCGM_FI_DEV_ECC_DBE_VOL_TOTAL: float = 0.0  # double-bit: uncorrectable, fatal
    DCGM_FI_DEV_PCIE_REPLAY_COUNTER: float = 0.0
    DCGM_FI_DEV_XID_ERRORS: float = 0.0

    # Ground truth — synthetic source only; never a model input.
    health: GpuHealth = GpuHealth.HEALTHY
    fault_mode: FaultMode | None = None
    seconds_to_failure: float | None = None

    def signals(self) -> dict[str, float]:
        return {f: float(getattr(self, f)) for f in SIGNAL_FIELDS}

    def to_dict(self) -> dict:
        d = asdict(self)
        d["health"] = self.health.value
        d["fault_mode"] = self.fault_mode.value if self.fault_mode else None
        return d


@dataclass
class ClusterSnapshot:
    """All GPUs at one instant."""

    timestamp: float = field(default_factory=time.time)
    samples: list[GpuSample] = field(default_factory=list)

    def by_id(self, gpu_id: int) -> GpuSample | None:
        return next((s for s in self.samples if s.gpu_id == gpu_id), None)


class TelemetrySource(ABC):
    """Anything that can produce GPU telemetry.

    Two implementations exist: `SyntheticSource` (fault simulator, used for the
    demo) and `DcgmSource` (real `dcgm-exporter` via Prometheus). They are
    interchangeable — `AUTOPILOT_TELEMETRY_SOURCE` picks one.
    """

    @abstractmethod
    def read(self) -> ClusterSnapshot:
        """Current telemetry for every GPU."""

    @abstractmethod
    def gpu_ids(self) -> list[int]:
        ...

    def inject_fault(self, gpu_id: int, mode: FaultMode) -> bool:
        """Begin a fault on `gpu_id`.

        Synthetic: starts a degradation curve.
        DCGM: shells out to `dcgmi test --inject -f 319 -v 4`.
        """
        raise NotImplementedError

    def mark_drained(self, gpu_id: int) -> None:
        """Told by the controller that this GPU was taken out of service."""

    def reset(self) -> None:
        """Return every GPU to healthy. Makes the demo re-runnable on command."""
