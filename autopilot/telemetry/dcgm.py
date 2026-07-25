"""Real GPU telemetry via `dcgm-exporter` → Prometheus.

This is the swap target. Set `AUTOPILOT_TELEMETRY_SOURCE=dcgm` and every layer
above this file — features, model, controller, dashboard, portal — runs
unchanged against real hardware.

Requirements on the target machine (see research_kimi.md):
  * KVM-virtualised VM with root (containers without systemd will not work)
  * ECC-capable professional GPU (RTX A4000 / A100 — GeForce has no ECC fields)
  * `nv-hostengine` running in standalone mode
  * `dcgm-exporter` scraped by Prometheus

Setup is automated by `scripts/setup-real-gpu.sh`.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import time

import httpx

from ..config import settings
from .base import (
    SIGNAL_FIELDS,
    ClusterSnapshot,
    FaultMode,
    GpuHealth,
    GpuSample,
    TelemetrySource,
)

log = logging.getLogger(__name__)

#: `dcgmi test --inject` field IDs.
#: 319 = DCGM_FI_DEV_ECC_DBE_VOL_TOTAL (double-bit ECC — the demo fault)
#: 230 = DCGM_FI_DEV_XID_ERRORS
INJECT_FIELDS: dict[FaultMode, tuple[int, int]] = {
    FaultMode.ECC_MEMORY: (319, 4),
    FaultMode.THERMAL_RUNAWAY: (150, 95),      # DCGM_FI_DEV_GPU_TEMP → 95 °C
    FaultMode.POWER_INSTABILITY: (155, 250),   # DCGM_FI_DEV_POWER_USAGE → 250 W
}


class DcgmSource(TelemetrySource):
    """Reads dcgm-exporter metrics out of Prometheus."""

    def __init__(self, prometheus_url: str | None = None, gpu_count: int | None = None):
        self.prometheus_url = (prometheus_url or settings.prometheus_url).rstrip("/")
        self.expected_gpus = gpu_count or settings.gpu_count
        self._client = httpx.Client(timeout=5.0)
        self._drained: set[int] = set()
        self._ids: list[int] = []

    # -- Prometheus -----------------------------------------------------------

    def _query(self, metric: str) -> dict[int, float]:
        """Instant query → {gpu_id: value}. Missing metrics yield {}."""
        try:
            r = self._client.get(
                f"{self.prometheus_url}/api/v1/query", params={"query": metric}
            )
            r.raise_for_status()
            payload = r.json()
        except Exception as exc:  # noqa: BLE001 — degraded telemetry must not crash the loop
            log.warning("Prometheus query failed for %s: %s", metric, exc)
            return {}

        if payload.get("status") != "success":
            return {}

        out: dict[int, float] = {}
        for series in payload["data"]["result"]:
            raw = series["metric"].get("gpu") or series["metric"].get("GPU_I_ID")
            if raw is None:
                continue
            try:
                out[int(raw)] = float(series["value"][1])
            except (ValueError, TypeError):
                continue
        return out

    def gpu_ids(self) -> list[int]:
        if not self._ids:
            found = self._query("DCGM_FI_DEV_GPU_TEMP")
            self._ids = sorted(found) or list(range(self.expected_gpus))
        return self._ids

    def read(self) -> ClusterSnapshot:
        readings = {field: self._query(field) for field in SIGNAL_FIELDS}
        now = time.time()

        samples = []
        for gid in self.gpu_ids():
            kwargs = {
                field: values[gid]
                for field, values in readings.items()
                if gid in values
            }
            health = GpuHealth.DRAINED if gid in self._drained else GpuHealth.HEALTHY
            samples.append(GpuSample(gpu_id=gid, timestamp=now, health=health, **kwargs))

        return ClusterSnapshot(timestamp=now, samples=samples)

    # -- Fault injection ------------------------------------------------------

    def inject_fault(self, gpu_id: int, mode: FaultMode) -> bool:
        """`dcgmi test --inject --gpuid N -f <field> -v <value>`.

        Needs root and a running `nv-hostengine` in standalone mode.
        """
        if shutil.which("dcgmi") is None:
            log.error("dcgmi not found — cannot inject on real hardware")
            return False

        field, value = INJECT_FIELDS[mode]
        cmd = [
            "dcgmi", "test", "--inject",
            "--gpuid", str(gpu_id),
            "-f", str(field),
            "-v", str(value),
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        except (subprocess.SubprocessError, OSError) as exc:
            log.error("dcgmi injection failed: %s", exc)
            return False

        if res.returncode != 0:
            log.error("dcgmi injection failed: %s", res.stderr.strip())
            return False

        log.info("Injected %s into GPU %d (field %d = %d)", mode.value, gpu_id, field, value)
        return True

    def mark_drained(self, gpu_id: int) -> None:
        self._drained.add(gpu_id)

    def reset(self) -> None:
        self._drained.clear()


def build_source(kind: str | None = None) -> TelemetrySource:
    """Construct the configured telemetry source. The single swap point."""
    from .synthetic import SyntheticSource

    kind = kind or settings.telemetry_source
    if kind == "dcgm":
        log.info("Telemetry: DCGM via Prometheus at %s", settings.prometheus_url)
        return DcgmSource()
    log.info("Telemetry: synthetic fault simulator (%d GPUs)", settings.gpu_count)
    return SyntheticSource()
