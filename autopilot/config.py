"""Central configuration. Every mode switch in Autopilot lives here.

The design rule: the *only* thing that changes between the synthetic demo and a
real GPU cluster is which telemetry source and which orchestrator get
constructed. Everything downstream — features, model, controller, API, UI — is
identical code on both paths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AUTOPILOT_", env_file=".env", extra="ignore"
    )

    # --- Mode switches (the swap points) -------------------------------------
    telemetry_source: Literal["synthetic", "dcgm"] = "synthetic"
    orchestrator: Literal["simulated", "kubernetes"] = "simulated"
    control_mode: Literal["autonomous", "recommend_only"] = "autonomous"

    # --- Cluster shape -------------------------------------------------------
    gpu_count: int = 4
    gpu_model: str = "NVIDIA RTX A4000"

    # --- Timing --------------------------------------------------------------
    sample_interval_s: float = 2.0
    """Telemetry + scoring cadence. Committed publicly as 'every 2 seconds'."""

    horizon_s: float = 90.0
    """Prediction horizon: P(this GPU fails within the next `horizon_s`)."""

    feature_window_s: float = 30.0
    """Trailing window used to compute lag / slope / volatility features."""

    # --- Decision policy -----------------------------------------------------
    decision_threshold: float = 0.60
    """Calibrated probability above which the controller acts."""

    consecutive_hits_required: int = 2
    """Hysteresis: N consecutive breaches before acting. Kills single-sample flapping."""

    action_cooldown_s: float = 60.0
    """Minimum gap between actions on the same GPU."""

    # --- Real-cluster connection details -------------------------------------
    prometheus_url: str = "http://localhost:9090"
    k8s_namespace: str = "autopilot"
    k8s_gpu_node_label: str = "autopilot.gpu/id"

    # --- Narrator ------------------------------------------------------------
    narrator_enabled: bool = True
    narrator_model: str = "claude-sonnet-5"
    narrator_timeout_s: float = 12.0

    # --- Storage -------------------------------------------------------------
    db_path: Path = DATA_DIR / "autopilot.db"
    model_path: Path = MODEL_DIR / "failure_model.joblib"
    metrics_path: Path = MODEL_DIR / "metrics.json"

    # --- API -----------------------------------------------------------------
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    @property
    def horizon_samples(self) -> int:
        return max(1, round(self.horizon_s / self.sample_interval_s))

    @property
    def window_samples(self) -> int:
        return max(2, round(self.feature_window_s / self.sample_interval_s))

    def telemetry_label(self) -> str:
        """Shown in the UI. We never hide which mode is running."""
        return "SYNTHETIC" if self.telemetry_source == "synthetic" else "DCGM (LIVE)"

    def orchestrator_label(self) -> str:
        return "SIMULATED" if self.orchestrator == "simulated" else "KUBERNETES (LIVE)"


settings = Settings()

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
