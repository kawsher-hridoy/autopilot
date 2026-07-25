"""Training-data generation.

Episodes are simulated at high speed with the same `GpuFaultModel` that drives
the live demo, so there is no train/serve skew.

Two decisions here carry the honesty of every number we report:

1. **Split by episode, never by row.** Consecutive samples from one GPU are
   near-identical; a random row split leaks the answer across train/test and
   produces meaningless ~0.99 scores. Whole episodes go to one side or the
   other.

2. **Healthy episodes contain benign anomalies.** Thermal spikes, workload
   phase changes and SBE bursts appear in negatives. Without them the task
   collapses to "did anything move?" and any threshold would score perfectly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from ..config import settings
from ..features.pipeline import FeatureExtractor, feature_names
from ..telemetry.base import FaultMode, GpuHealth
from ..telemetry.synthetic import GpuFaultModel

log = logging.getLogger(__name__)

FAULT_MODES = [FaultMode.ECC_MEMORY, FaultMode.THERMAL_RUNAWAY, FaultMode.POWER_INSTABILITY]

#: How often each fault mode occurs, weighted to published field data rather
#: than sampled uniformly. Gupta, S. et al., "GPU Reliability in AI Clusters:
#: A Study of Failure Modes and Effects" (Sarcouncil J. Eng. & Computer
#: Sciences, 2025) reports telemetry from 1,250 GPUs across three NVIDIA
#: generations over 18 months:
#:
#:     thermal 31% · power delivery 22% · memory subsystem 18%
#:     (plus silicon defects 13%, firmware 10%, interconnect 6% — out of scope)
#:
#: Renormalised over the three modes we model: memory .25, thermal .44,
#: power .31. A uniform 1/3 split would over-represent memory faults and make
#: the ECC demo look more typical than it is.
FAULT_WEIGHTS = [0.25, 0.44, 0.31]


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    episode_ids: np.ndarray
    seconds_to_failure: np.ndarray
    feature_names: list[str]

    def __len__(self) -> int:
        return len(self.y)


def _simulate_episode(
    episode_id: int,
    rng: np.random.Generator,
    *,
    faulty: bool,
    dt: float,
    horizon_s: float,
) -> tuple[list[np.ndarray], list[int], list[float]]:
    """One GPU's life. Returns (features, labels, seconds_to_failure)."""
    gpu = GpuFaultModel(0, np.random.default_rng(rng.integers(1 << 31)))
    extractor = FeatureExtractor()

    # Warm-up before anything happens, so the model sees healthy baselines.
    warmup_s = float(rng.uniform(60.0, 140.0))
    inject_at = warmup_s if faulty else float("inf")
    # Healthy episodes run long enough to accumulate benign transients.
    total_s = warmup_s + (260.0 if faulty else float(rng.uniform(200.0, 340.0)))

    X: list[np.ndarray] = []
    y: list[int] = []
    stf: list[float] = []

    t = 0.0
    injected = False
    # Simulated wall-clock so feature timestamps advance correctly.
    base_ts = 1_700_000_000.0

    while t < total_s:
        if faulty and not injected and t >= inject_at:
            # Index selection, not rng.choice on the list — numpy coerces enum
            # members to str and the FaultMode dispatch then misses.
            mode = FAULT_MODES[int(rng.choice(len(FAULT_MODES), p=FAULT_WEIGHTS))]
            gpu.inject(t, mode)
            injected = True

        sample = gpu.sample(t, dt)
        sample.timestamp = base_ts + t

        if gpu.health is GpuHealth.FAILED:
            break

        feats = extractor.push(sample)
        if feats is not None:
            remaining = sample.seconds_to_failure
            label = int(remaining is not None and remaining <= horizon_s)
            X.append(feats)
            y.append(label)
            stf.append(remaining if remaining is not None else -1.0)

        t += dt

    return X, y, stf


def generate(
    n_healthy: int = 260,
    n_faulty: int = 260,
    seed: int = 42,
    dt: float | None = None,
    horizon_s: float | None = None,
) -> Dataset:
    """Build a labelled dataset from simulated episodes."""
    dt = dt or settings.sample_interval_s
    horizon_s = horizon_s or settings.horizon_s
    rng = np.random.default_rng(seed)

    X_all: list[np.ndarray] = []
    y_all: list[int] = []
    ep_all: list[int] = []
    stf_all: list[float] = []

    plan = [(i, False) for i in range(n_healthy)] + [
        (n_healthy + i, True) for i in range(n_faulty)
    ]

    for episode_id, faulty in plan:
        X, y, stf = _simulate_episode(
            episode_id, rng, faulty=faulty, dt=dt, horizon_s=horizon_s
        )
        X_all.extend(X)
        y_all.extend(y)
        stf_all.extend(stf)
        ep_all.extend([episode_id] * len(y))

    ds = Dataset(
        X=np.array(X_all, dtype=np.float32),
        y=np.array(y_all, dtype=np.int8),
        episode_ids=np.array(ep_all, dtype=np.int32),
        seconds_to_failure=np.array(stf_all, dtype=np.float32),
        feature_names=feature_names(),
    )
    log.info(
        "Generated %d samples from %d episodes (%.1f%% positive)",
        len(ds), len(plan), 100 * ds.y.mean(),
    )
    return ds


def split_by_episode(
    ds: Dataset, test_frac: float = 0.3, seed: int = 7
) -> tuple[Dataset, Dataset]:
    """Hold out whole episodes.

    This is the difference between an honest evaluation and a leaked one.
    """
    rng = np.random.default_rng(seed)
    episodes = np.unique(ds.episode_ids)
    rng.shuffle(episodes)

    n_test = max(1, int(len(episodes) * test_frac))
    test_eps = set(episodes[:n_test].tolist())

    mask = np.array([e in test_eps for e in ds.episode_ids])

    def subset(m: np.ndarray) -> Dataset:
        return Dataset(
            X=ds.X[m],
            y=ds.y[m],
            episode_ids=ds.episode_ids[m],
            seconds_to_failure=ds.seconds_to_failure[m],
            feature_names=ds.feature_names,
        )

    return subset(~mask), subset(mask)
