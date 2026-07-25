"""Derive healthy-GPU operating characteristics from the MIT Supercloud dataset.

The simulator's *healthy* baselines should not be numbers we invented. This
script reads real `nvidia-smi` telemetry from a production GPU cluster and
extracts the idle/loaded operating points the simulator uses as its starting
condition.

Dataset
    The MIT Supercloud Dataset — anonymised scheduler logs and GPU/CPU time
    series from MIT's Supercloud cluster (NVIDIA V100 nodes).
    s3://mit-supercloud-dataset/datacenter-challenge/202201/gpu/
    Licence: CC BY-NC-ND 4.0

    Samsi, S., Weiss, M., Bestor, D., et al. "The MIT Supercloud Dataset."
    2021 IEEE High Performance Extreme Computing Conference (HPEC). IEEE, 2021.

What this does NOT give us: failure labels. Supercloud is healthy-operation
telemetry, so it grounds the baseline the simulator degrades *from* — the
degradation curves themselves still come from documented failure physics.
That split is stated plainly in the README rather than blurred.

Run:  python -m autopilot.data.supercloud
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

from ..config import ROOT

SUPERCLOUD_DIR = ROOT / "data" / "supercloud"
PROFILE_PATH = ROOT / "data" / "supercloud_profile.json"

#: Supercloud column -> the DCGM field it corresponds to.
COLUMN_MAP = {
    "temperature_gpu": "DCGM_FI_DEV_GPU_TEMP",
    "temperature_memory": "DCGM_FI_DEV_MEMORY_TEMP",
    "power_draw_W": "DCGM_FI_DEV_POWER_USAGE",
    "utilization_gpu_pct": "DCGM_FI_DEV_GPU_UTIL",
    "utilization_memory_pct": "DCGM_FI_DEV_MEM_COPY_UTIL",
    "memory_used_MiB": "DCGM_FI_DEV_FB_USED",
}

#: A GPU is "loaded" above this utilisation; below it we treat it as idle.
LOAD_THRESHOLD_PCT = 50.0


def _summarise(values: list[float]) -> dict:
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 2),
        "std": round(statistics.pstdev(values), 2) if len(values) > 1 else 0.0,
        "p05": round(ordered[int(0.05 * (len(ordered) - 1))], 2),
        "p50": round(statistics.median(values), 2),
        "p95": round(ordered[int(0.95 * (len(ordered) - 1))], 2),
        "min": round(ordered[0], 2),
        "max": round(ordered[-1], 2),
    }


def analyse(directory: Path | None = None) -> dict:
    directory = directory or SUPERCLOUD_DIR
    files = sorted(directory.glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No Supercloud CSVs in {directory}. Fetch a sample with:\n"
            "  scripts/fetch-supercloud.sh"
        )

    idle: dict[str, list[float]] = {c: [] for c in COLUMN_MAP}
    loaded: dict[str, list[float]] = {c: [] for c in COLUMN_MAP}
    rows_read = 0

    for path in files:
        with path.open(newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    util = float(row["utilization_gpu_pct"])
                except (KeyError, ValueError):
                    continue
                bucket = loaded if util >= LOAD_THRESHOLD_PCT else idle
                for column in COLUMN_MAP:
                    try:
                        bucket[column].append(float(row[column]))
                    except (KeyError, ValueError, TypeError):
                        pass
                rows_read += 1

    profile = {
        "source": "MIT Supercloud Dataset (datacenter-challenge/202201/gpu)",
        "citation": (
            "Samsi, S., Weiss, M., Bestor, D., et al. 'The MIT Supercloud "
            "Dataset.' 2021 IEEE High Performance Extreme Computing "
            "Conference (HPEC). IEEE, 2021."
        ),
        "licence": "CC BY-NC-ND 4.0",
        "files_analysed": [p.name for p in files],
        "rows_analysed": rows_read,
        "load_threshold_pct": LOAD_THRESHOLD_PCT,
        "idle": {COLUMN_MAP[c]: _summarise(v) for c, v in idle.items() if v},
        "loaded": {COLUMN_MAP[c]: _summarise(v) for c, v in loaded.items() if v},
        "note": (
            "Healthy-operation telemetry only — this dataset contains no "
            "failure labels. It grounds the simulator's baseline operating "
            "point; degradation curves come from documented failure physics."
        ),
    }
    return profile


def main() -> None:
    profile = analyse()
    PROFILE_PATH.write_text(json.dumps(profile, indent=2))

    print("\n" + "=" * 66)
    print("  Real GPU operating characteristics — MIT Supercloud Dataset")
    print("=" * 66)
    print(f"  {len(profile['files_analysed'])} job traces · "
          f"{profile['rows_analysed']:,} samples\n")

    for state in ("idle", "loaded"):
        block = profile.get(state, {})
        if not block:
            continue
        n = next(iter(block.values()))["n"]
        print(f"  {state.upper()}  ({n:,} samples)")
        for field, stats in block.items():
            print(f"    {field:<32} p05 {stats['p05']:>7}  "
                  f"median {stats['p50']:>7}  p95 {stats['p95']:>7}")
        print()

    print("=" * 66)
    print(f"  Saved → {PROFILE_PATH.relative_to(ROOT)}")
    print("=" * 66 + "\n")


if __name__ == "__main__":
    main()
