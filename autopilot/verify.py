"""End-to-end verification of the control loop.

Runs the real engine with the real model, injects a fault, and asserts the
cluster heals itself. This is the test that proves the claim.

Run: python -m autopilot.verify
"""

from __future__ import annotations

import logging
import sys
import time

from .config import settings
from .controller.engine import ControlEngine
from .model.scorer import Scorer
from .orchestrator.simulated import SimulatedOrchestrator
from .store.db import Store
from .telemetry.base import FaultMode
from .telemetry.synthetic import SyntheticSource

TIMEOUT_S = 300


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="  %(message)s")
    logging.getLogger("autopilot").setLevel(logging.INFO)

    print("\n" + "=" * 64)
    print("  AUTOPILOT — end-to-end verification")
    print("=" * 64)

    store = Store(settings.db_path.parent / "verify.db")
    store.clear_runtime()

    telemetry = SyntheticSource(seed=7)
    orchestrator = SimulatedOrchestrator()
    scorer = Scorer()
    engine = ControlEngine(telemetry, scorer, orchestrator, store)
    engine._seed_jobs()
    engine.start()

    target = 0
    job = orchestrator.job_on_gpu(target)
    print(f"\n  Cluster: {settings.gpu_count} GPUs, job '{job.name}' on GPU-{target}")

    print("  Warming up feature windows…")
    warm_deadline = time.time() + 60
    while time.time() < warm_deadline:
        view = engine.gpus.get(target)
        if view and not view.prediction.warming_up:
            break
        time.sleep(1)
    else:
        print("  ✗ FAIL — scorer never left warm-up")
        engine.stop()
        return 1

    print("  ✓ Telemetry flowing, model scoring live\n")
    print(f"  Injecting ECC memory fault into GPU-{target}…")
    injected_at = time.time()
    if not engine.inject_fault(target, FaultMode.ECC_MEMORY):
        print("  ✗ FAIL — injection rejected")
        engine.stop()
        return 1

    detected_at = healed_at = None
    peak_prob = 0.0
    countdown_at_detect = None
    deadline = time.time() + TIMEOUT_S

    while time.time() < deadline:
        view = engine.gpus.get(target)
        if view:
            peak_prob = max(peak_prob, view.prediction.probability)
            if detected_at is None and view.prediction.above_threshold:
                detected_at = time.time()
                countdown_at_detect = view.prediction.countdown_s
                print(f"  ✓ DETECTED at +{detected_at - injected_at:.0f}s "
                      f"— P={view.prediction.probability:.2f}, "
                      f"countdown ~{countdown_at_detect:.0f}s"
                      if countdown_at_detect else "")
            if view.status == "drained" and healed_at is None:
                healed_at = time.time()
                break
        time.sleep(0.5)

    if detected_at is None:
        print(f"  ✗ FAIL — never detected (peak P={peak_prob:.2f})")
        engine.stop()
        return 1
    if healed_at is None:
        print("  ✗ FAIL — detected but never healed")
        engine.stop()
        return 1

    moved = orchestrator.job_on_gpu(target)
    all_jobs = orchestrator.jobs()
    migrated = [j for j in all_jobs if j.migrations > 0]

    print(f"  ✓ HEALED at +{healed_at - injected_at:.0f}s")
    print(f"  ✓ GPU-{target} drained: {moved is None}")
    if migrated:
        j = migrated[0]
        print(f"  ✓ Job '{j.name}' now on GPU-{j.gpu_id} (state={j.state.value})")

    time.sleep(2)  # let the narrator finish
    incidents = store.incidents(1)
    actions = store.recent_actions(10)
    impact = store.impact_summary()

    print("\n" + "-" * 64)
    print(f"  Lead time (predicted)   ~{countdown_at_detect:.0f}s"
          if countdown_at_detect else "  Lead time: n/a")
    print(f"  Detection latency       {detected_at - injected_at:.1f}s after injection")
    print(f"  MTTR (detect → healed)  {healed_at - detected_at:.1f}s")
    print(f"  Peak probability        {peak_prob:.2f}")
    print(f"  Audit log entries       {len(actions)}")
    print(f"  GPU-hours saved         {impact['gpu_hours_saved']}")

    if incidents and incidents[0].get("narrative"):
        print("\n  Incident report:")
        for line in _wrap(incidents[0]["narrative"], 60):
            print(f"    {line}")

    mttr = healed_at - detected_at
    print("\n" + "=" * 64)
    ok = mttr < 120
    print(f"  {'✓ PASS' if ok else '✗ FAIL'} — predicted, decided, and healed"
          f" autonomously in {mttr:.1f}s"
          + ("" if ok else "  (exceeds the <2 min claim)"))
    print("=" * 64 + "\n")

    engine.stop()
    store.close()
    return 0 if ok else 1


def _wrap(text: str, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


if __name__ == "__main__":
    sys.exit(main())
