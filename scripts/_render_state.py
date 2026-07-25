"""Render a cluster-state snapshot for the terminal. Reads JSON on stdin.

Used by scripts/watch.sh so the testing guide can show cluster state without
burying a page of Python inside a shell one-liner.
"""

import json
import sys

GREEN, RED, YELLOW, CYAN, GREY, RESET = (
    "\033[32m", "\033[31m", "\033[33m", "\033[36m", "\033[90m", "\033[0m"
)

CLUSTER_ICON = {
    "healthy": GREEN + "●" + RESET,
    "healing": YELLOW + "◐" + RESET,
    "degraded": RED + "✖" + RESET,
}
STATUS_COLOUR = {
    "healthy": GREEN, "at_risk": RED, "draining": YELLOW,
    "drained": CYAN, "failed": GREY,
}


def main() -> int:
    try:
        state = json.load(sys.stdin)
    except Exception:
        print("  bad response from the API")
        return 1

    mode = state["mode"]
    impact = state["impact"]
    icon = CLUSTER_ICON.get(state["cluster_status"], "?")

    print()
    print(
        "  {}  CLUSTER {}   telemetry={}  orchestrator={}  mode={}".format(
            icon,
            state["cluster_status"].upper(),
            mode["telemetry"],
            mode["orchestrator"].upper(),
            mode["control"],
        )
    )
    print(
        "     healed={}  mean MTTR={}s  mean lead={}s  GPU-hours saved={}".format(
            impact["incidents_healed"],
            impact["mean_mttr_s"],
            impact["mean_lead_time_s"],
            impact["gpu_hours_saved"],
        )
    )
    print()

    for gpu in state["gpus"]:
        pred = gpu["prediction"]
        sig = gpu["signals"]
        colour = STATUS_COLOUR.get(gpu["status"], "")

        filled = int(min(pred["probability"], 1.0) * 20)
        bar = "█" * filled + "·" * (20 - filled)

        countdown = ""
        if pred["countdown_s"] is not None:
            countdown = "  fails in ~{:.0f}s".format(pred["countdown_s"])
        warming = "  (warming up)" if pred["warming_up"] else ""
        job = gpu["job"]["name"] if gpu["job"] else "—"

        print(
            "  GPU-{}  {}{:<9}{} [{}] {:5.1f}%{}{}".format(
                gpu["gpu_id"], colour, gpu["status"], RESET, bar,
                pred["probability"] * 100, countdown, warming,
            )
        )
        print(
            "          {:.0f}°C core  {:.0f}°C mem  SBE {:.0f}  DBE {:.0f}   {}".format(
                sig["DCGM_FI_DEV_GPU_TEMP"],
                sig["DCGM_FI_DEV_MEMORY_TEMP"],
                sig["DCGM_FI_DEV_ECC_SBE_VOL_TOTAL"],
                sig["DCGM_FI_DEV_ECC_DBE_VOL_TOTAL"],
                job,
            )
        )

    for pending in state["pending_approvals"]:
        gid = pending["gpu_id"]
        print()
        print("  {}⚠ GPU-{} awaiting approval:{} {}".format(
            YELLOW, gid, RESET, pending["reason"]))
        print("     approve with:  curl -sX POST localhost:8000/api/approve/{}".format(gid))

    return 0


if __name__ == "__main__":
    sys.exit(main())
