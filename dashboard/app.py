"""Autopilot operations dashboard.

The operator-facing view. Runs against the FastAPI backend so it always agrees
with the public portal.

Run: streamlit run dashboard/app.py
"""

from __future__ import annotations

import os
import time

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

API = os.environ.get("AUTOPILOT_API", "http://localhost:8000")

st.set_page_config(page_title="Autopilot — Cluster Operations", page_icon="🛰️", layout="wide")

STATUS_COLOR = {
    "healthy": "#22c55e",
    "at_risk": "#f59e0b",
    "draining": "#f97316",
    "drained": "#64748b",
    "failed": "#ef4444",
}

st.markdown("""
<style>
  .block-container { padding-top: 2rem; }
  .badge { display:inline-block; padding:.2rem .6rem; border-radius:6px;
           font-size:.72rem; font-weight:700; letter-spacing:.04em; }
  .gpu-card { border:1px solid #26303f; border-radius:12px; padding:.9rem 1rem;
              background:#0f1620; margin-bottom:.6rem; }
  .gpu-card b { color:#e2e8f0; }
  .healed { background:#052e16; border:1px solid #22c55e; color:#4ade80;
            padding:.9rem; border-radius:10px; font-weight:800;
            text-align:center; font-size:1.15rem; letter-spacing:.05em; }
  .countdown { font-size:1.75rem; font-weight:800; color:#f59e0b;
               font-variant-numeric:tabular-nums; text-align:center;
               margin-top:.4rem; }
</style>
""", unsafe_allow_html=True)


def api_get(path: str, default=None):
    try:
        r = httpx.get(f"{API}{path}", timeout=5.0)
        r.raise_for_status()
        return r.json()
    except Exception:
        return default


def api_post(path: str, payload: dict | None = None):
    try:
        r = httpx.post(f"{API}{path}", json=payload, timeout=15.0)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"{exc}")
        return None


state = api_get("/api/state")
if state is None:
    st.error(f"Cannot reach the Autopilot API at `{API}`.")
    st.code("uvicorn autopilot.api.server:app --port 8000", language="bash")
    st.stop()

mode = state["mode"]
gpus = state["gpus"]
impact = state["impact"]

# --- header ------------------------------------------------------------------

left, right = st.columns([3, 2])
with left:
    st.title("🛰️ Autopilot")
    st.caption("The self-healing GPU cluster — predict · decide · act · heal")
with right:
    tele_ok = mode["telemetry_raw"] == "dcgm"
    orch_ok = mode["orchestrator"] == "kubernetes"
    st.markdown(
        f"""
        <div style="text-align:right; padding-top:1.2rem">
          <span class="badge" style="background:{'#052e16' if tele_ok else '#422006'};
            color:{'#4ade80' if tele_ok else '#fbbf24'}">
            TELEMETRY: {mode['telemetry']}</span>
          <span class="badge" style="background:{'#052e16' if orch_ok else '#422006'};
            color:{'#4ade80' if orch_ok else '#fbbf24'}">
            ORCHESTRATOR: {mode['orchestrator'].upper()}</span>
          <span class="badge" style="background:#1e293b; color:#93c5fd">
            {mode['control'].replace('_', '-').upper()}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

status = state["cluster_status"]
banner = {
    "healthy": ("#052e16", "#4ade80", "CLUSTER HEALTHY — all GPUs nominal"),
    "healing": ("#422006", "#fbbf24", "ACTION IN PROGRESS — Autopilot is responding"),
    "degraded": ("#450a0a", "#f87171", "DEGRADED — a GPU has failed"),
}[status]
st.markdown(
    f'<div style="background:{banner[0]};color:{banner[1]};padding:.7rem 1rem;'
    f'border-radius:8px;font-weight:700;margin:.5rem 0 1.2rem">{banner[2]}</div>',
    unsafe_allow_html=True,
)

# --- controls ----------------------------------------------------------------

with st.sidebar:
    st.header("Demo controls")

    target = st.selectbox(
        "Target GPU",
        [g["gpu_id"] for g in gpus if g["status"] == "healthy"] or [0],
        format_func=lambda g: f"GPU-{g}",
    )
    fault = st.selectbox(
        "Fault mode",
        ["ecc_memory", "thermal_runaway", "power_instability"],
        format_func=lambda m: m.replace("_", " ").title(),
    )

    if st.button("💉 Inject fault", type="primary", use_container_width=True):
        if api_post("/api/inject", {"gpu_id": target, "mode": fault}):
            st.success(f"Fault injected into GPU-{target}")
            time.sleep(0.6)
            st.rerun()

    if st.button("♻️ Reset cluster", use_container_width=True):
        api_post("/api/reset")
        st.rerun()

    st.divider()
    st.subheader("Control mode")
    autonomous = st.toggle("Autonomous healing", value=mode["control"] == "autonomous")
    desired = "autonomous" if autonomous else "recommend_only"
    if desired != mode["control"]:
        api_post("/api/mode", {"mode": desired})
        st.rerun()
    st.caption(
        "Autonomous: Autopilot acts on its own."
        if autonomous else
        "Recommend-only: every action waits for your approval."
    )

    for pending in state["pending_approvals"]:
        gid = pending["gpu_id"]
        st.warning(f"GPU-{gid} drain recommended")
        if st.button(f"✅ Approve GPU-{gid}", key=f"ap{gid}", use_container_width=True):
            api_post(f"/api/approve/{gid}")
            st.rerun()

    st.divider()
    st.caption(
        f"Model threshold {state['model']['threshold']:.2f} · "
        f"horizon {state['model']['horizon_s']:.0f}s · "
        f"scoring every {state['model']['sample_interval_s']:.0f}s"
    )
    auto_refresh = st.checkbox("Auto-refresh", value=True)

# --- impact ------------------------------------------------------------------

c1, c2, c3, c4 = st.columns(4)
c1.metric("Incidents healed", impact["incidents_healed"])
c2.metric("Mean MTTR", f"{impact['mean_mttr_s']:.1f}s")
c3.metric("Mean lead time", f"{impact['mean_lead_time_s']:.0f}s")
c4.metric("GPU-hours saved", f"{impact['gpu_hours_saved']:.0f}")

st.divider()

# --- gpu grid ----------------------------------------------------------------

st.subheader("GPUs")
cols = st.columns(len(gpus) or 1)

for col, gpu in zip(cols, gpus):
    with col:
        pred = gpu["prediction"]
        colour = STATUS_COLOR.get(gpu["status"], "#64748b")
        sig = gpu["signals"]

        st.markdown(
            f'<div class="gpu-card">'
            f'<div style="display:flex;justify-content:space-between;align-items:center">'
            f'<b style="font-size:1.05rem">GPU-{gpu["gpu_id"]}</b>'
            f'<span class="badge" style="background:{colour}22;color:{colour}">'
            f'{gpu["status"].replace("_", " ").upper()}</span></div></div>',
            unsafe_allow_html=True,
        )

        if gpu["status"] == "drained":
            st.markdown('<div class="healed">✅ HEALED</div>', unsafe_allow_html=True)
        elif pred["warming_up"]:
            st.progress(pred["warmup_progress"], text="warming up")
        else:
            st.progress(
                min(pred["probability"], 1.0),
                text=f"P(fail) {pred['probability']:.0%}",
            )
            if pred["countdown_s"] is not None:
                st.markdown(
                    f'<div class="countdown">GPU-{gpu["gpu_id"]} fails in '
                    f'~{pred["countdown_s"]:.0f}s</div>',
                    unsafe_allow_html=True,
                )

        st.caption(
            f"{sig['DCGM_FI_DEV_GPU_TEMP']:.0f}°C core · "
            f"{sig['DCGM_FI_DEV_MEMORY_TEMP']:.0f}°C mem · "
            f"{sig['DCGM_FI_DEV_POWER_USAGE']:.0f}W"
        )
        st.caption(
            f"SBE {sig['DCGM_FI_DEV_ECC_SBE_VOL_TOTAL']:.0f} · "
            f"DBE {sig['DCGM_FI_DEV_ECC_DBE_VOL_TOTAL']:.0f}"
        )
        if gpu["job"]:
            st.caption(f"▶ {gpu['job']['name']}")
        else:
            st.caption("—")

        if gpu["decision"] and gpu["decision"]["action"] != "none":
            st.info(gpu["decision"]["reason"], icon="⚠️")

st.divider()

# --- charts ------------------------------------------------------------------

tab_prob, tab_tele, tab_events, tab_audit, tab_model = st.tabs(
    ["Failure probability", "Telemetry", "Event log", "Audit trail", "Model quality"]
)

with tab_prob:
    fig = go.Figure()
    for gpu in gpus:
        hist = gpu["history"]
        if not hist:
            continue
        t0 = hist[0]["t"]
        fig.add_trace(go.Scatter(
            x=[h["t"] - t0 for h in hist],
            y=[h["probability"] for h in hist],
            name=f"GPU-{gpu['gpu_id']}", mode="lines", line=dict(width=2.5),
        ))
    fig.add_hline(
        y=state["model"]["threshold"], line_dash="dash", line_color="#ef4444",
        annotation_text=f"action threshold {state['model']['threshold']:.2f}",
    )
    fig.update_layout(
        height=380, template="plotly_dark", yaxis_title="P(failure within horizon)",
        xaxis_title="seconds", yaxis_range=[0, 1], margin=dict(t=20, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)

with tab_tele:
    signal = st.selectbox(
        "Signal",
        ["temp", "mem_temp", "power", "sm_clock", "sbe", "dbe"],
        format_func=lambda s: {
            "temp": "Core temperature (°C)", "mem_temp": "Memory temperature (°C)",
            "power": "Power draw (W)", "sm_clock": "SM clock (MHz)",
            "sbe": "Corrected ECC errors (cumulative)",
            "dbe": "Uncorrectable ECC errors (cumulative)",
        }[s],
    )
    fig = go.Figure()
    for gpu in gpus:
        hist = gpu["history"]
        if not hist:
            continue
        t0 = hist[0]["t"]
        fig.add_trace(go.Scatter(
            x=[h["t"] - t0 for h in hist], y=[h[signal] for h in hist],
            name=f"GPU-{gpu['gpu_id']}", mode="lines", line=dict(width=2.5),
        ))
    fig.update_layout(
        height=380, template="plotly_dark", xaxis_title="seconds",
        margin=dict(t=20, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)

with tab_events:
    events = (api_get("/api/events", {"events": []}) or {}).get("events", [])
    if not events:
        st.caption("No events yet.")
    icons = {"critical": "🔴", "warning": "🟠", "success": "🟢", "info": "🔵"}
    for e in events[:30]:
        ts = time.strftime("%H:%M:%S", time.localtime(e["timestamp"]))
        st.markdown(
            f"{icons.get(e['severity'], '⚪')} `{ts}` **{e['kind']}** — {e['message']}"
        )

with tab_audit:
    st.caption(
        "Every autonomous action, with the prediction that caused it. "
        "This is what makes the actions auditable rather than an animation."
    )
    actions = (api_get("/api/audit", {"actions": []}) or {}).get("actions", [])
    if actions:
        st.dataframe(
            pd.DataFrame([{
                "time": time.strftime("%H:%M:%S", time.localtime(a["timestamp"])),
                "action": a["action"],
                "gpu": f"GPU-{a['gpu_id']}" if a["gpu_id"] is not None else "—",
                "actor": a["actor"],
                "backend": a["orchestrator"],
                "P(fail)": f"{a['triggering_prob']:.2f}" if a["triggering_prob"] else "—",
                "countdown": f"~{a['countdown_s']:.0f}s" if a["countdown_s"] else "—",
                "ok": "✅" if a["success"] else "❌",
            } for a in actions]),
            use_container_width=True, hide_index=True,
        )
    else:
        st.caption("No actions taken yet.")

    incidents = (api_get("/api/incidents", {"incidents": []}) or {}).get("incidents", [])
    narrated = [i for i in incidents if i.get("narrative")]
    if narrated:
        st.subheader("AI incident reports")
        for inc in narrated[:5]:
            with st.expander(
                f"GPU-{inc['gpu_id']} — healed in {inc['mttr_s']:.1f}s", expanded=True
            ):
                st.write(inc["narrative"])

with tab_model:
    metrics = api_get("/api/metrics")
    if not metrics:
        st.warning("No metrics — run `python -m autopilot.model.train`.")
    else:
        test, lead = metrics["test"], metrics["test"]["lead_time"]
        st.caption(metrics["evaluation_note"])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Precision", f"{test['precision']:.2f}")
        m2.metric("Recall", f"{test['recall']:.2f}")
        m3.metric("PR-AUC", f"{test['pr_auc']:.2f}")
        m4.metric("Brier", f"{test['brier']:.3f}", help="Lower is better calibrated")

        l1, l2, l3 = st.columns(3)
        l1.metric("Median lead time", f"{lead['median_s']:.0f}s")
        l2.metric("Lead time p10–p90", f"{lead['p10_s']:.0f}–{lead['p90_s']:.0f}s")
        l3.metric(
            "Failures caught",
            f"{lead['episodes_caught']}/{lead['episodes_evaluated']}",
        )

        st.subheader("Versus the static rules clusters use today")
        rows = [{
            "Rule": b["rule"], "Precision": f"{b['precision']:.2f}",
            "Recall": f"{b['recall']:.2f}",
            "Caught": f"{b['detection_rate']:.0%}",
            "Median lead": f"{b['median_lead_s']:.0f}s",
        } for b in metrics.get("baselines", [])]
        rows.append({
            "Rule": "★ AUTOPILOT (LightGBM)",
            "Precision": f"{test['precision']:.2f}",
            "Recall": f"{test['recall']:.2f}",
            "Caught": f"{lead['detection_rate']:.0%}",
            "Median lead": f"{lead['median_s']:.0f}s",
        })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption(
            "XID errors — what DCGM itself alerts on — catch every failure, but "
            f"only {next((b['median_lead_s'] for b in metrics.get('baselines', []) if 'XID' in b['rule']), 25):.0f}s "
            f"before death. Autopilot gets {lead['median_s']:.0f}s. Same failures, more head start."
        )

        st.subheader("What the model actually watches")
        st.dataframe(
            pd.DataFrame(metrics["top_features"][:10]),
            use_container_width=True, hide_index=True,
        )
        st.caption(f"Provenance: {metrics['provenance']}")

if auto_refresh:
    time.sleep(2)
    st.rerun()
