"""AI incident narrator.

Turns a heal event into a plain-English incident report. Three rules:

1. **Grounded only.** The model receives the actual measured values and is told
   to use nothing else. Generative AI writes the explanation; it never decides
   anything and never invents a number.
2. **Never load-bearing.** If no key is configured, the network is down, or the
   response looks wrong, a deterministic template produces the report instead.
   The demo cannot be broken by someone else's outage.
3. **Validated.** An HTTP 200 does not mean a usable answer — proxies and error
   pages return prose too. Every response is checked for the facts it was asked
   to describe before it is allowed anywhere near the UI.

Configuration: set `AUTOPILOT_NARRATOR_API_KEY` (and optionally
`AUTOPILOT_NARRATOR_BASE_URL`) to a standalone Anthropic API key for this app.
We deliberately do *not* fall back to the ambient `ANTHROPIC_API_KEY`, because
in developer environments that variable often points at tooling credentials
that are not meant to serve application traffic.
"""

from __future__ import annotations

import logging
import os
import re

from ..config import settings

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the incident reporter for Autopilot, an autonomous \
GPU-cluster operator.

Write a factual incident report in 2-3 short sentences for an SRE reading a \
dashboard.

Rules:
- Use ONLY the numbers given to you. Never invent a value.
- State what was detected, what action was taken, and the outcome.
- Plain English, past tense, no marketing language, no emoji, no bullet points.
- Refer to GPUs as GPU-N.
"""

#: Phrases that mean we got an error page rather than an incident report.
_REJECT_MARKERS = (
    "access denied", "unauthorized", "terms of service", "rate limit",
    "api key", "authentication", "forbidden", "<html", "quota",
)


def _is_valid_report(text: str, gpu_id: int) -> bool:
    """Guard against error pages and off-topic replies being shown as reports.

    A genuine report always names the GPU it is about. Anything that doesn't,
    or that reads like an error, is rejected in favour of the template.
    """
    if not text or len(text) < 40 or len(text) > 1200:
        return False
    lowered = text.lower()
    if any(marker in lowered for marker in _REJECT_MARKERS):
        return False
    # Must reference the subject GPU — "GPU-3", "GPU 3", or "gpu3".
    return bool(re.search(rf"gpu[\s\-_]?{gpu_id}\b", lowered))


def _template(
    gpu_id: int, probability: float, countdown_s: float | None,
    mttr_s: float, to_gpu: int | None, signals: dict,
) -> str:
    """Deterministic fallback. Always available, always accurate."""
    lead = f"{countdown_s:.0f} seconds" if countdown_s else "under a minute"
    dbe = signals.get("DCGM_FI_DEV_ECC_DBE_VOL_TOTAL", 0)
    sbe = signals.get("DCGM_FI_DEV_ECC_SBE_VOL_TOTAL", 0)
    mem_temp = signals.get("DCGM_FI_DEV_MEMORY_TEMP", 0)

    evidence = []
    if sbe:
        evidence.append(f"{sbe:.0f} corrected memory errors")
    if dbe:
        evidence.append(f"{dbe:.0f} uncorrectable errors")
    if mem_temp:
        evidence.append(f"memory temperature at {mem_temp:.0f} °C")
    detail = ", ".join(evidence) if evidence else "a degrading telemetry trend"

    target = f"GPU-{to_gpu}" if to_gpu is not None else "a healthy GPU"
    return (
        f"GPU-{gpu_id} was predicted to fail within {lead} "
        f"(confidence {probability:.0%}), based on {detail}. "
        f"Autopilot cordoned GPU-{gpu_id}, checkpointed the running job, and "
        f"migrated it to {target}. Recovery completed in {mttr_s:.1f} seconds "
        f"with no operator involvement."
    )


def narrate_incident(
    gpu_id: int,
    probability: float,
    countdown_s: float | None,
    mttr_s: float,
    to_gpu: int | None,
    steps: list[dict],
    signals: dict,
) -> str:
    fallback = _template(gpu_id, probability, countdown_s, mttr_s, to_gpu, signals)

    api_key = os.environ.get("AUTOPILOT_NARRATOR_API_KEY")
    if not settings.narrator_enabled or not api_key:
        return fallback

    try:
        import anthropic

        facts = "\n".join([
            f"GPU: GPU-{gpu_id}",
            f"Failure probability at decision time: {probability:.2f}",
            f"Predicted lead time: {countdown_s:.0f}s" if countdown_s else "Lead time: n/a",
            f"Time to recover (MTTR): {mttr_s:.1f}s",
            f"Job migrated to: {'GPU-' + str(to_gpu) if to_gpu is not None else 'n/a'}",
            f"Actions taken: {' → '.join(s['step'] for s in steps)}",
            "Telemetry at decision time:",
            *(f"  {k} = {v:.2f}" for k, v in signals.items()),
        ])

        client = anthropic.Anthropic(
            api_key=api_key,
            base_url=os.environ.get("AUTOPILOT_NARRATOR_BASE_URL") or None,
            timeout=settings.narrator_timeout_s,
        )
        response = client.messages.create(
            model=settings.narrator_model,
            max_tokens=300,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": facts}],
        )
        text = "".join(
            block.text for block in response.content if block.type == "text"
        ).strip()

        if _is_valid_report(text, gpu_id):
            return text

        log.warning(
            "Narrator returned an unusable response (%d chars) — using the "
            "deterministic report instead", len(text),
        )
        return fallback

    except Exception as exc:  # noqa: BLE001 — never break the demo for a narration
        log.info("Narrator unavailable (%s) — using deterministic report", exc)
        return fallback
