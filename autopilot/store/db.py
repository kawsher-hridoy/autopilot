"""SQLite persistence — telemetry, predictions, events, and the audit log.

The audit log is the load-bearing table. We claim every autonomous action is
"real and auditable"; this is what makes that checkable. Each row records the
action taken *and* the prediction that caused it, so any decision can be traced
back to the evidence behind it.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from ..config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS gpu_samples (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    gpu_id      INTEGER NOT NULL,
    timestamp   REAL    NOT NULL,
    signals     TEXT    NOT NULL,
    health      TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_samples_gpu_ts ON gpu_samples(gpu_id, timestamp);

CREATE TABLE IF NOT EXISTS predictions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    gpu_id        INTEGER NOT NULL,
    timestamp     REAL    NOT NULL,
    probability   REAL    NOT NULL,
    countdown_s   REAL,
    threshold     REAL    NOT NULL,
    above         INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pred_gpu_ts ON predictions(gpu_id, timestamp);

CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   REAL    NOT NULL,
    kind        TEXT    NOT NULL,
    gpu_id      INTEGER,
    severity    TEXT    NOT NULL DEFAULT 'info',
    message     TEXT    NOT NULL,
    detail      TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(timestamp DESC);

CREATE TABLE IF NOT EXISTS audit_log (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp         REAL    NOT NULL,
    action            TEXT    NOT NULL,
    gpu_id            INTEGER,
    actor             TEXT    NOT NULL,
    triggering_prob   REAL,
    countdown_s       REAL,
    orchestrator      TEXT    NOT NULL,
    success           INTEGER NOT NULL,
    detail            TEXT,
    -- Decision-auditor columns: the trigger, the score, the chosen target and
    -- the outcome, plus one sentence explaining the action.
    chosen_target     INTEGER,
    target_score      REAL,
    candidates        TEXT,
    reason            TEXT,
    outcome           TEXT
);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(timestamp DESC);

CREATE TABLE IF NOT EXISTS incidents (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    gpu_id              INTEGER NOT NULL,
    detected_at         REAL    NOT NULL,
    healed_at           REAL,
    failed_at           REAL,
    lead_time_s         REAL,
    mttr_s              REAL,
    peak_probability    REAL,
    job_id              TEXT,
    moved_to_gpu        INTEGER,
    gpu_hours_saved     REAL,
    narrative           TEXT,
    resolved            INTEGER NOT NULL DEFAULT 0,
    -- 'correct' if the GPU really was failing, 'false_alarm' if it recovered,
    -- 'pending' until the episode resolves. Drives the false-alarm rate.
    verdict             TEXT    NOT NULL DEFAULT 'pending',
    verdict_reason      TEXT
);
"""


class Store:
    """Thread-safe SQLite wrapper. One connection guarded by a lock.

    The write volume here is a handful of rows per second, so a lock is
    simpler and entirely sufficient compared to a connection pool.
    """

    def __init__(self, path: Path | None = None):
        self.path = path or settings.db_path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.commit()

    # -- writes ---------------------------------------------------------------

    def record_sample(self, gpu_id: int, timestamp: float, signals: dict, health: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO gpu_samples (gpu_id, timestamp, signals, health) VALUES (?,?,?,?)",
                (gpu_id, timestamp, json.dumps(signals), health),
            )
            self._conn.commit()

    def record_prediction(
        self, gpu_id: int, timestamp: float, probability: float,
        countdown_s: float | None, threshold: float,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO predictions (gpu_id, timestamp, probability, countdown_s,"
                " threshold, above) VALUES (?,?,?,?,?,?)",
                (gpu_id, timestamp, probability, countdown_s, threshold,
                 int(probability >= threshold)),
            )
            self._conn.commit()

    def record_event(
        self, kind: str, message: str, gpu_id: int | None = None,
        severity: str = "info", detail: dict | None = None,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO events (timestamp, kind, gpu_id, severity, message, detail)"
                " VALUES (?,?,?,?,?,?)",
                (time.time(), kind, gpu_id, severity, message,
                 json.dumps(detail) if detail else None),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def record_action(
        self, action: str, gpu_id: int | None, actor: str, orchestrator: str,
        success: bool, triggering_prob: float | None = None,
        countdown_s: float | None = None, detail: dict | None = None,
        chosen_target: int | None = None, target_score: float | None = None,
        candidates: list | None = None, reason: str | None = None,
        outcome: str | None = None,
    ) -> int:
        """Append to the audit log. Every autonomous action lands here.

        The auditor columns (chosen_target, target_score, candidates, reason,
        outcome) make each action reviewable: what triggered it, how confident
        the model was, which GPU was chosen and why, and what happened.
        """
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO audit_log (timestamp, action, gpu_id, actor,"
                " triggering_prob, countdown_s, orchestrator, success, detail,"
                " chosen_target, target_score, candidates, reason, outcome)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (time.time(), action, gpu_id, actor, triggering_prob, countdown_s,
                 orchestrator, int(success), json.dumps(detail) if detail else None,
                 chosen_target, target_score,
                 json.dumps(candidates) if candidates else None, reason, outcome),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def open_incident(self, gpu_id: int, detected_at: float, probability: float,
                      job_id: str | None) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO incidents (gpu_id, detected_at, peak_probability, job_id)"
                " VALUES (?,?,?,?)",
                (gpu_id, detected_at, probability, job_id),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def update_incident(self, incident_id: int, **fields: Any) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k} = ?" for k in fields)
        with self._lock:
            self._conn.execute(
                f"UPDATE incidents SET {cols} WHERE id = ?",
                (*fields.values(), incident_id),
            )
            self._conn.commit()

    # -- reads ----------------------------------------------------------------

    def _rows(self, sql: str, args: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, args).fetchall()]

    def recent_events(self, limit: int = 50) -> list[dict]:
        rows = self._rows(
            "SELECT * FROM events ORDER BY timestamp DESC LIMIT ?", (limit,)
        )
        for r in rows:
            r["detail"] = json.loads(r["detail"]) if r["detail"] else None
        return rows

    def recent_actions(self, limit: int = 50) -> list[dict]:
        rows = self._rows(
            "SELECT * FROM audit_log ORDER BY timestamp DESC LIMIT ?", (limit,)
        )
        for r in rows:
            r["detail"] = json.loads(r["detail"]) if r["detail"] else None
            r["candidates"] = json.loads(r["candidates"]) if r["candidates"] else None
            r["success"] = bool(r["success"])
        return rows

    def set_verdict(self, incident_id: int, verdict: str, reason: str) -> None:
        """Label a prediction as correct or a false alarm, once the truth is known."""
        with self._lock:
            self._conn.execute(
                "UPDATE incidents SET verdict = ?, verdict_reason = ? WHERE id = ?",
                (verdict, reason, incident_id),
            )
            self._conn.commit()

    def pending_verdicts(self) -> list[dict]:
        return self._rows("SELECT * FROM incidents WHERE verdict = 'pending'")

    def false_alarm_report(self) -> dict:
        """The false-alarm rate, and the counts behind it.

        A prediction is only judged once the outcome is known. Pending ones are
        excluded from the rate rather than silently counted as correct — that
        would flatter the number.
        """
        rows = self._rows("SELECT verdict FROM incidents")
        correct = sum(1 for r in rows if r["verdict"] == "correct")
        false_alarms = sum(1 for r in rows if r["verdict"] == "false_alarm")
        pending = sum(1 for r in rows if r["verdict"] == "pending")
        judged = correct + false_alarms

        return {
            "total_predictions": len(rows),
            "judged": judged,
            "correct": correct,
            "false_alarms": false_alarms,
            "pending": pending,
            "false_alarm_rate": round(false_alarms / judged, 4) if judged else 0.0,
            "precision": round(correct / judged, 4) if judged else 0.0,
        }

    def decisions(self, limit: int = 50) -> list[dict]:
        """The decision log — every action with its trigger, target and reason."""
        rows = self._rows(
            "SELECT id, timestamp, action, gpu_id, actor, triggering_prob,"
            " countdown_s, chosen_target, target_score, candidates, reason,"
            " outcome, success FROM audit_log"
            " WHERE action IN ('drain_and_migrate','wait','inject_fault','blocked')"
            " ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        )
        for r in rows:
            r["candidates"] = json.loads(r["candidates"]) if r["candidates"] else None
            r["success"] = bool(r["success"])
        return rows

    def incidents(self, limit: int = 25) -> list[dict]:
        return self._rows(
            "SELECT * FROM incidents ORDER BY detected_at DESC LIMIT ?", (limit,)
        )

    def history(self, gpu_id: int, limit: int = 150) -> list[dict]:
        rows = self._rows(
            "SELECT * FROM gpu_samples WHERE gpu_id = ? ORDER BY timestamp DESC LIMIT ?",
            (gpu_id, limit),
        )
        for r in rows:
            r["signals"] = json.loads(r["signals"])
        return list(reversed(rows))

    def prediction_history(self, gpu_id: int, limit: int = 150) -> list[dict]:
        return list(reversed(self._rows(
            "SELECT * FROM predictions WHERE gpu_id = ? ORDER BY timestamp DESC LIMIT ?",
            (gpu_id, limit),
        )))

    def impact_summary(self) -> dict:
        """Cumulative impact — what the dashboard and portal report."""
        rows = self._rows(
            "SELECT * FROM incidents WHERE resolved = 1 AND healed_at IS NOT NULL"
        )
        mttrs = [r["mttr_s"] for r in rows if r["mttr_s"] is not None]
        leads = [r["lead_time_s"] for r in rows if r["lead_time_s"] is not None]
        saved = [r["gpu_hours_saved"] for r in rows if r["gpu_hours_saved"] is not None]
        return {
            "incidents_healed": len(rows),
            "mean_mttr_s": round(sum(mttrs) / len(mttrs), 1) if mttrs else 0.0,
            "mean_lead_time_s": round(sum(leads) / len(leads), 1) if leads else 0.0,
            "gpu_hours_saved": round(sum(saved), 1),
            "total_actions": len(self._rows("SELECT id FROM audit_log")),
        }

    def clear_runtime(self) -> None:
        """Wipe live state for a fresh demo run. Keeps the schema."""
        with self._lock:
            for table in ("gpu_samples", "predictions", "events", "audit_log", "incidents"):
                self._conn.execute(f"DELETE FROM {table}")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
