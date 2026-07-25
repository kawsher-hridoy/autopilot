"""Train the failure predictor.

LightGBM + isotonic calibration. Calibration matters more than raw accuracy
here: the controller acts on a *probability threshold*, so "0.7" has to
actually mean "70% of the time this GPU dies within the horizon". An
uncalibrated model's 0.7 means nothing in particular.

Reported metrics — all on held-out **episodes**:
  precision, recall, F1, PR-AUC, ROC-AUC, Brier score, and the achieved
  lead-time distribution (how much warning we really got).

Run: ``python -m autopilot.model.train``
"""

from __future__ import annotations

import json
import logging
import time

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ..config import settings
from .baseline import evaluate_baselines
from .dataset import Dataset, generate, split_by_episode

log = logging.getLogger(__name__)


def _lead_times(ds: Dataset, probs: np.ndarray, threshold: float) -> list[float]:
    """Per failing episode: seconds of warning at the first threshold breach.

    This is the number the countdown is judged on, and it is measured, not
    assumed.
    """
    leads: list[float] = []
    for ep in np.unique(ds.episode_ids):
        m = ds.episode_ids == ep
        if not (ds.seconds_to_failure[m] >= 0).any():
            continue  # healthy episode
        ep_probs = probs[m]
        ep_stf = ds.seconds_to_failure[m]
        fired = np.where(ep_probs >= threshold)[0]
        if len(fired) == 0:
            leads.append(0.0)  # missed entirely
            continue
        stf = ep_stf[fired[0]]
        leads.append(float(stf) if stf >= 0 else 0.0)
    return leads


def evaluate(ds: Dataset, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    leads = _lead_times(ds, probs, threshold)
    caught = [l for l in leads if l > 0]

    return {
        "threshold": round(threshold, 3),
        "precision": round(float(precision_score(ds.y, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(ds.y, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(ds.y, preds, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(ds.y, probs)), 4),
        "roc_auc": round(float(roc_auc_score(ds.y, probs)), 4),
        "brier": round(float(brier_score_loss(ds.y, probs)), 4),
        "n_samples": int(len(ds)),
        "n_episodes": int(len(np.unique(ds.episode_ids))),
        "positive_rate": round(float(ds.y.mean()), 4),
        "lead_time": {
            "episodes_evaluated": len(leads),
            "episodes_caught": len(caught),
            "detection_rate": round(len(caught) / max(len(leads), 1), 4),
            "mean_s": round(float(np.mean(caught)), 1) if caught else 0.0,
            "median_s": round(float(np.median(caught)), 1) if caught else 0.0,
            "p10_s": round(float(np.percentile(caught, 10)), 1) if caught else 0.0,
            "p90_s": round(float(np.percentile(caught, 90)), 1) if caught else 0.0,
            "min_s": round(float(np.min(caught)), 1) if caught else 0.0,
            "max_s": round(float(np.max(caught)), 1) if caught else 0.0,
        },
    }


def pick_threshold(y: np.ndarray, probs: np.ndarray, min_precision: float = 0.85) -> float:
    """Lowest threshold that still meets the precision target.

    We publicly commit to ≥0.85 precision; among thresholds that clear it we
    take the one with the best recall, because missed failures are the
    expensive error.
    """
    best, best_recall = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.01):
        preds = (probs >= t).astype(int)
        if preds.sum() == 0:
            continue
        p = precision_score(y, preds, zero_division=0)
        r = recall_score(y, preds, zero_division=0)
        if p >= min_precision and r > best_recall:
            best, best_recall = float(t), float(r)
    return round(best, 2)


def train(
    n_healthy: int = 260,
    n_faulty: int = 260,
    seed: int = 42,
    save: bool = True,
) -> dict:
    t0 = time.time()
    log.info("Generating episodes…")
    ds = generate(n_healthy=n_healthy, n_faulty=n_faulty, seed=seed)
    train_full, test_ds = split_by_episode(ds, test_frac=0.3, seed=7)

    # Carve a validation slice out of TRAIN for threshold selection. Tuning the
    # threshold on the test set and then reporting on that same set would make
    # the reported precision optimistic by construction — the sweep would pick
    # whichever cut happens to flatter the held-out data.
    train_ds, val_ds = split_by_episode(train_full, test_frac=0.25, seed=17)

    log.info(
        "Train: %d samples / %d ep · Val: %d / %d · Test: %d / %d",
        len(train_ds), len(np.unique(train_ds.episode_ids)),
        len(val_ds), len(np.unique(val_ds.episode_ids)),
        len(test_ds), len(np.unique(test_ds.episode_ids)),
    )

    base = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=6,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )

    log.info("Training LightGBM + isotonic calibration…")
    model = CalibratedClassifierCV(base, method="isotonic", cv=3)
    model.fit(train_ds.X, train_ds.y)

    val_probs = model.predict_proba(val_ds.X)[:, 1]
    test_probs = model.predict_proba(test_ds.X)[:, 1]
    train_probs = model.predict_proba(train_ds.X)[:, 1]

    # Threshold chosen on VALIDATION, then applied unchanged to the test set.
    threshold = pick_threshold(val_ds.y, val_probs, min_precision=0.85)
    log.info("Selected threshold on validation: %.2f", threshold)

    test_metrics = evaluate(test_ds, test_probs, threshold)
    val_metrics = evaluate(val_ds, val_probs, threshold)
    train_metrics = evaluate(train_ds, train_probs, threshold)
    baselines = evaluate_baselines(test_ds)

    # Feature importance, averaged across calibrated folds.
    importances = np.zeros(train_ds.X.shape[1])
    n = 0
    for cal in model.calibrated_classifiers_:
        est = getattr(cal, "estimator", None)
        if est is not None and hasattr(est, "feature_importances_"):
            importances += est.feature_importances_
            n += 1
    if n:
        importances /= n

    top = sorted(
        zip(ds.feature_names, importances.tolist()), key=lambda kv: kv[1], reverse=True
    )[:15]

    metrics = {
        "trained_at": time.time(),
        "train_duration_s": round(time.time() - t0, 1),
        "model": "LightGBM + isotonic calibration",
        "horizon_s": settings.horizon_s,
        "sample_interval_s": settings.sample_interval_s,
        "feature_window_s": settings.feature_window_s,
        "n_features": int(train_ds.X.shape[1]),
        "decision_threshold": threshold,
        "test": test_metrics,
        "validation": val_metrics,
        "train": train_metrics,
        "baselines": baselines,
        "top_features": [{"name": k, "importance": round(v, 1)} for k, v in top],
        "evaluation_note": (
            "Held-out split is by whole episode, never by row — adjacent samples "
            "from one GPU are near-identical, so a row-wise split would leak. "
            "The decision threshold is chosen on a separate validation split and "
            "applied unchanged to the test set, so the reported precision is not "
            "inflated by tuning on the data it is scored against. Negative "
            "episodes include benign anomalies (thermal spikes, workload phase "
            "changes, SBE bursts) that resemble faults but never fail."
        ),
        "provenance": (
            "Trained on simulated fault episodes, not a real failure fleet. "
            "Reported as a calibrated proof-of-concept."
        ),
    }

    if save:
        settings.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": model,
                "feature_names": ds.feature_names,
                "threshold": threshold,
                "horizon_s": settings.horizon_s,
            },
            settings.model_path,
        )
        settings.metrics_path.write_text(json.dumps(metrics, indent=2))
        log.info("Saved model → %s", settings.model_path)

    return metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    m = train()
    t, lt = m["test"], m["test"]["lead_time"]
    print("\n" + "=" * 62)
    print("  AUTOPILOT — held-out evaluation (split by episode)")
    print("=" * 62)
    print(f"  Threshold          {m['decision_threshold']}")
    print(f"  Precision          {t['precision']}")
    print(f"  Recall             {t['recall']}")
    print(f"  F1                 {t['f1']}")
    print(f"  PR-AUC             {t['pr_auc']}")
    print(f"  Brier              {t['brier']}   (lower = better calibrated)")
    print("-" * 62)
    print(f"  Failures caught    {lt['episodes_caught']}/{lt['episodes_evaluated']}"
          f"  ({lt['detection_rate']:.0%})")
    print(f"  Lead time  median  {lt['median_s']}s   mean {lt['mean_s']}s")
    print(f"             p10–p90 {lt['p10_s']}s – {lt['p90_s']}s")
    print("=" * 62)
    print(f"  Train precision/recall {m['train']['precision']}/{m['train']['recall']}"
          f"  (vs test {t['precision']}/{t['recall']})")
    print("=" * 62 + "\n")
    print("  Top signals:")
    for f in m["top_features"][:8]:
        print(f"    {f['importance']:7.1f}  {f['name']}")
    print()
    print("  vs. static threshold rules (same held-out episodes):")
    print(f"    {'rule':<32} {'prec':>6} {'recall':>7} {'caught':>7} {'lead':>7}")
    print("    " + "-" * 62)
    for b in m["baselines"]:
        print(f"    {b['rule']:<32} {b['precision']:>6.2f} {b['recall']:>7.2f}"
              f" {b['detection_rate']:>6.0%} {b['median_lead_s']:>6.0f}s")
    lt_m = m["test"]["lead_time"]
    print("    " + "-" * 62)
    print(f"    {'AUTOPILOT (LightGBM)':<32} {m['test']['precision']:>6.2f}"
          f" {m['test']['recall']:>7.2f} {lt_m['detection_rate']:>6.0%}"
          f" {lt_m['median_s']:>6.0f}s")
    print()


if __name__ == "__main__":
    main()
