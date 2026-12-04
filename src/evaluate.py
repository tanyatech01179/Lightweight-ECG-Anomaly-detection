"""Evaluation metrics, per-subject diagnostics, and inference timing benchmarks."""

from __future__ import annotations

import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_detection_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    total_duration_hours: float,
) -> Dict[str, float]:
    """Compute V-beat classification and clinical/alert-burden metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    scores = np.asarray(scores, dtype=float)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    pr_auc = float(average_precision_score(y_true, scores)) if np.any(y_true == 1) else 0.0
    false_alerts_per_hour = float(fp / total_duration_hours) if total_duration_hours > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "n_beats": int(len(y_true)),
        "n_normal": int(np.sum(y_true == 0)),
        "n_v_beats": int(np.sum(y_true == 1)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "alerts_sent": int(tp + fp),
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "pr_auc": pr_auc,
        "specificity": specificity,
        "false_alerts_per_hour": false_alerts_per_hour,
        "monitored_hours": float(total_duration_hours),
    }


def benchmark_inference_latency(
    detector: Any,
    df: pd.DataFrame,
    windows: Optional[np.ndarray] = None,
    n_single_beat_samples: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
    """Measure host CPU processing time per beat window (single-beat and batch).

    Note: Reported timings reflect host computer CPU execution, NOT embedded
    wearable sensor hardware latency.
    """
    # 1. Batch evaluation latency
    t0 = time.perf_counter()
    _ = detector.predict(df, windows)
    t1 = time.perf_counter()
    batch_total_sec = t1 - t0
    batch_ms_per_beat = (1000.0 * batch_total_sec / len(df)) if len(df) > 0 else 0.0

    # 2. Single-beat sequential latency distribution on a deterministic subset
    rng = np.random.default_rng(seed)
    n_eval = min(n_single_beat_samples, len(df))
    if n_eval > 0:
        idx = rng.choice(len(df), size=n_eval, replace=False)
        per_beat_ms = np.empty(n_eval, dtype=np.float64)
        for k, row_i in enumerate(idx):
            one_df = df.iloc[[row_i]]
            one_win = windows[[row_i]] if windows is not None else None
            s0 = time.perf_counter()
            _ = detector.predict(one_df, one_win)
            s1 = time.perf_counter()
            per_beat_ms[k] = 1000.0 * (s1 - s0)

        single_mean_ms = float(np.mean(per_beat_ms))
        single_median_ms = float(np.median(per_beat_ms))
        single_p95_ms = float(np.percentile(per_beat_ms, 95))
    else:
        single_mean_ms = 0.0
        single_median_ms = 0.0
        single_p95_ms = 0.0

    return {
        "batch_total_sec": float(batch_total_sec),
        "batch_ms_per_beat": float(batch_ms_per_beat),
        "single_beat_mean_ms": single_mean_ms,
        "single_beat_median_ms": single_median_ms,
        "single_beat_p95_ms": single_p95_ms,
        "n_latency_samples": int(n_eval),
    }


def evaluate_by_subject(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    scores: np.ndarray,
    record_durations_sec: Dict[str, float],
    detector_name: str,
) -> pd.DataFrame:
    """Compute per-subject detection metrics on an evaluation split."""
    work = df[["record", "subject_id", "label"]].copy()
    work["y_pred"] = np.asarray(y_pred, dtype=int)
    work["score"] = np.asarray(scores, dtype=float)

    rows = []
    for sub_id, grp in work.groupby("subject_id", sort=True):
        recs = sorted(grp["record"].unique().tolist())
        dur_hours = sum(record_durations_sec.get(r, 0.0) for r in recs) / 3600.0
        metrics = compute_detection_metrics(
            y_true=grp["label"].to_numpy(),
            y_pred=grp["y_pred"].to_numpy(),
            scores=grp["score"].to_numpy(),
            total_duration_hours=dur_hours,
        )
        rows.append(
            {
                "detector": detector_name,
                "subject_id": sub_id,
                "records": ",".join(recs),
                **metrics,
            }
        )
    return pd.DataFrame(rows)
