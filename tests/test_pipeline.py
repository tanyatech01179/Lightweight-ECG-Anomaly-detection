"""Unit tests for causality, subject splits, detectors, and IoT byte accounting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.detectors import IsolationForestDetector, RRThresholdDetector
from src.load_data import get_subject_id, make_subject_splits
from src.simulate_iot import PacketSpec, simulate_iot_transmission


def test_records_201_and_202_share_subject_and_split():
    assert get_subject_id("201") == get_subject_id("202") == "201_202"
    assert get_subject_id("100") == "100"

    # Synthetic subject summary mimicking MIT-BIH structure
    rows = []
    for i in range(100, 125):
        rows.append({"subject_id": str(i), "N_beats": 1500, "V_beats": (i % 5) * 40})
    rows.append({"subject_id": "201_202", "N_beats": 3400, "V_beats": 217})
    for i in range(203, 215):
        rows.append({"subject_id": str(i), "N_beats": 1500, "V_beats": (i % 3) * 80})
    subject_df = pd.DataFrame(rows)

    splits = make_subject_splits(subject_df, seed=42)
    train_s = set(splits["train_subjects"])
    val_s = set(splits["val_subjects"])
    test_s = set(splits["test_subjects"])

    assert train_s.isdisjoint(val_s)
    assert train_s.isdisjoint(test_s)
    assert val_s.isdisjoint(test_s)
    assert sum("201_202" in s for s in (train_s, val_s, test_s)) == 1


def test_iot_packet_byte_accounting():
    spec = PacketSpec()
    assert spec.waveform_bytes == 432
    assert spec.continuous_beat_packet_bytes == 450
    assert spec.alert_window_packet_bytes == 458
    assert spec.periodic_summary_packet_bytes == 26

    # 100 beats over 60 seconds (2 summary intervals of 30s) with 2 alerts
    df = pd.DataFrame(
        {
            "record": ["100"] * 100,
            "time_sec": np.linspace(1.0, 59.0, 100),
        }
    )
    y_pred = np.zeros(100, dtype=int)
    y_pred[[10, 50]] = 1

    res = simulate_iot_transmission(df, y_pred, {"100": 60.0}, spec=spec)
    assert res["continuous_packets"] == 100
    assert res["continuous_bytes"] == 100 * 450
    assert res["alerts_and_windows_sent"] == 2
    assert res["periodic_summaries_sent"] == 2
    assert res["alert_policy_total_bytes"] == 2 * 458 + 2 * 26
    assert res["simulated_bytes_avoided"] == res["continuous_bytes"] - res["alert_policy_total_bytes"]


def test_detectors_fit_calibrate_predict_synthetic():
    rng = np.random.default_rng(7)
    n_train, n_val, n_test = 400, 200, 200

    def _make_split(n: int, v_frac: float):
        y = (rng.random(n) < v_frac).astype(int)
        rr_med = np.full(n, 0.80)
        rr_mad = np.full(n, 0.02)
        rr_prev = np.where(y == 1, 0.50 + rng.normal(0, 0.03, n), 0.80 + rng.normal(0, 0.02, n))
        rr_ratio = rr_prev / rr_med
        rr_rel = (rr_prev - rr_med) / rr_med
        rr_z = (rr_prev - rr_med) / (1.4826 * rr_mad)
        df = pd.DataFrame(
            {
                "record": ["100"] * n,
                "subject_id": ["100"] * n,
                "label": y,
                "rr_prev_sec": rr_prev,
                "rr_rolling_median_sec": rr_med,
                "rr_rolling_mad_sec": rr_mad,
                "rr_ratio": rr_ratio,
                "rr_rel_diff": rr_rel,
                "rr_robust_z": rr_z,
                "rr_abs_robust_z": np.abs(rr_z),
                "rr_diff_prev_sec": rng.normal(0, 0.02, n),
                "wf_mean": rng.normal(0, 0.05, n),
                "wf_std": np.where(y == 1, 0.6, 0.2) + rng.normal(0, 0.02, n),
                "wf_rms": np.where(y == 1, 0.6, 0.2) + rng.normal(0, 0.02, n),
                "wf_ptp": np.where(y == 1, 2.5, 1.0) + rng.normal(0, 0.1, n),
            }
        )
        win = rng.normal(0, 0.05, size=(n, 216)).astype(np.float32)
        win[y == 1, 70:110] += 1.5
        return df, win

    tr_df, tr_w = _make_split(n_train, 0.1)
    va_df, va_w = _make_split(n_val, 0.1)
    te_df, te_w = _make_split(n_test, 0.1)

    for det in [
        RRThresholdDetector(),
        IsolationForestDetector("if_rr", feature_mode="rr", n_estimators=50, random_state=42),
        IsolationForestDetector("if_pca", feature_mode="rr_wf_pca", n_pca_components=4, n_estimators=50, random_state=42),
    ]:
        det.fit(tr_df, tr_w)
        det.calibrate_threshold(va_df, va_w)
        preds = det.predict(te_df, te_w)
        assert preds.shape == (n_test,)
        assert set(np.unique(preds)).issubset({0, 1})
