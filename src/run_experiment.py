"""End-to-end experiment runner for Lightweight ECG Anomaly Detection (MIT-BIH)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.detectors import IsolationForestDetector, RRThresholdDetector
from src.evaluate import (
    benchmark_inference_latency,
    compute_detection_metrics,
    evaluate_by_subject,
)
from src.load_data import (
    download_mitdb,
    inspect_database,
    list_local_records,
    make_subject_splits,
)
from src.make_features import FeatureConfig, build_dataset
from src.plotting import (
    plot_detection_iot_tradeoff,
    plot_example_beat_windows,
    plot_pr_curves,
    plot_subject_class_counts,
)
from src.simulate_iot import PacketSpec, simulate_iot_transmission


def run_all(
    project_root: Path | None = None,
    download_if_missing: bool = False,
    seed: int = 42,
) -> Dict[str, object]:
    """Execute data inspection, splitting, feature extraction, training, and IoT simulation."""
    if project_root is None:
        project_root = Path(__file__).resolve().parent.parent

    data_dir = project_root / "data" / "mitdb"
    metrics_dir = project_root / "results" / "metrics"
    figures_dir = project_root / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    if download_if_missing:
        download_mitdb(data_dir)

    records = list_local_records(data_dir)
    if not records:
        raise FileNotFoundError(
            f"No MIT-BIH records found in {data_dir}. Run download_mitdb first."
        )

    # 1. Inspect database
    record_df, subject_df = inspect_database(data_dir, records=records, channel=0)
    record_df.to_csv(metrics_dir / "record_summary.csv", index=False)
    subject_df.to_csv(metrics_dir / "subject_summary.csv", index=False)

    record_durations_sec: Dict[str, float] = {
        str(row["record"]): float(row["duration_min"] * 60.0)
        for _, row in record_df[record_df["loaded_ok"]].iterrows()
    }

    # 2. Subject-grouped split (records 201 and 202 stay together under '201_202')
    splits = make_subject_splits(subject_df, train_frac=0.60, val_frac=0.20, seed=seed)
    with open(metrics_dir / "subject_splits.json", "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    assert set(splits["train_subjects"]).isdisjoint(splits["val_subjects"])
    assert set(splits["train_subjects"]).isdisjoint(splits["test_subjects"])
    assert set(splits["val_subjects"]).isdisjoint(splits["test_subjects"])

    sub_to_records = {
        str(row["subject_id"]): str(row["records"]).split(",")
        for _, row in subject_df.iterrows()
    }
    train_records = [r for s in splits["train_subjects"] for r in sub_to_records[s]]
    val_records = [r for s in splits["val_subjects"] for r in sub_to_records[s]]
    test_records = [r for s in splits["test_subjects"] for r in sub_to_records[s]]

    # 3. Extract causal features and 216-sample beat windows
    feat_cfg = FeatureConfig(channel=0, pre_sec=0.20, post_sec=0.40)
    train_df, train_win, train_skip = build_dataset(train_records, data_dir, feat_cfg)
    val_df, val_win, val_skip = build_dataset(val_records, data_dir, feat_cfg)
    test_df, test_win, test_skip = build_dataset(test_records, data_dir, feat_cfg)

    skip_all = pd.concat(
        [
            train_skip.assign(split="train"),
            val_skip.assign(split="val"),
            test_skip.assign(split="test"),
        ],
        ignore_index=True,
    )
    skip_all.to_csv(metrics_dir / "beat_filtering_summary.csv", index=False)

    test_hours = sum(record_durations_sec[r] for r in test_records) / 3600.0
    val_hours = sum(record_durations_sec[r] for r in val_records) / 3600.0
    train_hours = sum(record_durations_sec[r] for r in train_records) / 3600.0

    # Save split summary table
    split_summary = pd.DataFrame(
        [
            {
                "split": "train",
                "n_subjects": len(splits["train_subjects"]),
                "n_records": len(train_records),
                "hours": train_hours,
                "n_beats": len(train_df),
                "n_normal": int((train_df["label"] == 0).sum()),
                "n_v_beats": int((train_df["label"] == 1).sum()),
            },
            {
                "split": "val",
                "n_subjects": len(splits["val_subjects"]),
                "n_records": len(val_records),
                "hours": val_hours,
                "n_beats": len(val_df),
                "n_normal": int((val_df["label"] == 0).sum()),
                "n_v_beats": int((val_df["label"] == 1).sum()),
            },
            {
                "split": "test",
                "n_subjects": len(splits["test_subjects"]),
                "n_records": len(test_records),
                "hours": test_hours,
                "n_beats": len(test_df),
                "n_normal": int((test_df["label"] == 0).sum()),
                "n_v_beats": int((test_df["label"] == 1).sum()),
            },
        ]
    )
    split_summary.to_csv(metrics_dir / "split_summary.csv", index=False)

    # 4 & 5. Instantiate detectors, fit on training normal beats, calibrate on val, test once
    detectors = [
        RRThresholdDetector(name="RR Threshold (Baseline)"),
        IsolationForestDetector(
            name="Isolation Forest (RR Only)",
            feature_mode="rr",
            n_estimators=100,
            max_samples=256,
            random_state=seed,
        ),
        IsolationForestDetector(
            name="Isolation Forest (RR + Waveform Stats)",
            feature_mode="rr_wf_stats",
            n_estimators=100,
            max_samples=256,
            random_state=seed,
        ),
        IsolationForestDetector(
            name="Isolation Forest (RR + Waveform + PCA)",
            feature_mode="rr_wf_pca",
            n_pca_components=8,
            n_estimators=100,
            max_samples=256,
            random_state=seed,
        ),
    ]

    packet_spec = PacketSpec()
    with open(metrics_dir / "packet_spec.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "samples_per_window": packet_spec.samples_per_window,
                "bytes_per_sample": packet_spec.bytes_per_sample,
                "waveform_bytes": packet_spec.waveform_bytes,
                "continuous_beat_packet_bytes": packet_spec.continuous_beat_packet_bytes,
                "alert_window_packet_bytes": packet_spec.alert_window_packet_bytes,
                "periodic_summary_packet_bytes": packet_spec.periodic_summary_packet_bytes,
                "summary_period_sec": packet_spec.summary_period_sec,
                "per_beat_summary_packet_bytes": packet_spec.per_beat_summary_packet_bytes,
                "window_pre_sec": feat_cfg.pre_sec,
                "window_post_sec": feat_cfg.post_sec,
                "algorithmic_lookahead_delay_sec": feat_cfg.post_sec,
            },
            f,
            indent=2,
        )

    y_test = test_df["label"].to_numpy(dtype=int)
    results_rows = []
    per_subject_dfs = []
    pr_plot_inputs = []
    best_if_scores = None

    for det in detectors:
        det.fit(train_df, train_win)
        val_info = det.calibrate_threshold(val_df, val_win)

        test_scores = det.score(test_df, test_win)
        test_pred = det.predict(test_df, test_win)

        det_metrics = compute_detection_metrics(
            y_true=y_test,
            y_pred=test_pred,
            scores=test_scores,
            total_duration_hours=test_hours,
        )
        latency_metrics = benchmark_inference_latency(det, test_df, test_win, seed=seed)
        iot_metrics = simulate_iot_transmission(
            test_df, test_pred, record_durations_sec, spec=packet_spec
        )

        results_rows.append(
            {
                "detector": det.name,
                **val_info,
                **det_metrics,
                **latency_metrics,
                **iot_metrics,
            }
        )

        sub_df = evaluate_by_subject(
            test_df, test_pred, test_scores, record_durations_sec, det.name
        )
        per_subject_dfs.append(sub_df)
        pr_plot_inputs.append((det.name, test_scores, test_pred, det_metrics["pr_auc"]))

        if det.name == "Isolation Forest (RR + Waveform + PCA)":
            best_if_scores = test_scores

    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(metrics_dir / "test_results_summary.csv", index=False)

    per_subject_df = pd.concat(per_subject_dfs, ignore_index=True)
    per_subject_df.to_csv(metrics_dir / "test_results_by_subject.csv", index=False)

    # Threshold sensitivity sweep on best Isolation Forest (for tradeoff visualization)
    sweep_rows = []
    if best_if_scores is not None:
        for q in np.linspace(0.80, 0.995, 25):
            thr = float(np.quantile(best_if_scores, q))
            yp = (best_if_scores >= thr).astype(int)
            m = compute_detection_metrics(y_test, yp, best_if_scores, test_hours)
            iot = simulate_iot_transmission(test_df, yp, record_durations_sec, spec=packet_spec)
            sweep_rows.append({"score_quantile": float(q), "threshold": thr, **m, **iot})
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(metrics_dir / "threshold_tradeoff_sweep.csv", index=False)

    # Generate figures
    plot_subject_class_counts(
        subject_df, splits, figures_dir / "01_class_counts_by_subject.png"
    )
    plot_example_beat_windows(
        train_df, train_win, fs=360.0, pre_sec=feat_cfg.pre_sec,
        out_path=figures_dir / "02_example_beats_and_windows.png",
    )
    plot_pr_curves(
        y_test, pr_plot_inputs, figures_dir / "03_pr_curves_comparison.png"
    )
    plot_detection_iot_tradeoff(
        results_df, sweep_df, figures_dir / "04_detection_vs_iot_tradeoff.png"
    )

    return {
        "split_summary": split_summary,
        "results_summary": results_df,
        "splits": splits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Lightweight ECG Anomaly Detection experiment on MIT-BIH."
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download missing MIT-BIH records from PhysioNet before running.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for subject split and Isolation Forest.",
    )
    args = parser.parse_args()

    out = run_all(download_if_missing=args.download, seed=args.seed)
    print("\n=== Split Summary ===")
    print(out["split_summary"].to_string(index=False))
    print("\n=== Test Results Summary ===")
    cols = [
        "detector",
        "recall",
        "precision",
        "f1",
        "pr_auc",
        "false_alerts_per_hour",
        "single_beat_median_ms",
        "alerts_and_windows_sent",
        "simulated_byte_reduction_pct",
    ]
    print(out["results_summary"][cols].to_string(index=False))


if __name__ == "__main__":
    main()
