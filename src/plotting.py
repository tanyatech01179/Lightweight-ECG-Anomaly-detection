"""Publication-quality figures for ECG anomaly detection and IoT simulation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve


def set_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
        }
    )


def plot_subject_class_counts(
    subject_df: pd.DataFrame,
    splits: Dict[str, List[str]],
    out_path: Path,
) -> None:
    """Plot N and V beat counts by subject, colored by subject-grouped split."""
    set_plot_style()

    split_map = {}
    for s in splits["train_subjects"]:
        split_map[s] = "Train"
    for s in splits["val_subjects"]:
        split_map[s] = "Validation"
    for s in splits["test_subjects"]:
        split_map[s] = "Test"
    for s in splits.get("excluded_subjects_no_NV", []):
        split_map[s] = "Excluded (0 N/V)"

    df = subject_df.copy()
    df["split"] = df["subject_id"].map(split_map).fillna("Other")
    df = df.sort_values(["V_beats", "N_beats"], ascending=[False, False]).reset_index(drop=True)

    fig, axes = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True)
    x = np.arange(len(df))
    palette = {
        "Train": "#2b6cb0",
        "Validation": "#d69e2e",
        "Test": "#c53030",
        "Excluded (0 N/V)": "#718096",
    }
    colors = [palette.get(sp, "#4a5568") for sp in df["split"]]

    axes[0].bar(x, df["N_beats"], color=colors, alpha=0.88)
    axes[0].set_ylabel("Normal (N) Beats")
    axes[0].set_title("MIT-BIH Beat Counts by Subject (47 Subjects; Records 201 & 202 Merged)")

    axes[1].bar(x, df["V_beats"], color=colors, alpha=0.88)
    axes[1].set_ylabel("Ventricular Ectopic (V) Beats")
    axes[1].set_xlabel("Subject ID (sorted by V-beat count)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df["subject_id"], rotation=65, ha="right", fontsize=8)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=col, alpha=0.88, label=lbl)
        for lbl, col in palette.items()
        if lbl in set(df["split"])
    ]
    axes[0].legend(handles=handles, frameon=False, ncol=4, loc="upper right")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_example_beat_windows(
    df: pd.DataFrame,
    windows: np.ndarray,
    fs: float,
    pre_sec: float,
    out_path: Path,
) -> None:
    """Plot average ± SD beat morphology for N vs V beats plus individual examples."""
    set_plot_style()
    n_samples = windows.shape[1]
    t_ms = (np.arange(n_samples) / fs - pre_sec) * 1000.0

    centered = windows - np.mean(windows, axis=1, keepdims=True)
    n_mask = df["label"].to_numpy() == 0
    v_mask = df["label"].to_numpy() == 1

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), sharey=True)

    for ax, mask, title, color in [
        (axes[0], n_mask, f"Normal (N) Beat Windows (n={int(np.sum(n_mask)):,})", "#2b6cb0"),
        (axes[1], v_mask, f"Ventricular Ectopic (V) Beat Windows (n={int(np.sum(v_mask)):,})", "#c53030"),
    ]:
        sub = centered[mask]
        # Sample up to 30 faint individual traces for visual context
        rng = np.random.default_rng(42)
        if len(sub) > 0:
            pick = rng.choice(len(sub), size=min(25, len(sub)), replace=False)
            for idx in pick:
                ax.plot(t_ms, sub[idx], color=color, alpha=0.14, linewidth=0.8)
            mean_w = np.mean(sub, axis=0)
            std_w = np.std(sub, axis=0)
            ax.plot(t_ms, mean_w, color=color, linewidth=2.2, label="Mean waveform")
            ax.fill_between(
                t_ms,
                mean_w - std_w,
                mean_w + std_w,
                color=color,
                alpha=0.2,
                label="±1 SD",
            )
        ax.axvline(0.0, color="#2d3748", linestyle="--", linewidth=1.0, label="R-peak annotation (0 ms)")
        ax.set_title(title)
        ax.set_xlabel("Time relative to R-peak annotation (ms)")
        ax.legend(frameon=False, fontsize=8, loc="upper right")

    axes[0].set_ylabel("Mean-centered ECG amplitude (mV)")
    fig.suptitle("Fixed 216-Sample Beat Window (-200 ms to +400 ms @ 360 Hz)", y=1.02)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_pr_curves(
    y_true: np.ndarray,
    detector_outputs: List[Tuple[str, np.ndarray, np.ndarray, float]],
    out_path: Path,
) -> None:
    """Plot Precision-Recall curves and chosen operating points on held-out test subjects.

    detector_outputs: list of (name, scores, y_pred, pr_auc).
    """
    set_plot_style()
    fig, ax = plt.subplots(figsize=(7.2, 5.5))

    colors = ["#4a5568", "#2b6cb0", "#2f855a", "#c53030", "#805ad5"]
    baseline_rate = float(np.mean(y_true))

    for i, (name, scores, y_pred, pr_auc) in enumerate(detector_outputs):
        col = colors[i % len(colors)]
        prec, rec, _ = precision_recall_curve(y_true, scores)
        ax.plot(rec, prec, color=col, linewidth=2.0, label=f"{name} (PR-AUC = {pr_auc:.3f})")

        # Operating point at validation-selected threshold
        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        op_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        op_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        ax.scatter([op_rec], [op_prec], color=col, edgecolor="white", s=70, zorder=5)

    ax.axhline(
        baseline_rate,
        color="#a0aec0",
        linestyle=":",
        linewidth=1.2,
        label=f"No-skill baseline (V prevalence = {baseline_rate:.3f})",
    )
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Recall (Fraction of V Beats Detected)")
    ax.set_ylabel("Precision")
    ax.set_title("Held-Out Test Precision-Recall Curves (Dots = Val-Selected Threshold)")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_detection_iot_tradeoff(
    summary_df: pd.DataFrame,
    sweep_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot detector comparison (Recall/F1/False Alerts vs Bytes Saved) and threshold sweep."""
    set_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))

    # Left panel: Detector bar comparison (Recall, F1, Byte Reduction %)
    names = summary_df["detector"].tolist()
    x = np.arange(len(names))
    w = 0.25

    axes[0].bar(x - w, summary_df["recall"] * 100.0, width=w, color="#2b6cb0", label="Recall (%)")
    axes[0].bar(x, summary_df["f1"] * 100.0, width=w, color="#2f855a", label="F1 Score (%)")
    axes[0].bar(
        x + w,
        summary_df["simulated_byte_reduction_pct"],
        width=w,
        color="#d69e2e",
        label="Simulated Bytes Avoided (%)",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, 122)
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title("Detection Quality vs. Simulated Data Reduction (Test Set)")
    axes[0].legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center")

    for xi, (_, row) in zip(x, summary_df.iterrows()):
        top_y = max(row["recall"] * 100.0, row["f1"] * 100.0, row["simulated_byte_reduction_pct"])
        axes[0].text(
            xi,
            top_y + 2.5,
            f"{row['false_alerts_per_hour']:.1f} FA/hr",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#c53030",
            fontweight="bold",
        )

    # Right panel: Threshold sweep tradeoff for best IF model (Recall & Byte Reduction vs FA/hr)
    ax2 = axes[1]
    ax2.plot(
        sweep_df["false_alerts_per_hour"],
        sweep_df["recall"] * 100.0,
        marker="o",
        markersize=4,
        color="#2b6cb0",
        linewidth=2.0,
        label="V-Beat Recall (%)",
    )
    ax2.plot(
        sweep_df["false_alerts_per_hour"],
        sweep_df["simulated_byte_reduction_pct"],
        marker="s",
        markersize=4,
        color="#d69e2e",
        linewidth=2.0,
        label="Simulated Bytes Avoided (%)",
    )
    ax2.set_xlabel("False Alerts per Hour (Held-Out Test Subjects)")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("Alert Threshold Tradeoff (Isolation Forest RR+Waveform+PCA)")
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
