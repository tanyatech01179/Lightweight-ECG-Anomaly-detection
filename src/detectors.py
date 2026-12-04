"""Lightweight ECG anomaly detectors: RR-threshold baseline and Isolation Forest."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import StandardScaler

from src.make_features import RR_FEATURE_COLS, WAVEFORM_STAT_COLS


def select_threshold_max_f1(
    y_true: np.ndarray,
    scores: np.ndarray,
    min_precision: float = 0.0,
) -> Tuple[float, Dict[str, float]]:
    """Select an anomaly-score threshold on validation data maximizing F1.

    Uses `precision_recall_curve` across all unique score cutoffs so no grid
    resolution is lost.
    """
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)

    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    # precision_recall_curve returns len(thresholds) == len(precisions) - 1
    p = precisions[:-1]
    r = recalls[:-1]
    denom = p + r
    f1s = np.divide(2.0 * p * r, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)

    if min_precision > 0.0:
        valid = p >= min_precision
        if np.any(valid):
            f1s = np.where(valid, f1s, -1.0)

    best_idx = int(np.argmax(f1s))
    best_thresh = float(thresholds[best_idx])
    info = {
        "val_threshold": best_thresh,
        "val_precision": float(p[best_idx]),
        "val_recall": float(r[best_idx]),
        "val_f1": float(f1s[best_idx]),
    }
    return best_thresh, info


@dataclass
class RRThresholdDetector:
    """Rule-based causal RR-interval deviation detector.

    Flags a beat when |rr_prev - rr_rolling_median| / max(1.4826 * MAD, floor)
    meets or exceeds `threshold`.
    """

    name: str = "RR Threshold (Baseline)"
    score_col: str = "rr_abs_robust_z"
    threshold: Optional[float] = None

    def fit(self, train_df: pd.DataFrame, train_windows: Optional[np.ndarray] = None) -> "RRThresholdDetector":
        # Rule-based baseline has no learned parameters from training beats;
        # its threshold is calibrated on validation subjects.
        return self

    def score(self, df: pd.DataFrame, windows: Optional[np.ndarray] = None) -> np.ndarray:
        return df[self.score_col].to_numpy(dtype=np.float64)

    def calibrate_threshold(
        self,
        val_df: pd.DataFrame,
        val_windows: Optional[np.ndarray] = None,
        min_precision: float = 0.0,
    ) -> Dict[str, float]:
        val_scores = self.score(val_df, val_windows)
        y_val = val_df["label"].to_numpy(dtype=int)
        thresh, info = select_threshold_max_f1(y_val, val_scores, min_precision=min_precision)
        self.threshold = thresh
        return info

    def predict(self, df: pd.DataFrame, windows: Optional[np.ndarray] = None) -> np.ndarray:
        if self.threshold is None:
            raise RuntimeError("Detector threshold has not been calibrated or set.")
        return (self.score(df, windows) >= self.threshold).astype(int)


class IsolationForestDetector:
    """Isolation Forest trained exclusively on normal (N) beats from training subjects.

    Supports three feature modes:
        - 'rr': causal RR-interval features only
        - 'rr_wf_stats': causal RR features + window summary statistics
        - 'rr_wf_pca': causal RR features + window summary stats + PCA on
          mean-centered beat windows (fit strictly on training normal beats)
    """

    def __init__(
        self,
        name: str,
        feature_mode: str = "rr",
        n_pca_components: int = 8,
        n_estimators: int = 100,
        max_samples: int | str = 256,
        random_state: int = 42,
    ) -> None:
        if feature_mode not in {"rr", "rr_wf_stats", "rr_wf_pca"}:
            raise ValueError(f"Unsupported feature_mode: {feature_mode}")
        self.name = name
        self.feature_mode = feature_mode
        self.n_pca_components = n_pca_components
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state

        self.tabular_cols: List[str] = list(RR_FEATURE_COLS)
        if feature_mode in {"rr_wf_stats", "rr_wf_pca"}:
            self.tabular_cols.extend(WAVEFORM_STAT_COLS)

        self.pca: Optional[PCA] = None
        self.scaler: Optional[StandardScaler] = None
        self.model: Optional[IsolationForest] = None
        self.threshold: Optional[float] = None

    @staticmethod
    def _center_windows(windows: np.ndarray) -> np.ndarray:
        # Remove per-beat DC offset / baseline wander before PCA morphology projection.
        return windows.astype(np.float64) - np.mean(windows, axis=1, keepdims=True)

    def _build_feature_matrix(
        self,
        df: pd.DataFrame,
        windows: Optional[np.ndarray],
        fit_transforms: bool = False,
    ) -> np.ndarray:
        X_tab = df[self.tabular_cols].to_numpy(dtype=np.float64)

        if self.feature_mode == "rr_wf_pca":
            if windows is None:
                raise ValueError("Waveform windows are required for 'rr_wf_pca' mode.")
            centered = self._center_windows(windows)
            if fit_transforms:
                self.pca = PCA(
                    n_components=self.n_pca_components,
                    random_state=self.random_state,
                )
                X_pca = self.pca.fit_transform(centered)
            else:
                if self.pca is None:
                    raise RuntimeError("PCA transformer is not fitted.")
                X_pca = self.pca.transform(centered)
            X = np.hstack([X_tab, X_pca])
        else:
            X = X_tab

        if fit_transforms:
            self.scaler = StandardScaler()
            X = self.scaler.fit_transform(X)
        else:
            if self.scaler is None:
                raise RuntimeError("Feature scaler is not fitted.")
            X = self.scaler.transform(X)

        return X

    def fit(
        self,
        train_df: pd.DataFrame,
        train_windows: Optional[np.ndarray] = None,
    ) -> "IsolationForestDetector":
        """Fit PCA (if enabled), scaler, and Isolation Forest on normal training beats ONLY."""
        normal_mask = train_df["label"].to_numpy(dtype=int) == 0
        normal_df = train_df.iloc[normal_mask]
        normal_windows = train_windows[normal_mask] if train_windows is not None else None

        X_train = self._build_feature_matrix(normal_df, normal_windows, fit_transforms=True)

        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination="auto",
            random_state=self.random_state,
            n_jobs=1,
        )
        self.model.fit(X_train)
        return self

    def score(self, df: pd.DataFrame, windows: Optional[np.ndarray] = None) -> np.ndarray:
        """Return anomaly scores where higher values indicate stronger anomaly evidence."""
        if self.model is None:
            raise RuntimeError("IsolationForestDetector must be fitted before scoring.")
        X = self._build_feature_matrix(df, windows, fit_transforms=False)
        return -self.model.decision_function(X)

    def calibrate_threshold(
        self,
        val_df: pd.DataFrame,
        val_windows: Optional[np.ndarray] = None,
        min_precision: float = 0.0,
    ) -> Dict[str, float]:
        """Choose anomaly-score threshold on validation subjects only."""
        val_scores = self.score(val_df, val_windows)
        y_val = val_df["label"].to_numpy(dtype=int)
        thresh, info = select_threshold_max_f1(y_val, val_scores, min_precision=min_precision)
        self.threshold = thresh
        return info

    def predict(self, df: pd.DataFrame, windows: Optional[np.ndarray] = None) -> np.ndarray:
        if self.threshold is None:
            raise RuntimeError("Detector threshold has not been calibrated or set.")
        return (self.score(df, windows) >= self.threshold).astype(int)
