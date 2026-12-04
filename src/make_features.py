"""Causal beat-window and RR-interval feature extraction for MIT-BIH ECG."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.load_data import BEAT_SYMBOLS, TARGET_LABEL_MAP, load_record

RR_FEATURE_COLS: List[str] = [
    "rr_prev_sec",
    "rr_rolling_median_sec",
    "rr_rolling_mad_sec",
    "rr_ratio",
    "rr_rel_diff",
    "rr_robust_z",
    "rr_abs_robust_z",
    "rr_diff_prev_sec",
]

WAVEFORM_STAT_COLS: List[str] = [
    "wf_mean",
    "wf_std",
    "wf_rms",
    "wf_ptp",
]


@dataclass
class FeatureConfig:
    """Configuration for causal beat window and feature extraction."""

    channel: int = 0
    pre_sec: float = 0.20
    post_sec: float = 0.40
    rr_history_len: int = 15
    min_rr_history: int = 5
    mad_floor_sec: float = 0.02

    def pre_samples(self, fs: float) -> int:
        return int(round(self.pre_sec * fs))

    def post_samples(self, fs: float) -> int:
        return int(round(self.post_sec * fs))

    def window_samples(self, fs: float) -> int:
        return self.pre_samples(fs) + self.post_samples(fs)


def extract_record_beats(
    record_name: str,
    data_dir: Path,
    cfg: Optional[FeatureConfig] = None,
) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, int]]:
    """Extract causal RR and waveform features for N and V beats in one record.

    Causal guarantee:
        For beat i, RR features depend ONLY on beat_samples[0..i] (never i+1 or later).
        The ECG window spans [sample_i - pre_samples, sample_i + post_samples),
        introducing an algorithmic lookahead / processing delay of `cfg.post_sec` (0.4 s).

    Returns:
        df: Beat-level feature table for valid N (label=0) and V (label=1) beats.
        windows: Array of shape (len(df), window_samples) with float32 ECG snippets.
        stats: Dictionary summarizing skipped beats (edge, warmup, non-NV).
    """
    if cfg is None:
        cfg = FeatureConfig()

    rec = load_record(record_name, data_dir=data_dir, channel=cfg.channel)
    signal = rec["signal"]
    fs = rec["fs"]
    n_samples = rec["n_samples"]

    pre_n = cfg.pre_samples(fs)
    post_n = cfg.post_samples(fs)
    win_n = pre_n + post_n

    # Filter annotations to physical heartbeats in chronological order.
    ann_samples = rec["ann_sample"]
    ann_symbols = rec["ann_symbol"]
    beat_mask = np.array([str(s) in BEAT_SYMBOLS for s in ann_symbols], dtype=bool)
    beat_samples = ann_samples[beat_mask]
    beat_symbols = ann_symbols[beat_mask]

    order = np.argsort(beat_samples, kind="stable")
    beat_samples = beat_samples[order]
    beat_symbols = beat_symbols[order]

    rows = []
    windows_list = []
    rr_history: List[float] = []

    skipped = {
        "first_beat_no_rr": 0,
        "warmup_rr": 0,
        "edge_window": 0,
        "non_nv_excluded": 0,
    }

    for idx in range(len(beat_samples)):
        sample_idx = int(beat_samples[idx])
        sym = str(beat_symbols[idx])

        if idx == 0:
            skipped["first_beat_no_rr"] += 1
            continue

        # Causal RR interval from previous physical beat to current beat.
        rr_prev = float((sample_idx - int(beat_samples[idx - 1])) / fs)

        # Wait until we have enough earlier RR intervals before evaluating beats.
        if len(rr_history) < cfg.min_rr_history:
            rr_history.append(rr_prev)
            skipped["warmup_rr"] += 1
            continue

        recent_rr = np.asarray(rr_history[-cfg.rr_history_len :], dtype=np.float64)
        rr_med = float(np.median(recent_rr))
        rr_mad = float(np.median(np.abs(recent_rr - rr_med)))
        scale = max(1.4826 * rr_mad, cfg.mad_floor_sec)

        rr_ratio = rr_prev / max(rr_med, 1e-6)
        rr_rel_diff = (rr_prev - rr_med) / max(rr_med, 1e-6)
        rr_robust_z = (rr_prev - rr_med) / scale
        rr_diff_prev = rr_prev - float(rr_history[-1])

        # Update causal RR history AFTER computing features for current beat.
        rr_history.append(rr_prev)

        # Keep only N vs V beats as classification targets (exclude other beat types).
        if sym not in TARGET_LABEL_MAP:
            skipped["non_nv_excluded"] += 1
            continue

        start = sample_idx - pre_n
        end = sample_idx + post_n
        if start < 0 or end > n_samples:
            skipped["edge_window"] += 1
            continue

        win = signal[start:end]
        if win.shape[0] != win_n or not np.all(np.isfinite(win)):
            skipped["edge_window"] += 1
            continue

        wf_mean = float(np.mean(win))
        wf_std = float(np.std(win))
        wf_rms = float(np.sqrt(np.mean(win ** 2)))
        wf_ptp = float(np.ptp(win))

        rows.append(
            {
                "record": rec["record_name"],
                "subject_id": rec["subject_id"],
                "channel_name": rec["sig_name"],
                "fs_hz": fs,
                "beat_index_in_record": idx,
                "sample_idx": sample_idx,
                "time_sec": float(sample_idx / fs),
                "symbol": sym,
                "label": TARGET_LABEL_MAP[sym],
                "rr_prev_sec": rr_prev,
                "rr_rolling_median_sec": rr_med,
                "rr_rolling_mad_sec": rr_mad,
                "rr_ratio": rr_ratio,
                "rr_rel_diff": rr_rel_diff,
                "rr_robust_z": rr_robust_z,
                "rr_abs_robust_z": abs(rr_robust_z),
                "rr_diff_prev_sec": rr_diff_prev,
                "wf_mean": wf_mean,
                "wf_std": wf_std,
                "wf_rms": wf_rms,
                "wf_ptp": wf_ptp,
            }
        )
        windows_list.append(win.astype(np.float32))

    df = pd.DataFrame(rows)
    if windows_list:
        windows = np.stack(windows_list, axis=0)
    else:
        windows = np.empty((0, win_n), dtype=np.float32)

    return df, windows, skipped


def build_dataset(
    records: Iterable[str],
    data_dir: Path,
    cfg: Optional[FeatureConfig] = None,
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Extract features across multiple MIT-BIH records."""
    if cfg is None:
        cfg = FeatureConfig()

    dfs = []
    win_arrays = []
    skip_rows = []

    for rec_name in records:
        df_rec, win_rec, skipped = extract_record_beats(rec_name, data_dir=data_dir, cfg=cfg)
        skip_rows.append({"record": str(rec_name), "kept_nv_beats": len(df_rec), **skipped})
        if len(df_rec) > 0:
            dfs.append(df_rec)
            win_arrays.append(win_rec)

    if dfs:
        full_df = pd.concat(dfs, ignore_index=True)
        full_windows = np.concatenate(win_arrays, axis=0)
    else:
        full_df = pd.DataFrame()
        full_windows = np.empty((0, cfg.window_samples(360.0)), dtype=np.float32)

    skip_df = pd.DataFrame(skip_rows)
    return full_df, full_windows, skip_df
