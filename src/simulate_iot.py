"""Simulated IoT gateway communication accounting for ECG anomaly detection.

This is a software simulation measuring simulated packets and bytes transmitted
under explicit packet formats. It does NOT measure physical radio energy or
battery life on hardware.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PacketSpec:
    """Explicit byte-level packet format specification for the IoT simulation.

    Window payload assumes 216 samples (0.6 s at 360 Hz) encoded as signed 16-bit
    integers (2 bytes/sample = 432 bytes), matching standard 11-12 bit wearable ADC
    storage without lossy compression.
    """

    samples_per_window: int = 216
    bytes_per_sample: int = 2
    header_bytes: int = 12       # sync(2) + msg_type(1) + flags(1) + ts_ms(4) + len(2) + seq(2)
    crc_bytes: int = 2           # CRC-16 trailer
    alert_meta_bytes: int = 8    # rr_ms(2) + rr_med_ms(2) + anomaly_score_f32(4)
    summary_payload_bytes: int = 12  # period_start_ts(4) + beat_cnt(2) + med_rr(2) + mad_rr(2) + max_score_q16(2)
    summary_period_sec: float = 30.0  # One summary packet emitted per 30 s normal interval
    per_beat_summary_payload_bytes: int = 6  # Alternative conservative policy: ts_delta(2) + rr_ms(2) + flags(2)

    @property
    def waveform_bytes(self) -> int:
        return self.samples_per_window * self.bytes_per_sample  # 432 bytes

    @property
    def continuous_beat_packet_bytes(self) -> int:
        # header(12) + timestamp(4) + waveform(432) + crc(2) = 450 bytes
        return self.header_bytes + 4 + self.waveform_bytes + self.crc_bytes

    @property
    def alert_window_packet_bytes(self) -> int:
        # header(12) + timestamp(4) + alert_meta(8) + waveform(432) + crc(2) = 458 bytes
        return self.header_bytes + 4 + self.alert_meta_bytes + self.waveform_bytes + self.crc_bytes

    @property
    def periodic_summary_packet_bytes(self) -> int:
        # header(12) + summary_payload(12) + crc(2) = 26 bytes
        return self.header_bytes + self.summary_payload_bytes + self.crc_bytes

    @property
    def per_beat_summary_packet_bytes(self) -> int:
        # header(12) + per_beat_payload(6) + crc(2) = 20 bytes
        return self.header_bytes + self.per_beat_summary_payload_bytes + self.crc_bytes


def simulate_iot_transmission(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    record_durations_sec: Dict[str, float],
    spec: PacketSpec | None = None,
) -> Dict[str, float]:
    """Simulate continuous vs. alert-based ECG transmission over a dataset split.

    Continuous policy:
        Sends every evaluated beat window (450 bytes/beat).

    Alert-based policy (primary):
        Sends an alert + ECG window packet (458 bytes) whenever y_pred == 1,
        and sends one compact periodic summary packet (26 bytes) for each
        `spec.summary_period_sec` (30 s) interval in each record that contains
        at least one normal (non-alert) beat (or heartbeat keepalive).

    Also computes a conservative per-beat summary sensitivity figure where every
    non-alert beat emits a 20-byte micro-summary packet instead of periodic summaries.
    """
    if spec is None:
        spec = PacketSpec()

    y_pred = np.asarray(y_pred, dtype=int)
    n_beats = int(len(df))
    n_alerts = int(np.sum(y_pred == 1))
    n_normal_pred = n_beats - n_alerts

    # Continuous transmission: 1 ECG window packet per beat
    continuous_packets = n_beats
    continuous_bytes = continuous_packets * spec.continuous_beat_packet_bytes

    # Alert-based transmission: 1 alert+window packet per flagged beat + periodic summaries
    work = df[["record", "time_sec"]].copy()
    work["y_pred"] = y_pred

    n_summary_packets = 0
    for rec, grp in work.groupby("record"):
        dur_sec = record_durations_sec.get(str(rec), float(grp["time_sec"].max()))
        n_intervals = int(np.ceil(dur_sec / spec.summary_period_sec))
        # Emit a periodic summary for every 30s interval in the monitored record
        # (even if alerts occurred, or for normal periods; keeping 1 summary per
        # 30s interval is conservative and ensures gateway liveness visibility).
        n_summary_packets += max(1, n_intervals)

    alert_window_bytes = n_alerts * spec.alert_window_packet_bytes
    periodic_summary_bytes = n_summary_packets * spec.periodic_summary_packet_bytes
    alert_policy_total_bytes = alert_window_bytes + periodic_summary_bytes
    alert_policy_total_packets = n_alerts + n_summary_packets

    bytes_avoided = continuous_bytes - alert_policy_total_bytes
    reduction_pct = (100.0 * bytes_avoided / continuous_bytes) if continuous_bytes > 0 else 0.0

    # Conservative alternative: per-beat compact summary (20 B) for every non-alert beat
    per_beat_summary_total_bytes = (
        alert_window_bytes + n_normal_pred * spec.per_beat_summary_packet_bytes
    )
    per_beat_reduction_pct = (
        100.0 * (continuous_bytes - per_beat_summary_total_bytes) / continuous_bytes
        if continuous_bytes > 0
        else 0.0
    )

    total_hours = sum(record_durations_sec.get(str(r), 0.0) for r in df["record"].unique()) / 3600.0

    return {
        "n_beats_evaluated": n_beats,
        "alerts_and_windows_sent": n_alerts,
        "periodic_summaries_sent": int(n_summary_packets),
        "continuous_packets": int(continuous_packets),
        "continuous_bytes": int(continuous_bytes),
        "alert_policy_packets": int(alert_policy_total_packets),
        "alert_window_bytes": int(alert_window_bytes),
        "periodic_summary_bytes": int(periodic_summary_bytes),
        "alert_policy_total_bytes": int(alert_policy_total_bytes),
        "simulated_bytes_avoided": int(bytes_avoided),
        "simulated_byte_reduction_pct": float(reduction_pct),
        "per_beat_summary_total_bytes": int(per_beat_summary_total_bytes),
        "per_beat_summary_reduction_pct": float(per_beat_reduction_pct),
        "continuous_kbps": float((continuous_bytes * 8.0) / (total_hours * 3600.0 * 1000.0))
        if total_hours > 0
        else 0.0,
        "alert_policy_kbps": float((alert_policy_total_bytes * 8.0) / (total_hours * 3600.0 * 1000.0))
        if total_hours > 0
        else 0.0,
    }
