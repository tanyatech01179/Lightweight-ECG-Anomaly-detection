"""Data loading, annotation inspection, and subject-grouped splitting for MIT-BIH."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import wfdb

# Standard MIT-BIH beat annotation symbols (excluding non-beat markers such as
# rhythm changes '+', signal quality '~', isolated QRS-like artifacts '|', etc.)
BEAT_SYMBOLS = {
    "N", "L", "R", "B", "A", "a", "J", "S",
    "V", "r", "F", "e", "j", "n", "E", "/",
    "f", "Q", "?",
}

# Binary target mapping for this project: strictly normal ('N') vs PVC ('V').
# All other beat symbols are excluded from classification targets while still
# participating in beat-to-beat RR interval calculation.
TARGET_LABEL_MAP: Dict[str, int] = {"N": 0, "V": 1}

# In MIT-BIH Arrhythmia Database, records 201 and 202 come from the same subject.
SAME_SUBJECT_RECORDS: Dict[str, str] = {
    "201": "201_202",
    "202": "201_202",
}

# Official 48 records of the MIT-BIH Arrhythmia Database (PhysioNet mitdb 1.0.0)
MITDB_RECORDS: Tuple[str, ...] = (
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119", "121",
    "122", "123", "124",
    "200", "201", "202", "203", "205", "207", "208", "209", "210", "212",
    "213", "214", "215", "217", "219", "220", "221", "222", "223", "228",
    "230", "231", "232", "233", "234",
)


def get_subject_id(record_name: str) -> str:
    """Return the subject identifier for a MIT-BIH record name."""
    rec = str(record_name)
    return SAME_SUBJECT_RECORDS.get(rec, rec)


def _record_files_present(data_dir: Path, rec: str) -> bool:
    return all(
        (data_dir / f"{rec}.{ext}").exists() and (data_dir / f"{rec}.{ext}").stat().st_size > 0
        for ext in ("dat", "hea", "atr")
    )


def download_mitdb(data_dir: Path) -> List[str]:
    """Download missing MIT-BIH Arrhythmia Database records into `data_dir`.

    Checks local files against `MITDB_RECORDS` first so no network request is
    made when all 48 records are already present locally.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    record_list = list(MITDB_RECORDS)

    missing = [rec for rec in record_list if not _record_files_present(data_dir, rec)]
    if missing:
        print(f"Downloading {len(missing)} MIT-BIH records to {data_dir}...")
        wfdb.dl_database("mitdb", dl_dir=str(data_dir), records=missing)
    return record_list


def list_local_records(data_dir: Path) -> List[str]:
    """List MIT-BIH record names present locally in `data_dir`."""
    data_dir = Path(data_dir)
    records = sorted(
        p.stem
        for p in data_dir.glob("*.hea")
        if (data_dir / f"{p.stem}.dat").exists() and (data_dir / f"{p.stem}.atr").exists()
    )
    return records


def load_record(
    record_name: str,
    data_dir: Path,
    channel: int = 0,
) -> dict:
    """Load one MIT-BIH ECG signal channel and its reference annotations."""
    rec_path = str(Path(data_dir) / str(record_name))
    record = wfdb.rdrecord(rec_path, channels=[channel])
    ann = wfdb.rdann(rec_path, "atr")

    signal = record.p_signal[:, 0].astype(np.float64)
    fs = float(record.fs)
    sig_name = record.sig_name[0] if record.sig_name else f"ch{channel}"

    samples = np.asarray(ann.sample, dtype=np.int64)
    symbols = np.asarray(ann.symbol, dtype=object)

    return {
        "record_name": str(record_name),
        "subject_id": get_subject_id(record_name),
        "fs": fs,
        "sig_name": sig_name,
        "n_samples": int(signal.shape[0]),
        "duration_sec": float(signal.shape[0] / fs),
        "signal": signal,
        "ann_sample": samples,
        "ann_symbol": symbols,
    }


def inspect_database(
    data_dir: Path,
    records: Optional[Iterable[str]] = None,
    channel: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load and summarize all records: sampling rate, channel, beat counts per class.

    Returns:
        record_summary_df: One row per record with load status, sampling rate,
            duration, N count, V count, other beat counts, and non-beat markers.
        subject_summary_df: Aggregated counts per subject (merging 201 and 202).
    """
    data_dir = Path(data_dir)
    if records is None:
        records = list_local_records(data_dir)

    rows = []
    all_symbols_seen = set()

    for rec_name in records:
        try:
            rec = load_record(rec_name, data_dir=data_dir, channel=channel)
            symbols = rec["ann_symbol"]
            unique_syms, counts = np.unique(symbols, return_counts=True)
            sym_counts = {str(s): int(c) for s, c in zip(unique_syms, counts)}
            all_symbols_seen.update(sym_counts.keys())

            n_count = sym_counts.get("N", 0)
            v_count = sym_counts.get("V", 0)
            total_beats = sum(c for s, c in sym_counts.items() if s in BEAT_SYMBOLS)
            other_beats = total_beats - n_count - v_count
            non_beat_ann = sum(c for s, c in sym_counts.items() if s not in BEAT_SYMBOLS)

            row = {
                "record": rec["record_name"],
                "subject_id": rec["subject_id"],
                "loaded_ok": True,
                "fs_hz": rec["fs"],
                "channel_name": rec["sig_name"],
                "n_samples": rec["n_samples"],
                "duration_min": rec["duration_sec"] / 60.0,
                "N_beats": n_count,
                "V_beats": v_count,
                "other_beats": other_beats,
                "total_beats": total_beats,
                "non_beat_annotations": non_beat_ann,
                "V_pct_of_NV": (100.0 * v_count / (n_count + v_count))
                if (n_count + v_count) > 0
                else 0.0,
                "symbol_breakdown": json.dumps(sym_counts, sort_keys=True),
            }
        except Exception as exc:  # pragma: no cover - defensive logging
            row = {
                "record": str(rec_name),
                "subject_id": get_subject_id(rec_name),
                "loaded_ok": False,
                "error": str(exc),
            }
        rows.append(row)

    record_df = pd.DataFrame(rows)

    ok_df = record_df[record_df["loaded_ok"]].copy()
    subject_df = (
        ok_df.groupby("subject_id", as_index=False)
        .agg(
            records=("record", lambda s: ",".join(sorted(s))),
            n_records=("record", "count"),
            duration_min=("duration_min", "sum"),
            N_beats=("N_beats", "sum"),
            V_beats=("V_beats", "sum"),
            other_beats=("other_beats", "sum"),
            total_beats=("total_beats", "sum"),
        )
        .sort_values("subject_id")
        .reset_index(drop=True)
    )
    denom = subject_df["N_beats"] + subject_df["V_beats"]
    subject_df["V_pct_of_NV"] = np.where(denom > 0, 100.0 * subject_df["V_beats"] / denom, 0.0)

    return record_df, subject_df


def make_subject_splits(
    subject_df: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    seed: int = 42,
    min_nv_beats: int = 1,
) -> Dict[str, List[str]]:
    """Create deterministic, stratified-by-V-presence subject-grouped splits.

    Subjects with zero N+V beats (e.g., purely paced or bundle-branch-block records)
    are still assigned to a split so every subject is accounted for, while
    subjects with V beats are stratified across train, val, and test so each
    split contains a representative share of subjects with V beats and normal-only
    subjects.

    Note: Records 201 and 202 share subject_id '201_202', guaranteeing they stay
    in the same split.
    """
    rng = np.random.default_rng(seed)

    eligible = subject_df[subject_df["N_beats"] + subject_df["V_beats"] >= min_nv_beats].copy()
    excluded = subject_df[subject_df["N_beats"] + subject_df["V_beats"] < min_nv_beats].copy()

    # Stratify eligible subjects into 3 V-burden tiers: no V, moderate V, high V
    has_v = eligible[eligible["V_beats"] > 0].sort_values("V_beats").copy()
    no_v = eligible[eligible["V_beats"] == 0].copy()

    def _assign_group(sub_ids: np.ndarray) -> Tuple[List[str], List[str], List[str]]:
        shuffled = sub_ids.copy()
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = max(1, int(round(train_frac * n))) if n >= 3 else max(1, n - 1)
        n_val = max(1, int(round(val_frac * n))) if n >= 3 else (1 if n == 2 else 0)
        if n_train + n_val >= n and n >= 3:
            n_val = max(1, n - n_train - 1)
        train_ids = shuffled[:n_train].tolist()
        val_ids = shuffled[n_train : n_train + n_val].tolist()
        test_ids = shuffled[n_train + n_val :].tolist()
        return train_ids, val_ids, test_ids

    # Split V-containing subjects across quantile bins so high-V subjects aren't
    # concentrated in a single split.
    train_s, val_s, test_s = [], [], []
    if len(has_v) >= 6:
        half = len(has_v) // 2
        for subset in (has_v.iloc[:half], has_v.iloc[half:]):
            tr, va, te = _assign_group(subset["subject_id"].to_numpy())
            train_s.extend(tr)
            val_s.extend(va)
            test_s.extend(te)
    elif len(has_v) > 0:
        tr, va, te = _assign_group(has_v["subject_id"].to_numpy())
        train_s.extend(tr)
        val_s.extend(va)
        test_s.extend(te)

    if len(no_v) > 0:
        tr, va, te = _assign_group(no_v["subject_id"].to_numpy())
        train_s.extend(tr)
        val_s.extend(va)
        test_s.extend(te)

    # Also track any subjects with < min_nv_beats in excluded list
    return {
        "train_subjects": sorted(train_s),
        "val_subjects": sorted(val_s),
        "test_subjects": sorted(test_s),
        "excluded_subjects_no_NV": sorted(excluded["subject_id"].tolist()),
    }
