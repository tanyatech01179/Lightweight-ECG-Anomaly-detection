# Lightweight ECG Anomaly Detection for IoT Healthcare

A simulation study evaluating whether a lightweight on-node detector can identify ventricular ectopic beats (**V beats**) versus normal beats (**N beats**) in ECG recordings while reducing simulated gateway communication volume compared to continuous beat-window transmission.

> **Research Question:** Can a lightweight detector identify V beats in ECG data, and how does sending alerts instead of every beat window affect detection performance and simulated communication volume?

---

## Dataset & Citation

This project uses the **MIT-BIH Arrhythmia Database** (`mitdb`, version 1.0.0) from PhysioNet:
- 48 half-hour, two-channel ambulatory ECG recordings sampled at **360 Hz** from **47 subjects** (records `201` and `202` come from the same subject).
- This prototype uses **Channel 0** (`MLII` in 45 records, `V5` in records `102`, `104`, and `114`).

**Citations:**
- Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Engineering in Medicine and Biology Magazine, 20(3):45–50 (May–June 2001).
- Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, Ivanov PCh, Mark RG, Mietus JE, Moody GB, Peng C-K, Stanley HE. *PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiologic Signals.* Circulation, 101(23):e215–e220 (2000).
- PhysioNet MIT-BIH Database: https://physionet.org/content/mitdb/1.0.0/

### Reference Label Mapping (`N` vs. `V`)
Across all 48 records (`109,494` physical heartbeat annotations):
- **Normal (`0`):** strictly annotation symbol `N` (`75,052` beats)
- **Ventricular Ectopic (`1`):** strictly annotation symbol `V` (`7,130` beats)
- **Excluded from target evaluation:** all other beat types (`27,312` beats, e.g., paced `/`, bundle branch block `L`/`R`, atrial premature `A`, fusion `F`, etc.) and non-beat markers (`+`, `~`, `|`, etc.).
- **Causal RR rule:** Physical heartbeats of *all* beat types are retained when computing beat-to-beat RR intervals so intermediate non-`N`/non-`V` beats do not artificially inflate RR intervals, while only `N` and `V` beats are evaluated as classification targets.

---

## Subject-Grouped Split Method

To prevent subject-specific waveform leakage across splits, records are grouped by `subject_id` before splitting (`src/load_data.py`):
- Records `201` and `202` are merged under `subject_id = "201_202"` so they always stay in the same split.
- Subject `232` has `0` `N` beats and `0` `V` beats (`1,382 A`, `397 R`, `1 j`) and is excluded from N-vs-V split evaluation.
- Remaining 46 subjects are stratified by V-beat presence/burden into fixed train/validation/test groups (`seed=42`):
  - **Train:** 28 subjects (29 records, 14.54 h) — `49,109` evaluated beats (`45,576 N`, `3,533 V`). Records `201` and `202` are both in train.
  - **Validation:** 10 subjects (10 records, 5.02 h) — `18,307` evaluated beats (`16,395 N`, `1,912 V`). Used **only** to select anomaly-score thresholds (maximizing validation F1).
  - **Test (held-out):** 8 subjects (8 records, 4.01 h) — `14,534` evaluated beats (`12,864 N`, `1,670 V`). Evaluated once with frozen models and frozen thresholds.

---

## Methods & Causality

1. **Beat Windows (`src/make_features.py`):**
   - Each beat window spans `0.20 s` before to `0.40 s` after the expert R-peak annotation (`72 + 144 = 216` samples at `360 Hz`).
   - Because the window extends `0.40 s` past the beat center, every detector has an **algorithmic lookahead / processing delay of 0.40 s** (`400 ms`).
2. **Causal RR Features:**
   - Computed solely from current and past beats (`beat_samples[0..i]`), never future beats (`i+1` or later).
   - Rolling median and MAD over the last `15` preceding RR intervals (after a `5`-beat warm-up per record), with a `20 ms` MAD floor.
3. **Detectors (`src/detectors.py`):**
   - **RR Threshold (Baseline):** Rule-based robust z-score `|rr_prev - rr_median| / max(1.4826 * MAD, 0.02)`.
   - **Isolation Forest (`RR Only`):** Trained on **normal (`N`) training beats only**, using the exact same 8 causal RR features.
   - **Isolation Forest (`RR + Waveform Stats`):** Adds window `mean`, `std`, `RMS`, and `peak-to-peak` amplitude.
   - **Isolation Forest (`RR + Waveform + PCA`):** Adds 8 PCA components fit strictly on mean-centered normal training beat windows.

---

## Simulated IoT Packet Format

Implemented in `src/simulate_iot.py` (software byte/packet simulation only):
- **Continuous Beat-Window Packet (`450 bytes`):** `12 B` header + `4 B` timestamp + `432 B` waveform (`216 × int16` samples) + `2 B` CRC-16.
- **Alert + ECG Window Packet (`458 bytes`):** `12 B` header + `4 B` timestamp + `8 B` alert metadata (`RR_ms`, `rolling_med_ms`, `float32` score) + `432 B` waveform + `2 B` CRC-16.
- **Periodic Normal Summary Packet (`26 bytes`):** `12 B` header + `12 B` summary payload + `2 B` CRC-16, emitted once every `30 s` interval per record. (A conservative `20 B` per-beat summary variant is also recorded in `results/metrics/test_results_summary.csv`.)

---

## Held-Out Test Results (`8` Subjects, `4.01` Hours, `14,534` Beats)

| Detector | Recall | Precision | F1 | PR-AUC | False Alerts / hr | Host Median Latency (ms/beat) | Alerts Sent (of 14,534) | Simulated Bytes Sent | Byte Reduction vs. Continuous |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Continuous Baseline (no filter) | — | — | — | — | — | — | 14,534 windows | 6,540,300 B | 0.0% |
| RR Threshold (Baseline) | 0.649 | 0.146 | 0.239 | 0.205 | 1,575.9 | 0.024 | 7,406 | 3,404,636 B | 47.9% |
| Isolation Forest (RR Only) | 0.447 | 0.456 | 0.452 | 0.422 | 221.8 | 4.990 | 1,637 | 762,434 B | 88.3% |
| Isolation Forest (RR + Waveform Stats) | 0.352 | 0.474 | 0.404 | 0.442 | 162.7 | 4.957 | 1,241 | 581,066 B | 91.1% |
| **Isolation Forest (RR + Waveform + PCA)** | **0.743** | **0.797** | **0.769** | **0.780** | **78.8** | **5.355** | **1,557** | **725,794 B** | **88.9%** |

Key takeaways:
- Using **RR intervals alone**, Isolation Forest raises precision (`0.146 -> 0.456`) and PR-AUC (`0.205 -> 0.422`) over the simple RR threshold, cutting false alerts by ~7×, though recall drops (`0.649 -> 0.447`).
- Adding **summary waveform stats alone** achieves `91.1%` byte reduction largely by under-alerting (`0.352` recall), illustrating why communication savings must be judged alongside recall.
- Adding **mean-centered waveform PCA** (`8` components) boosts test PR-AUC to `0.780` and F1 to `0.769` while avoiding `88.9%` of simulated bytes (`725,794 B` vs. `6,540,300 B`) and lowering false alerts/hour by 20× relative to the RR baseline.

Generated artifacts in `results/`:
- Metrics & tables: `results/metrics/record_summary.csv`, `results/metrics/subject_summary.csv`, `results/metrics/split_summary.csv`, `results/metrics/test_results_summary.csv`, `results/metrics/test_results_by_subject.csv`, `results/metrics/threshold_tradeoff_sweep.csv`
- Figures: `results/figures/01_class_counts_by_subject.png`, `02_example_beats_and_windows.png`, `03_pr_curves_comparison.png`, `04_detection_vs_iot_tradeoff.png`

---

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the full pipeline using local data in `data/mitdb/` (default):**
   ```bash
   python -m src.run_experiment
   ```
   *(If `data/mitdb/` is not yet populated on a fresh machine, pass `--download` once to fetch the 48 MIT-BIH records from PhysioNet:)*
   ```bash
   python -m src.run_experiment --download
   ```
3. **Run unit tests:**
   ```bash
   python -c "from tests import test_pipeline as t; t.test_records_201_and_202_share_subject_and_split(); t.test_iot_packet_byte_accounting(); t.test_detectors_fit_calibrate_predict_synthetic(); print('ALL UNIT TESTS PASSED')"
   ```
4. **Explore interactively:** Open `notebooks/explore_records.ipynb`.

---

## Limitations

- **Annotated beat centers, not live R-peak detection:** Beat windows are centered on MIT-BIH expert annotations rather than an automatic QRS detector running on a raw ECG stream. Therefore, this study evaluates *beat classification after beat localization*, not an end-to-end live ECG monitor; a separate causal R-peak detector would be required for streaming deployment.
- **Host computer timing, not embedded sensor latency:** Processing times (`~5 ms` median single-beat Python/scikit-learn call on the host computer, or `~0.004 ms/beat` in batch) reflect desktop CPU execution and cannot be reported as microcontroller or wearable sensor latency.
- **Simulated bytes, not battery or energy savings:** Communication reductions are calculated from simulated packet counts and byte sizes (`450 B`, `458 B`, `26 B`). Without measuring actual radio duty cycle, retransmissions, and MCU wakeups on physical hardware, these figures represent **simulated data transmission savings**, not real battery savings.
- **Dataset and clinical scope:** MIT-BIH was recorded decades ago from 47 subjects at one clinical center and does not represent modern wearable sensors, motion artifacts, or broad patient populations. Focusing strictly on `N` vs. `V` beats excludes other clinically important arrhythmias, and these metrics do not establish clinical reliability.
