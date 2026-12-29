# Coupling Stress Tests & Confound Audit (`coupling/stress_tests/`)

[← Coupling Figures](../README.md) · [All Figure Categories](../../README.md) · [Root `PLOTS.md`](../../../../PLOTS.md)

Reproducible audit testing whether the N2 spindle/sigma–ECG coupling results (`r = +0.18` at `0 s`, `dHR/dt = -0.13` at `+5 s`, infraslow crest locking) could be artifacts of **alpha/arousal EEG leakage**, **sleep-stage transitions**, **transient autonomic HR surges**, or **miscalibrated surrogate tests**.

![N2 Spindle-ECG Coupling Stress-Test Summary](stress_test_summary.png)

- **Script:** [`run_coupling_stress_tests.py`](../../../../initial_edf_parsing/coupling/stress_tests/run_coupling_stress_tests.py)
- **CSV Proof Tables:** [`outputs/reports/coupling_stress_tests/`](../../../reports/coupling_stress_tests/)
  - [`test1_spindle_specificity.csv`](../../../reports/coupling_stress_tests/test1_spindle_specificity.csv)
  - [`test2_ccf_arousal_trim_summary.csv`](../../../reports/coupling_stress_tests/test2_ccf_arousal_trim_summary.csv)
  - [`test2_ccf_arousal_trim_per_recording.csv`](../../../reports/coupling_stress_tests/test2_ccf_arousal_trim_per_recording.csv)
  - [`test3_placebo_calibration.csv`](../../../reports/coupling_stress_tests/test3_placebo_calibration.csv)

---

## 1. Test 1 — Detector & Frequency Specificity (Rules Out Alpha / Broadband Arousal Leakage)

| Spindle Subset (`C3`, clean N2) | Events | 14-Night Med `R` | `BB0008` Med `R` | `BB0009` Med `R` | Preferred Phase | Consistency `R_nights` |
|---|---:|---:|---:|---:|---:|---:|
| **N2 background (all 1 s null)** | `218,960` | `0.020` | `0.023` | `0.017` | `-51°` | `0.76` |
| Coupling YASA `4–30 Hz`: All | `16,545` | `0.073` | `0.081` | `0.065` | `+3°` | `0.90` |
| Coupling YASA `4–30 Hz`: Slow (`<13 Hz`) | `4,017` | `0.085` | `0.074` | `0.113` | `+44°` | `0.62` |
| Coupling YASA `4–30 Hz`: Fast (`≥13 Hz`) | `12,528` | `0.082` | `0.106` | `0.047` | `-5°` | `0.86` |
| Strict YASA `1–30 Hz`: All | `9,173` | `0.087` | `0.095` | `0.078` | `-6°` | `0.67` |
| Strict YASA `1–30 Hz`: Global (`≥5 ch`) | `7,234` | `0.087` | `0.089` | `0.078` | `-5°` | `0.61` |
| **Strict YASA `1–30 Hz`: Fast (`≥13 Hz`)** | **`7,634`** | **`0.103`** | **`0.105`** | **`0.091`** | **`-18°`** | **`0.68`** |

- **Takeaway:** Restricting to **strict `1–30 Hz` YASA** (which vetoes broadband arousals), **global multi-channel (`≥5 ch`) spindles**, and **fast spindles (`≥13 Hz`, above `8–12 Hz` alpha)** *increases* infraslow locking (`R = 0.103`, `>5×` background `0.020`) in both subjects.

---

## 2. Test 2 — Bout-Boundary Trim & Transient HR-Surge Exclusion (`5 s` Detrended CCF)

| N2 Filter Condition | Kept N2 (h) | Med `r(0 s, HR)` | Retained | `BB0008` / `BB0009` | Nights `> 0` (`p < 0.05`) | Med `r(+5 s, dHR/dt)` | Retained |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All N2 bouts (`≥2 min`)** | `53.81` | `+0.187` | `100.0%` | `+0.169` / `+0.190` | `14/14` (`14/14`) | `-0.132` | `100.0%` |
| **Trim `±60 s` bout edges** | `42.87` | `+0.185` | **`98.9%`** | `+0.179` / `+0.188` | `14/14` (`14/14`) | `-0.134` | **`101.2%`** |
| **Trim `±60 s` & `|ΔHR| ≤ 3 bpm`** | `34.15` | `+0.116` | **`62.1%`** | `+0.109` / `+0.123` | **`14/14`** (`5/14`) | `-0.081` | **`61.4%`** |

- **Takeaway:**
  - Trimming the first and last `60 s` of every N2 bout retains **`98.9%`** of the HR peak (`+0.185`) and **`101.2%`** of the `+5 s` `dHR/dt` braking dip (`-0.134`) — ruling out stage-transition artifacts.
  - Excluding all `>3 bpm` transient HR surges reduces the correlation by **~38%** (`+0.187 → +0.116`), transparently showing that transient autonomic surges boost the effect by roughly one-third while **~62% (`r = +0.116`, positive in `14/14` nights across both subjects)** persists inside calm, surge-free interior N2.

---

## 3. Test 3 — Negative Control / Placebo Calibration & Sample-Size Caveat

- **Placebo check (`200` within-bout circular shifts, shift `≥30 s`):** Treating one random circularly shifted copy of each night as a fake recording gives median `r(0 s) = +0.003` with **`0/14` nights `p < 0.05`** (vs. real median `+0.187`, **`14/14` `p < 0.05`**), confirming the surrogate test is not inflated by autocorrelation.
- **Honest scope caveat:** All `14` nights belong to **`N = 2` subjects** (`7` nights each), and `r = +0.187` (`R² ≈ 3.5%`, `~+0.4 bpm`) is a **small physical effect** that is reproducible within both subjects across nights once slow sleep-cycle drift is detrended.
