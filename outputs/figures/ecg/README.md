# ECG, HRV & Spindle Coupling (`ecg/`)

[← All Figure Categories](../README.md) · [Root `PLOTS.md`](../../../PLOTS.md)

## 1. Full-Night Sleep Stages, Heart Rate & Parasympathetic HRV

![Full-Night Sleep Stages, HR and HRV](ecg_spindle_full_night.png)

- **Script:** [`plot_full_night.py`](../../../initial_edf_parsing/ecg/plot_full_night.py) (shared helpers in [`ecg.py`](../../../initial_edf_parsing/ecg/ecg.py))
- **Data & Method:** `BB0008_SP2` (Lights-Off → Lights-On), aligning cleaned 4 Hz raw-EDF R–R instantaneous HR and usable homogeneous-stage NeuroKit2 HRV segments.
- **What It Shows:** (1) Hypnogram; (2) 30 s mean raw-EDF IHR (blue) vs. usable CSV segment mean HR bars (red); (3) segment vagal HRV (RMSSD & $\log_{10}$ HF power).

---

## 2. Multi-Night N2 Segment HRV Correlations & Forced Desynchrony Trajectory

![Multi-Night N2 Segment HRV Correlations](ecg_spindle_segment_correlations.png)

- **Script:** [`plot_segment_correlations.py`](../../../initial_edf_parsing/ecg/plot_segment_correlations.py)
- **Data & Method:** All `n=575` usable N2 segments across 14 nights (`BB0008` `n=280`, `BB0009` `n=295`), evaluating descriptive subject-wise Spearman $\rho$ and within-subject z-scored Pearson $r$ against `C3` YASA fast (`≥13 Hz`, orange) and slow (`<13 Hz`, blue) spindle densities.
- **What It Shows:** **(A–B)** Higher N2 HR relates to lower within-subject fast (`r = -0.21`) and slow (`r = -0.18`) spindle density despite pooled Simpson's paradox (`+0.37`); **(C)** vagal HF power tracks fast spindles only (`r = -0.22`); **(D)** circadian trajectory across `SP2–SP8`.

---

## 3. Infraslow Cardiac Rhythm & Parietal Sigma Synchronization

![Infraslow Cardiac Rhythm and Parietal Sigma Synchronization](ecg_spindle_micro_and_infraslow.png)

- **Script:** [`plot_micro_infraslow.py`](../../../initial_edf_parsing/ecg/plot_micro_infraslow.py)
- **Data & Method:** All 14 raw 256 Hz EDFs (`BB0008` & `BB0009`; clean `≥256 s` segments), pairing 4 Hz R–R instantaneous HR Welch spectra (256 s Hann) with parietal `P3` fast (`13–15.5 Hz`) and slow (`11–13 Hz`) sigma envelopes (`0.006–0.04 Hz`).
- **What It Shows:** **(A)** Infraslow IHR Welch PSD (`4–45 mHz`) in clean N2 vs. SWS; **(B)** night-level lagged sigma–HR cross-correlation (Mean ± SEM, `n = 14` nights) with time-reversed surrogate.

---

## 4. Sleep-Stage Heart Rate: Raw vs. Same-Night N2 Reference

![Per-Night Normalization](ecg_hypnogram_per_night_normalization.png)

- **Script:** [`plot_per_night_normalization.py`](../../../initial_edf_parsing/ecg/plot_per_night_normalization.py)
- **Data & Method:** 34 Forced Desynchrony subjects (`230` nights, `n = 26,154` QC-clean SWS-merged segments from `ecg_analysis_hypno_only_0b_kubios_like_34.csv`), referencing each night's stages to same-night N2 sleep.
- **What It Shows:** **(A)** Raw mean HR per stage across 34 subjects; **(B)** subtracting same-night N2 HR collapses inter-subject baseline spread onto one curve (`+13.8 bpm` W, `+4.5 bpm` N1, `+3.0 bpm` REM, `+0.5 bpm` SWS; 5-stage $\eta^2$: `21.6%` → `36.8%`).

---

## 5a. ECG-Derived Respiration (EDR) Locks Fast Spindles

![ECG-Derived Respiration Spindle Phase-Locking](ecg_edr_spindle_phase.png)

- **Script:** [`plot_edr_spindle_slowwave.py`](../../../initial_edf_parsing/ecg/plot_edr_spindle_slowwave.py)
- **Data & Method:** All 14 raw 256 Hz EDFs (`BB0008` & `BB0009`), extracting beat-to-beat QRS R–S voltage amplitude (`µV`) to reconstruct respiratory phase (`0.16–0.38 Hz`, CDF-uniformized) without a chest belt.
- **What It Shows:** **(A)** 22 s N2 demo (`BB0008_SP2`) showing QRS height tracking breathing (teal) as fast spindles (orange) fire on the rising limb; **(B)** fast spindles (`≥13 Hz`, orange) phase-lock to rising breath ($Z = 51.3$ vs. $\pm 5\text{–}15\text{ s}$ jitter surrogates) compared to slow spindles (`<13 Hz`, blue).

---

## 5b. ECG Breathing Steadiness Separates Sleep Stages & Tracks Slow-Wave Depth

![ECG Breathing Steadiness and SWA Coupling](ecg_edr_swa_coupling.png)

- **Script:** [`plot_edr_spindle_slowwave.py`](../../../initial_edf_parsing/ecg/plot_edr_spindle_slowwave.py)
- **Data & Method:** All 14 raw 256 Hz EDFs (`90 s` centered EDR windows), computing spectral breathing steadiness (`0.14–0.42 Hz`) and within-night `C3` slow-wave power (`0.75–4 Hz`).
- **What It Shows:** **(A)** Breathing steadiness separates REM (`0.23`) from N2 (`0.30`) and SWS (`0.37`); **(B)** breathing steadiness predicts `C3` slow-wave power both observed ($r = +0.37$) and at constant heart rate (partial $r = +0.29$, $n = 15,067$ epochs).

---

## 6. Hypnogram–ECG Time-Shifted Cross-Correlation

![Hypnogram-ECG Cross-Correlation](hypnogram_ecg_xcorr.png)

- **Script:** [`plot_hypnogram_ecg_xcorr.py`](../../../initial_edf_parsing/ecg/plot_hypnogram_ecg_xcorr.py)
- **Data & Method:** All 14 EDFs (`BB0008` & `BB0009`, Lights-Off → Lights-On on a 1 Hz grid), correlating binary sleep-stage indicators and Gaussian-smoothed derivatives ($\sigma = 15\text{ s}$) against cleaned R–R intervals over $T - |\tau|$.
- **What It Shows:** **(A)** State cross-correlation ($\pm 10\text{ min}$, mean ± SEM) peaking at $\tau = 0\text{ s}$ for Sleep vs. Wake ($r = +0.397$); **(B)** transition derivative cross-correlation ($\pm 120\text{ s}$) peaking at $\tau = +1\text{ s}$ ($r = +0.375$), showing near-instantaneous cardiac–arousal coupling.

### 6b. Windowed Hypnogram–ECG Cross-Correlation (Whole Recording)

![Windowed Hypnogram-ECG Cross-Correlation](hypnogram_ecg_windowed_xcorr.png)

- **Script:** [`plot_windowed_hypnogram_ecg_xcorr.py`](../../../initial_edf_parsing/ecg/plot_windowed_hypnogram_ecg_xcorr.py) (default `BB0008_SP2`; supports `--stem <STEM>`, `--window-min`, `--step-sec`, `--derivative`, and `--export-all`)
- **Data & Method:** Full Lights-Off → Lights-On recording on a 1 Hz grid using centered `30-min` sliding windows (`step = 60 s`) correlating ordinal sleep depth (`W=0 → N4=5`) against cleaned R–R intervals over `±10 min` (constant-stage windows masked gray).
- **What It Shows:** Single 2D time–lag cross-correlation map $r(t, \tau)$ across the whole recording (dashed line marks $\tau = 0$).

---

## 7. Within-Recording N2 Bout Spindle–HRV Associations Across Sessions

![Within-Recording N2 Bout Spindle-HRV Coupling](n2_segment_coupling.png)

- **Script:** [`n2_window_coupling.py`](../../../initial_edf_parsing/ecg/n2_window_coupling.py) (reports: [`n2_segment_coupling_by_night.csv`](../../reports/n2_segment_coupling_by_night.csv), [`n2_segment_coupling_by_subject.csv`](../../reports/n2_segment_coupling_by_subject.csv))
- **Data & Method:** Continuous N2 hypnogram bouts across all 14 EDFs (`≤20%` `C3` EEG artifact; spindle density normalized per clean EEG minute; `≥300 s` required for Welch `log10 HF-HRV`, `≥30 s` for `RMSSD`), reporting within-night Spearman $\rho$ without multi-night pooling.
- **What It Shows:** Recording-by-recording trajectories (`SP2–SP8`, marker size proportional to segment count `n`, range in legend) for `BB0008` and `BB0009`, isolating within-night vagal–spindle coupling from Forced Desynchrony baseline drift.

---

## 8. Fixed 5-Minute N2 Window Spindle–HRV Sensitivity Analysis

![Fixed 5-Minute N2 Window Spindle-HRV Coupling](n2_window_coupling_300s.png)

- **Script:** [`n2_window_coupling.py`](../../../initial_edf_parsing/ecg/n2_window_coupling.py) (`--window-sec 300`; reports: [`n2_window_coupling_300s_by_night.csv`](../../reports/n2_window_coupling_300s_by_night.csv), [`n2_window_coupling_300s_by_subject.csv`](../../reports/n2_window_coupling_300s_by_subject.csv))
- **Data & Method:** Non-overlapping 300 s (5-min) windows sliced inside continuous N2 bouts (`≤20%` `C3` EEG artifact; clean-EEG normalized spindle density), equalizing window duration across `log10 HF-HRV` and `RMSSD`.
- **What It Shows:** Fixed-duration sensitivity check (marker size proportional to window count `n`, range in legend) testing whether within-recording spindle–HRV trajectories hold when segment-length variability is removed.
