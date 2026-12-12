# EEG–ECG & Slow-Wave–Spindle Coupling (`coupling/`)

[← All Figure Categories](../README.md) · [Root `PLOTS.md`](../../../PLOTS.md)

## 1. Slow-Wave-Locked Fast & Slow Sigma Envelope Coupling

![Slow-Wave-Spindle Coupling (C3 EEG)](sw_spindle_coupling_c3.png)

- **Script:** [`sw_spindle_coupling.py`](../../../initial_edf_parsing/coupling/sw_spindle_coupling.py)
- **Data & Method:** All `14` raw `256 Hz` EDFs (`BB0008` & `BB0009`, `C3`), polarity-corrected to surface-positive-up (`physical_max < physical_min`); artifact-clean `±1.5 s` windows around `13,714` YASA NREM slow-wave negative peaks (`0.3–1.5 Hz`), averaged with fast (`13–16 Hz`) and slow (`11–13 Hz`) Hilbert sigma envelopes (`%` change vs. `±1.5 s` mean, Mean ± SEM across nights).
- **What It Shows:** Fast sigma amplitude dips during the hyperpolarized down-state (`t = 0 s`) and surges sharply on the depolarizing slow-wave up-state peak (`~+0.47 s`).

---

## 2. N2 Spindle vs. No-Spindle Paired Cardiac Differences

![N2 Spindle vs. No-Spindle Paired Differences](n2_spindle_vs_no_spindle_paired_diffs.png)

- **Script:** [`N2_segments_spindle_vs_no.py`](../../../initial_edf_parsing/coupling/N2_segments_spindle_vs_no.py)
- **Data & Method:** Paired per-recording medians across `10 s` N2 bins (`stage_code == 2`, `n = 14` nights across `BB0008` & `BB0009`) comparing spindle-containing vs. spindle-free N2 bins on `hr_bpm`, `hrv_hf_1m`, `hrv_hf_2_5m` (plotted as baseline-normalized `%Δ`), and `dHR_dt` (plotted as raw `Δ`), with exploratory paired Wilcoxon signed-rank tests.
- **What It Shows:** High-frequency HRV drops consistently during spindle bins (`hrv_hf_1m` median `-7.0%`, `p = 0.0040`; `hrv_hf_2_5m` median `-4.7%`, `p = 0.0067`), while `10 s`-averaged `hr_bpm` and `dHR_dt` show no static median shift across whole-night bins.

---

## 3. Main Result — N2 Spindle/Sigma & ECG Heart-Rate Lagged Coupling

![N2 Spindle/Sigma and ECG Heart-Rate Coupling Main Result](n2_spindle_hr_coupling_main.png)

- **Script:** [`peri_spindle_hr.py`](../../../initial_edf_parsing/coupling/peri_spindle_hr.py)
- **Data & Method:** Top panel (`A`): `6-minute` (`360 s`) uninterrupted N2 segment (`BB0008_SP6`, `6.25–6.35 h`, `1 s` raw & `10 s` smoothed ECG HR above `10 s` C3 `11–16 Hz` sigma power + `47` detected `C3` spindles, with dashed guides on the top `4` sigma bursts). Bottom panels (`B`, `C`): `14`-night median and IQR detrended lagged cross-correlations (`[-60 s, +60 s]`, `5 s` N2 bins in bouts `≥2 min`, `120 s` within-bout moving-average detrending) against matched 95% within-bout circular-shift null bands (`200` surrogates, shift `≥30 s`).
- **What It Shows:** **Panel B (`5 s sigma × HR`):** Heart rate peaks synchronously at `0 s` (`r = +0.18`, `14/14` nights `p < 0.05`). **Panel C (`5 s sigma × dHR/dt`):** Heart rate accelerates before the burst (`-5 s`, `r = +0.05`, `14/14 > 0`) and brakes sharply immediately after (`+5 s`, `r = -0.13`, `14/14` nights `p < 0.05`).

---

## 4. Methods & Robustness Check — Overnight Context, Sensitivity & Subject Consistency

![N2 Spindle/Sigma and ECG Heart-Rate Coupling Robustness Check](n2_spindle_hr_coupling_robustness.png)

- **Script:** [`peri_spindle_hr.py`](../../../initial_edf_parsing/coupling/peri_spindle_hr.py)
- **Data & Method:** Companion robustness checks for Figure 3 across all `14` nights using `timeseries_10s.csv`, `timeseries_5s.csv`, and `spindles.csv`.
- **What It Shows:** **Panel A:** Full-night macro trace (`BB0008_SP6`, `9.41 h`, `5.55 h` N2 shaded blue, `2,025` N2 `C3` spindles) highlighting the `6-min` N2 slice from Figure 3A. **Panel B:** 14-night median CCF sensitivity check confirming `5 s: sigma × HR` (`+0.18`), `5 s: spindle_prob × HR` (`+0.20`), and `10 s: sigma × HR` (`+0.20`) all trace the same `0 s` peak above the 95% null band. **Panel C:** Per-subject split confirming both `BB0008` (`7` nights: HR `+0.17`, `dHR/dt` `-0.09`) and `BB0009` (`7` nights: HR `+0.19`, `dHR/dt` `-0.16`) replicate the effect independently.
