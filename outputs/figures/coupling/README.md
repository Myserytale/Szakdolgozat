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

## 3. Main Result — N2 Spindle-Burst Heart-Rate Wave & 14-Night Proof

![N2 Spindle/Sigma and ECG Heart-Rate Coupling Main Result](n2_spindle_hr_coupling_main.png)

- **Script:** [`peri_spindle_hr.py`](../../../initial_edf_parsing/coupling/peri_spindle_hr.py)
- **Data & Method:** Top panel (`A`): `6-minute` (`360 s`) uninterrupted N2 segment (`BB0008_SP6`, `6.25–6.35 h`, `10 s` smoothed & `1 s` raw HR above `10 s` C3 `11–16 Hz` sigma power + `47` detected `C3` spindles). Bottom-left (`B`): event-locked `[-30 s, +30 s]` heart-rate waveform (`Δ bpm`, 14-night median & IQR) around `4,863` clean N2 C3 sigma bursts (`distance ≥ 20 s`, top quartile) against a `95%` circular-shift chance band (`200` shifts `≥ 30 s`). Bottom-right (`C`): per-night pre-burst rise (`−17 → 0 s`) and post-burst drop (`0 → +8 s`) in real `bpm` for all `14` nights (`BB0008` vs. `BB0009`).
- **What It Shows:** Heart rate climbs into the spindle burst, peaks right at `+1 s` (`+0.89 bpm`), and drops sharply by `−1.5 bpm` over the next `~5–8 s` (`−0.59 bpm` at `+8 s`). Every single night in both participants replicates both the rise (`14/14 > 0`, median `+0.86 bpm`, `p = 0.0001`) and post-burst drop (`14/14 < 0`, median `−1.14 bpm`, `p = 0.0001`).
