# Full-Night Spectral, Slow-Wave & Spindle Evolution (`night_evolution/`)

[← All Figure Categories](../README.md) · [Root `PLOTS.md`](../../../PLOTS.md)

## 1. Full-Night Raw-EDF Spectral, Slow-Wave & Spindle Evolution

![Full-Night Raw-EDF Spectral Evolution](night_spectrum_evolution.png)

- **Script:** [`night_spectrum_evolution.py`](../../../initial_edf_parsing/psd/night_spectrum_evolution.py)
- **Data & Method:** `BB0008_SP3.edf` (`C3`, Lights-Off → Lights-On); 30 s epochs averaging clean 4 s Welch sub-windows (≤2-epoch gaps interpolated; >60 s artifacts dark gray) + pre-exported clean N2–N4 YASA (11–16 Hz) spindles (`n=1047`).
- **What It Shows:** (1) Hypnogram (`W, REM, N1–N4`); (2) 0.5–20 Hz dB spectrogram (dotted 11–16 Hz sigma bounds); (3) 2.5-min rolling 0.75–4 Hz slow-wave power (µV²) vs. YASA spindle rate (/min) showing homeostatic SWA decay and reciprocal NREM dynamics; (4) uniform-contrast 11–16 Hz YASA Spindle Event Raster (blue `<13 Hz`, orange `≥13 Hz`) with marginal frequency histogram.

---

## 2. CSV-Backed Multi-Night Evolution (`per_recording/`)

- **Script:** [`night_spectrum_evolution_csv.py`](../../../initial_edf_parsing/psd/night_spectrum_evolution_csv.py) (interactive switcher + `--export-all`)
- **Data & Method:** Reconstructed purely from pre-exported CSVs (`Bed-Wake_times`, hypnogram runs from `ecg_analysis_hypno_only_0b_kubios_like.csv`, `slow_waves_csv/*.csv`, `spindles_csv/yasa/*.csv`) over Lights-Off → Lights-On.

| Subject `BB0008` | Subject `BB0009` |
|---|---|
| [BB0008_SP2.png](per_recording/BB0008_SP2.png) | [BB0009_SP2.png](per_recording/BB0009_SP2.png) |
| [BB0008_SP3.png](per_recording/BB0008_SP3.png) | [BB0009_SP3.png](per_recording/BB0009_SP3.png) |
| [BB0008_SP4.png](per_recording/BB0008_SP4.png) | [BB0009_SP4.png](per_recording/BB0009_SP4.png) |
| [BB0008_SP5.png](per_recording/BB0008_SP5.png) | [BB0009_SP5.png](per_recording/BB0009_SP5.png) |
| [BB0008_SP6.png](per_recording/BB0008_SP6.png) | [BB0009_SP6.png](per_recording/BB0009_SP6.png) |
| [BB0008_SP7.png](per_recording/BB0008_SP7.png) | [BB0009_SP7.png](per_recording/BB0009_SP7.png) |
| [BB0008_SP8.png](per_recording/BB0008_SP8.png) | [BB0009_SP8.png](per_recording/BB0009_SP8.png) |
