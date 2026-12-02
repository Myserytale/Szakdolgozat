# Plot & Visual Output Reference

Concise reference index for every static figure in [`outputs/figures/`](outputs/figures/README.md) (organized by category subfolder, each with optional baked-in PNG Figure Legends via `plot_caption.py` — set `SZAKDOLG_NO_CAPTION=1` for clean thesis PNGs), the standalone benchmark report in [`outputs/reports/`](outputs/reports/), and the interactive Matplotlib viewers in [`initial_edf_parsing/viewers/`](initial_edf_parsing/viewers/).

---

## 1. Spectral & Sleep-Stage Analysis — [`outputs/figures/psd/README.md`](outputs/figures/psd/README.md)

1. **`outputs/figures/psd/psd_stage_comparison.png`** — *NREM Stage-Wise PSD Comparison (N2 vs. N3 vs. N4)*
   - **Script:** `initial_edf_parsing/psd/W2vs3_4.py`
   - **Method:** `BB0008_SP2.edf` (`C3`, 256 Hz); clean 10 s epochs (`artefacts == 0`) across N2 (`n=1002`), N3 (`n=101`), and N4 (`n=320`); 4 s Hann Welch PSD (50% overlap, 0.25 Hz resolution).
   - **Shows:** **Left:** Semi-log full spectrum (0.5–25 Hz) showing progressive delta (0.5–4 Hz) power build-up from N2 → N3 → N4. **Right:** Linear zoomed sigma band (8–20 Hz) annotating the N2 fast-spindle spectral peak (`14.50 Hz`, `3.54 µV²/Hz`) and showing attenuation/slowing in N4.

2. **`outputs/figures/psd/traces_stage_comparison.png`** — *Representative Clean Time-Domain EEG Traces (N2, N3, N4)*
   - **Script:** `initial_edf_parsing/psd/W2vs3_4.py`
   - **Method:** Representative artifact-clean 10 s raw `C3` traces from `BB0008_SP2.edf` plotted on a shared `±100 µV` scale, highlighting an interior YASA spindle burst in N2.
   - **Shows:** Three stacked panels contrasting N2 (low-amplitude background with highlighted spindle burst), N3 (emerging slow waves), and N4 (high-amplitude >75 µV delta oscillations).

---

## 2. Full-Night Spectral & Slow-Wave Evolution — [`outputs/figures/night_evolution/README.md`](outputs/figures/night_evolution/README.md)

3. **`outputs/figures/night_evolution/night_spectrum_evolution.png`** — *Full-Night Raw-EDF Spectral, Slow-Wave & Spindle Evolution*
   - **Script:** `initial_edf_parsing/psd/night_spectrum_evolution.py`
   - **Method:** `BB0008_SP3.edf` (`C3`) cropped to Lights-Off → Lights-On (`Guildford/Bed-Wake_times_25MAY2010_final.csv`); 30 s epochs averaging clean 4 s Welch sub-windows (≤2-epoch gaps interpolated; >60 s artifact blocks masked dark gray); pre-exported clean N2–N4 YASA slow waves (`0.3–1.5 Hz`) and spindles (`11–16 Hz`).
   - **Shows (4 shared-time rows, mid-sleep dashed line):** (1) Hypnogram (`W, REM, N1–N4`); (2) 0.5–20 Hz spectrogram (dB µV²/Hz, dotted 11–16 Hz sigma bounds); (3) dual-axis 2.5-min rolling YASA slow-wave rate (`/min`) vs. YASA spindle rate (`/min`), showing homeostatic slow-wave decay and reciprocal NREM dynamics; (4) uniform-contrast 11–16 Hz YASA Spindle Event Raster (blue `<13 Hz`, orange `≥13 Hz`) with marginal frequency histogram.

4. **`outputs/figures/night_evolution/per_recording/<STEM>.png`** (14 nights) — *CSV-Backed Multi-Night Slow-Wave & Spindle Evolution*
   - **Script:** `initial_edf_parsing/psd/night_spectrum_evolution_csv.py` (interactive night switcher + `--export-all` batch mode)
   - **Method:** Reads pre-extracted CSVs only (`Bed-Wake_times`, hypnogram runs from `outputs/ecg_csv/ecg_analysis_hypno_only_0b_kubios_like.csv`, YASA slow-wave events `outputs/slow_waves_csv/*.csv`, and YASA spindles `outputs/spindles_csv/yasa/*.csv`) across all 14 recordings (`BB0008_SP2–SP8`, `BB0009_SP2–SP8`).
   - **Shows (3 rows):** Reconstructed Lights-Off → Lights-On hypnogram, 2.5-min smoothed YASA slow-wave rate (`/min`) vs. YASA spindle rate (`/min`), and the uniform-contrast 11–16 Hz YASA Spindle Event Raster with marginal frequency histogram (omitting the raw spectrogram for fast multi-night inspection).

**Dedicated full-scalp spindle rasters:** **`outputs/figures/spindle_beatmaps/<STEM>.png`** (14 recordings)
   - **Script:** `initial_edf_parsing/spindles/export_spindle_beatmaps.py` (detects channel-specific 11–16 Hz YASA events directly from the EDFs with artifact-masked baselines).
   - **Method:** Five aligned event rasters per night: frontal Fp1−A2 and F3−A2, central C3−A2 and C4−A1, and parietal P3−A2, over clean N2–N4 from Lights-Off to Lights-On. Each spindle midpoint is plotted at uniform contrast at `(time, frequency)` alongside a right-hand 0.25 Hz frequency histogram (shared count scale per night); blue (`<13 Hz`) and orange (`≥13 Hz`) markers mark the conventional 13 Hz reference split.

---

## 3. Sleep Spindle Detection & Benchmarking — [`outputs/figures/spindles/README.md`](outputs/figures/spindles/README.md)

5. **`outputs/figures/spindles/spindle_comparison_yasa.png`** — *Spindle Detector Comparison: Custom SciPy, Dip-Bridged & YASA*
   - **Script:** `initial_edf_parsing/spindles/spindle_eval.py`
   - **Method:** Clean N2 `C3` EEG + 11–16 Hz Hilbert envelope windows (`BB0008_SP2.edf`) comparing Standard Custom (1.5 SD), Dip-Bridged (1.5 / 2.0 SD, `≤0.2 s` dip), and YASA reference detections.
   - **Shows (2 panels):** **Left (A):** canonical N2 spindle burst where all three detectors agree closely. **Right (B):** brief `<0.2 s` envelope dip causing Standard Custom fragmentation/miss while Dip-Bridged recovers the full YASA event.

6. **`outputs/reports/spindle_methods_webapp.html`** — *Interactive Detector Benchmark Dashboard (Custom vs. Bridged vs. YASA)*
   - **Script:** `initial_edf_parsing/spindles/spindle_webapp.py` (backed by `initial_edf_parsing/spindles/spindle_eval.py` and `outputs/reports/spindle_comparison_report.json`).
   - **Method:** Evaluates Standard Custom (1.5 SD) and Dip-Bridged Custom (1.5 SD base / 2.0 SD peak, bridging dips ≤0.2 s) against YASA (`IoU ≥ 0.2`) on `BB0008_SP2.edf` (`C3`).
   - **Shows:** Standalone Plotly HTML dashboard with KPI cards, clean-N2 event/sample/boundary metrics table (Precision, Recall, F1, Cohen's $\kappa$, onset/offset MAE), stage-wise spindle density & count bar charts, and an SD-threshold Precision/Recall/F1 sweep plot.

---

## 4. Infraslow Spindle Oscillations — [`outputs/figures/infraslow/README.md`](outputs/figures/infraslow/README.md)

7. **`outputs/figures/infraslow/excess_infra_power.png`** — *NREM2 Excess Infra Power (EIP) & Smoothed Spindle Rate*
   - **Script:** `initial_edf_parsing/infraslow/excess_infra_power.py` (core math in `initial_edf_parsing/infraslow/infraslow.py`)
   - **Method:** `BB0008_SP2.edf` (`C3`, clean NREM2); YASA spindles converted to a 4 Hz binary square wave on contiguous segments `≥256 s`; 256 s Hann Welch PSD (75% overlap) vs. 30 duration- and gap-permuted surrogates (*Lázár et al., 2019*).
   - **Shows (3 panels):** **Top-left:** Semi-log PSD (3–60 mHz) of original vs. shuffled spindle trains. **Top-right:** Relative $\text{EIP}(f) = \text{PSD}_{\text{orig}}/\text{PSD}_{\text{perm}} - 1$ (3–60 mHz) with positive integrated EIP (0–35 mHz) and peak infraslow frequency (`43.0 mHz`, `~23.3 s` period). **Bottom:** Longest clean N2 binary spindle train (500 s) overlaid with 10 s Gaussian-smoothed spindle rate (/min).

8. **`outputs/figures/infraslow/fig5_reproduction.png`** — *Reproduction of Fig. 5a of Lázár, Dijk & Lázár (2019)*
   - **Script:** `initial_edf_parsing/infraslow/fsa.py`
   - **Method:** Parietal `P3` (`P3-A2`) clean NREM2 YASA spindles (8–15 Hz) across contiguous `≥256 s` segments; 4 Hz binary square-signal Welch PSD vs. permutated reference over `0.0039–2.0 Hz` (log–log scale).
   - **Shows:** **Left:** Single recording (`BB0008_SP3.edf`). **Right:** Aggregate mean across all 14 recordings, revealing clear infraslow excess (`<0.05 Hz`) above the flat shuffled baseline and matching high-frequency (`>0.3 Hz`) pulse-duration roll-off.

---

## 5. ECG, HRV & Spindle Coupling — [`outputs/figures/ecg/README.md`](outputs/figures/ecg/README.md)

9. **`outputs/figures/ecg/ecg_spindle_full_night.png`** — *Full-Night Sleep Stages, HR & Vagal HRV*
   - **Script:** `initial_edf_parsing/ecg/plot_full_night.py` (shared helpers in `initial_edf_parsing/ecg/ecg.py`)
   - **Method:** `BB0008_SP2` (Lights-Off → Lights-On), aligning cleaned 4 Hz raw-EDF R–R instantaneous HR with usable homogeneous-stage NeuroKit2 HRV segments (`outputs/ecg_csv/ecg_analysis_hypno_only_0b_kubios_like.csv`).
   - **Shows (3 shared-time rows):** (1) Hypnogram; (2) 30 s mean raw-EDF IHR (blue) vs. usable CSV segment mean HR bars (red); (3) segment-level parasympathetic HRV — RMSSD (ms, green) and $\log_{10}$ HF power ($\text{s}^2$, purple).

10. **`outputs/figures/ecg/ecg_spindle_segment_correlations.png`** — *Multi-Night N2 Segment HRV Correlations & Forced Desynchrony Trajectory*
    - **Script:** `initial_edf_parsing/ecg/plot_segment_correlations.py`
    - **Method:** All `n=575` usable N2 segments across 14 nights (`BB0008` `n=280`, `BB0009` `n=295`), evaluating descriptive subject-wise Spearman $\rho$ and within-subject z-scored Pearson $r$ against `C3` YASA fast (`≥13 Hz`, orange) and slow (`<13 Hz`, blue) spindle densities.
    - **Shows (2×2 grid):** **A:** Mean HR vs. Fast spindle density ($r_z = -0.21$), illustrating **Simpson's paradox** in pooled raw data ($\rho_{\text{raw}} = +0.37$). **B:** Mean HR vs. Slow spindle density ($r_z = -0.18$). **C:** Within-subject $z(\log_{10}\text{HF Power})$ (`n=517`), showing vagal power selectively tracks fast spindles ($r = -0.22$) over slow spindles ($r = -0.05$). **D:** Forced Desynchrony (`SP2`–`SP8`) z-score trajectories of N2 HR vs. fast & slow spindle densities across mid-protocol `SP5`.

11. **`outputs/figures/ecg/ecg_spindle_micro_and_infraslow.png`** — *Infraslow Cardiac Rhythm & Parietal Sigma Synchronization*
    - **Script:** `initial_edf_parsing/ecg/plot_micro_infraslow.py`
    - **Method:** All 14 raw 256 Hz EDFs (`BB0008` & `BB0009`; clean `≥256 s` segments), pairing 4 Hz R–R instantaneous HR Welch spectra (256 s Hann) with parietal `P3` fast (`13–15.5 Hz`, orange) and slow (`11–13 Hz`, blue) sigma envelopes (`0.006–0.04 Hz`).
    - **Shows (1×2 grid):** **A:** Infraslow IHR Welch PSD (`4–45 mHz`) in clean N2 vs. SWS. **B:** Night-level lagged sigma–HR cross-correlation (`Mean ± SEM`, `n = 14` nights) with time-reversed surrogate.

12. **`outputs/figures/ecg/ecg_hypnogram_per_night_normalization.png`** — *Sleep-Stage Heart Rate: Raw vs. Same-Night N2 Reference*
    - **Script:** `initial_edf_parsing/ecg/plot_per_night_normalization.py`
    - **Method:** 34 Forced Desynchrony subjects (`230` nights, `n = 26,154` QC-clean SWS-merged segments from `ecg_analysis_hypno_only_0b_kubios_like_34.csv`), referencing each night's stages to same-night N2 sleep.
    - **Shows (1×2 grid):** **A:** Raw mean HR per stage across 34 subjects ($\eta^2 = 21.6\%$ QC). **B:** Subtracting same-night N2 HR collapses inter-subject baseline spread onto one curve (`+13.8 bpm` W, `+4.5 bpm` N1, `+3.0 bpm` REM, `+0.5 bpm` SWS; $\eta^2 = 36.8\%$).

13a. **`outputs/figures/ecg/ecg_edr_spindle_phase.png`** — *ECG-Derived Respiration (Zero bpm Used) Locks Fast Spindles*
    - **Script:** `initial_edf_parsing/ecg/plot_edr_spindle_slowwave.py`
    - **Method:** All 14 raw 256 Hz EDFs (`BB0008` & `BB0009`), extracting beat-to-beat QRS R–S height (`µV`) to reconstruct respiratory phase (`0.16–0.38 Hz`, CDF-uniformized) without a chest belt.
    - **Shows (1×2 grid):** **A:** 22 s N2 demo (`BB0008_SP2`) of QRS height tracking breathing (teal) as fast spindles (orange) fire on the rising limb. **B:** Fast spindles (`≥13 Hz`, orange) phase-lock to rising breath ($Z = 51.3$ vs. $\pm 5\text{–}15\text{ s}$ jitter surrogates) compared to slow spindles (`<13 Hz`, blue).

13b. **`outputs/figures/ecg/ecg_edr_swa_coupling.png`** — *ECG Breathing Steadiness Separates Stages & Tracks Slow-Wave Depth*
    - **Script:** `initial_edf_parsing/ecg/plot_edr_spindle_slowwave.py`
    - **Method:** All 14 raw 256 Hz EDFs (`90 s` centered EDR windows), computing spectral breathing steadiness (`0.14–0.42 Hz`) and within-night `C3` slow-wave power (`0.75–4 Hz`).
    - **Shows (1×2 grid):** **A:** Breathing steadiness separates REM (`0.23`) from N2 (`0.30`) and SWS (`0.37`). **B:** Breathing steadiness tracks EEG SWA both observed ($r = +0.37$) and at constant heart rate (partial $r = +0.29$, $n = 15,067$ epochs).

14a. **`outputs/figures/ecg/hypnogram_ecg_xcorr.png`** — *Hypnogram–ECG Time-Shifted Cross-Correlation Across States & Transitions*
    - **Script:** `initial_edf_parsing/ecg/plot_hypnogram_ecg_xcorr.py`
    - **Method:** All 14 EDFs (Lights-Off → Lights-On on a 1 Hz grid), correlating binary stage indicators and Gaussian-smoothed derivatives ($\sigma = 15\text{ s}$) against cleaned R–R intervals over $T - |\tau|$.
    - **Shows (1×2 panels):** **A:** State cross-correlation ($\pm 10\text{ min}$) peaking at $\tau = 0\text{ s}$ for Sleep vs. Wake ($r = +0.397$). **B:** Transition derivative cross-correlation ($\pm 120\text{ s}$) peaking at $\tau = +1\text{ s}$ ($r = +0.375$).

14b. **`outputs/figures/ecg/hypnogram_ecg_windowed_xcorr.png`** — *Windowed Hypnogram–ECG Cross-Correlation Across a Whole Recording*
    - **Script:** `initial_edf_parsing/ecg/plot_windowed_hypnogram_ecg_xcorr.py` (default `BB0008_SP2`; supports `--stem <STEM>`, `--window-min`, `--step-sec`, `--derivative`, `--export-all`)
    - **Method:** Centered `30-min` sliding windows (`step = 60 s`) across Lights-Off → Lights-On on a 1 Hz grid, correlating ordinal sleep depth (`W=0 → N4=5`) against cleaned R–R intervals over `±10 min`.
    - **Shows:** Single 2D time–lag cross-correlation map $r(t, \tau)$ across the whole recording (dashed line marks $\tau = 0$).

15. **`outputs/figures/ecg/n2_segment_coupling.png`** — *Within-Recording N2 Bout Spindle–HRV Associations Across Sessions*
    - **Script:** `initial_edf_parsing/ecg/n2_window_coupling.py` (supports `--plot-only` to re-render from saved CSV reports)
    - **Method:** Continuous N2 hypnogram bouts across all 14 EDFs (`≤20%` `C3` EEG artifact; spindle density normalized per clean EEG minute; `≥300 s` required for Welch `log10 HF-HRV`, `≥30 s` for `RMSSD`), reporting within-night Spearman $\rho$.
    - **Shows (2×2 grid):** Recording-specific trajectories (`SP2–SP8`, marker size proportional to segment count `n`, range in legend) for `BB0008` and `BB0009` without multi-night pooling or pseudoreplicated $p$-values.

16. **`outputs/figures/ecg/n2_window_coupling_300s.png`** — *Fixed 5-Minute N2 Window Spindle–HRV Sensitivity Analysis*
    - **Script:** `initial_edf_parsing/ecg/n2_window_coupling.py --window-sec 300`
    - **Method:** Non-overlapping 300 s (5-min) windows sliced inside continuous N2 bouts (`≤20%` `C3` EEG artifact; clean-EEG normalized spindle density), equalizing window duration across `log10 HF-HRV` and `RMSSD`.
    - **Shows (2×2 grid):** Fixed-duration sensitivity check (marker size proportional to window count `n`, range in legend) testing whether recording-specific spindle–HRV trajectories persist when segment-length variability is removed.

---

## 6. Interactive PSG Viewers (`initial_edf_parsing/viewers/`)

17. **Interactive 30 s PSG Epoch & Spindle Viewer** (`epoch_viewer.py`)
    - **Script:** `initial_edf_parsing/viewers/epoch_viewer.py` (instant YASA CSV-backed multi-recording viewer across all 14 nights with toggleable `≥5`-channel scalp coincidence filtering, slow `<13 Hz` blue vs. fast `≥13 Hz` orange coding, and on-demand live Custom / Dip-Bridged overlay via `--compare-custom` or key `C`).
    - **Shows (4 interactive panels):** Click-to-jump full-night hypnogram (`W, REM, N1–N4`) with artifact track; 30 s raw `C3` EEG with spindle spans; 11–16 Hz sigma bandpass + Hilbert envelope; and 0.5–40 Hz cleaned ECG with R-peaks and epoch HR / RR / SDNN stats.

18. **Interactive Full-Recording Scalp Spindle Raster Viewer** (`initial_edf_parsing/viewers/spindle_beatmap_viewer.py`)
    - **Input:** Channel-specific 11–16 Hz YASA event caches from `outputs/spindle_beatmap_events/`, generated by `initial_edf_parsing/spindles/export_spindle_beatmaps.py`.
    - **Controls:** Buttons or Up/Down / Left/Right (or `[` / `]`) switch recordings. Each view shows the complete Lights-Off-to-Lights-On recording, with aligned Fp1−A2, F3−A2, C3−A2, C4−A1, and P3−A2 uniform-contrast event rasters and right-hand frequency histograms.
