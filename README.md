# Sleep Spindle, Infraslow Oscillation & HRV Coupling in Polysomnography

**Bachelor's Thesis** · Babeș-Bolyai University (B.Sc. in Information Engineering)  
**Author:** Lengyel László-Levente · **Supervisor:** Assoc. Prof. Dr. Zsolt I. Lázár

Python signal-processing and analysis pipeline for multi-night 256 Hz clinical polysomnography (12 scalp EEG derivations, ECG, and RLE-encoded hypnograms/artifact masks).

## Main Features

- **Sleep Spindle Detection:** 11–16 Hz Butterworth bandpass + Hilbert-envelope detectors (standard and dip-bridged) with 12-channel coincidence filtering, benchmarked against YASA.
- **Spectral & Infraslow Analysis:** Full-night Welch PSD / slow-wave (0.75–4 Hz) tracking and Excess Infra Power (EIP, 5–50 mHz) analysis via duration- and gap-permuted surrogates (*Lázár et al., 2019*).
- **ECG & HRV Coupling:** R–R tachogram cleaning and hypnogram-segmented NeuroKit2 HRV metrics coupled with fast (≥13 Hz) and slow (<13 Hz) spindle dynamics.
- **Primary N2 Segment Analysis:** Each continuous, artifact-free N2 segment is analyzed at its full duration, aligning C3 spindle density with ECG-derived HRV; within-recording associations are descriptive.
- **Scalp Spindle Beat Maps:** Per-recording YASA maps compare frontal (Fp1−A2, F3−A2), central (C3−A2, C4−A1), and parietal (P3−A2) spindles across all 14 EDFs.
- **Interactive Viewers:** Matplotlib 30 s PSG epoch viewers and standalone HTML comparison reports.

## Project Structure

- `initial_edf_parsing/`
  - `core/` — `.edf` and `.hypart` RLE readers, channel/artifact utilities
  - `spindles/` — Custom, bridged, and YASA spindle detectors, CSV export, scalp beatmap export, evaluation & web report
  - `psd/` — Stage-wise Welch PSDs, slow-wave power export, and full-night spectral evolution
  - `infraslow/` — Excess Infra Power (EIP) and infraslow spindle oscillation scripts
  - `ecg/` — Clean R–R tachogram extraction and HRV–spindle coupling plots
  - `viewers/` — Interactive PSG epoch & spindle viewers, including the full-recording scalp beatmap viewer
- `analysis/` — Configurable hypnogram-segmented NeuroKit2 ECG/HRV batch pipeline
- `literature/` — Reference papers (*Lázár et al., 2015, 2019*)
- [`PLOTS.md`](PLOTS.md) — Concise reference documentation for every generated plot, benchmark report, and interactive viewer
- [`analysis/thesis_overview_spindle_methodology.md`](analysis/thesis_overview_spindle_methodology.md) — Thesis overview, spindle-detector methodology and limitations, benchmark interpretation, and improvement plan

## Setup & Usage

Requires Python 3.10+ with `numpy`, `scipy`, `pandas`, `pyedflib`, `yasa`, `neurokit2`, and `matplotlib`.  
Place raw `.edf` recordings and `hypart/` annotations under `Guildford/` (git-ignored); generated CSVs and plots are saved to `outputs/`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy scipy pandas pyedflib yasa neurokit2 matplotlib

# Export YASA (11–16 Hz) spindle CSVs, YASA (0.3–1.5 Hz) slow-wave CSVs, and ECG morphology CSVs
python initial_edf_parsing/spindles/export_spindles_csv.py
python initial_edf_parsing/psd/export_slow_waves_csv.py
python -m initial_edf_parsing.ecg.export_ecg_morphology_csv

# Export frontal, central, and parietal spindle rasters for all EDFs
python -m initial_edf_parsing.spindles.export_spindle_beatmaps

# Browse full-recording spindle rasters and switch between recordings
python -m initial_edf_parsing.viewers.spindle_beatmap_viewer

# Run Excess Infra Power (EIP) analysis
python initial_edf_parsing/infraslow/excess_infra_power.py

# Export clean thesis-ready PNGs without baked-in figure legend footers
SZAKDOLG_NO_CAPTION=1 python initial_edf_parsing/psd/W2vs3_4.py

# Run the primary full-segment N2 spindle–HRV coupling analysis
python -m initial_edf_parsing.ecg.n2_window_coupling

# Launch interactive PSG epoch & spindle viewer (add --compare-custom for live detector overlay)
python initial_edf_parsing/viewers/epoch_viewer.py
```

The N2 coupling script writes one row per complete clean-N2 segment to
`outputs/ecg_csv/n2_segment_coupling.csv`, descriptive within-recording
correlations to `outputs/reports/`, and a correlation plot to
`outputs/figures/ecg/`. It loads pre-exported YASA spindle CSVs (`outputs/spindles_csv/yasa/`).
ECG quality filters are retained; frequency-domain HRV is omitted
from segments shorter than 300 seconds. An optional `--window-sec 300` enables
fixed-duration windows instead. The dataset contains 14 recordings from two
coded participants, not just one. No respiration channel was found, so HF-HRV
is not respiration-adjusted.

The channel-specific beatmap exporter writes one five-row PNG per EDF to
`outputs/figures/spindle_beatmaps/` (Fp1−A2 and F3−A2 frontal channels, C3−A2
and C4−A1 central channels, and P3−A2 parietal). It also saves compact event caches to
`outputs/spindle_beatmap_events/`, which the interactive viewer uses to show
each complete Lights-Off-to-Lights-On recording and switch between nights
without rerunning spindle detection. Events are rendered as uniform-contrast
11–16 Hz frequency-vs-time scatter points with right-hand frequency histograms
(no amplitude heatmap), and the 13 Hz line is only a conventional reference, not a
hard biological boundary.
