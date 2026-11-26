# Sleep Spindle, Infraslow Oscillation & HRV Coupling in Polysomnography

**Bachelor's Thesis** · Babeș-Bolyai University (B.Sc. in Information Engineering)  
**Author:** Lengyel László-Levente · **Supervisor:** Assoc. Prof. Dr. Zsolt I. Lázár

Python signal-processing and analysis pipeline for multi-night 256 Hz clinical polysomnography (12 scalp EEG derivations, ECG, and RLE-encoded hypnograms/artifact masks).

## Main Features

- **Sleep Spindle Detection:** 11–16 Hz Butterworth bandpass + Hilbert-envelope detectors (standard and dip-bridged) with 12-channel coincidence filtering, benchmarked against YASA.
- **Spectral & Infraslow Analysis:** Full-night Welch PSD / slow-wave (0.75–4 Hz) tracking and Excess Infra Power (EIP, 5–50 mHz) analysis via duration- and gap-permuted surrogates (*Lázár et al., 2019*).
- **ECG & HRV Coupling:** R–R tachogram cleaning and hypnogram-segmented NeuroKit2 HRV metrics coupled with fast (≥13 Hz) and slow (<13 Hz) spindle dynamics.
- **Interactive Viewers:** Matplotlib 30 s PSG epoch viewers and standalone HTML comparison reports.

## Project Structure

- `initial_edf_parsing/`
  - `core/` — `.edf` and `.hypart` RLE readers, channel/artifact utilities
  - `spindles/` — Custom, bridged, and YASA spindle detectors, CSV export, evaluation & web report
  - `psd/` — Stage-wise Welch PSDs, slow-wave power export, and full-night spectral evolution
  - `infraslow/` — Excess Infra Power (EIP) and infraslow spindle oscillation scripts
  - `ecg/` — Clean R–R tachogram extraction and HRV–spindle coupling plots
  - `viewers/` — Interactive PSG epoch & spindle viewers (raw EDF and CSV-backed)
- `analysis/` — Configurable hypnogram-segmented NeuroKit2 ECG/HRV batch pipeline
- `literature/` — Reference papers (*Lázár et al., 2015, 2019*)

## Setup & Usage

Requires Python 3.10+ with `numpy`, `scipy`, `pandas`, `pyedflib`, `yasa`, `neurokit2`, and `matplotlib`.  
Place raw `.edf` recordings and `hypart/` annotations under `Guildford/` (git-ignored); generated CSVs and plots are saved to `outputs/`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy scipy pandas pyedflib yasa neurokit2 matplotlib

# Export multi-detector spindle CSVs
python initial_edf_parsing/spindles/export_spindles_csv.py

# Run Excess Infra Power (EIP) analysis
python initial_edf_parsing/infraslow/excess_infra_power.py

# Launch interactive CSV-backed PSG epoch viewer
python initial_edf_parsing/viewers/epoch_viewer_csv.py
```
