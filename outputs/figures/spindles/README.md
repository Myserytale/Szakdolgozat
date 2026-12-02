# Sleep Spindle Detection, Benchmarking & Viewers (`spindles/`)

[← All Figure Categories](../README.md) · [Root `PLOTS.md`](../../../PLOTS.md)

## 1. Detector Comparison Overlay: Custom SciPy, Dip-Bridged & YASA

![Spindle Detector Comparison Overlay](spindle_comparison_yasa.png)

- **Script:** [`spindle_eval.py`](../../../initial_edf_parsing/spindles/spindle_eval.py)
- **Data & Method:** Clean N2 `C3` EEG + 11–16 Hz Hilbert envelope windows (`BB0008_SP2.edf`) comparing Standard Custom (1.5 SD), Dip-Bridged (1.5 / 2.0 SD, `≤0.2 s` dip), and YASA reference detections.
- **What It Shows:** **Left (A):** canonical N2 spindle burst where all three detectors agree closely. **Right (B):** brief `<0.2 s` envelope dip causing Standard Custom fragmentation/miss while Dip-Bridged recovers the full YASA event.

---

## 2. Interactive Detector Benchmark Dashboard

- **Report:** [`spindle_methods_webapp.html`](../../reports/spindle_methods_webapp.html) (backed by [`spindle_comparison_report.json`](../../reports/spindle_comparison_report.json))
- **Script:** [`spindle_webapp.py`](../../../initial_edf_parsing/spindles/spindle_webapp.py)
- **What It Shows:** Standalone Plotly HTML dashboard benchmarking Standard Custom (1.5 SD) and Dip-Bridged Custom (1.5 / 2.0 SD, `≤0.2 s` dip bridging) against YASA (`IoU ≥ 0.2`) with KPI cards, clean-N2 event/sample/boundary metrics, stage-wise density/count charts, and an SD-threshold sweep.

---

## 3. Interactive 30 s PSG Epoch & Spindle Viewer

- **Script:** [`epoch_viewer.py`](../../../initial_edf_parsing/viewers/epoch_viewer.py) (multi-night YASA CSV-backed viewer across all 14 recordings with toggleable `≥5`-channel scalp coincidence filtering and on-demand live Custom/Dip-Bridged overlay via `--compare-custom` or key `C`).
- **What It Shows:** 4 interactive panels — click-to-jump hypnogram (`W, REM, N1–N4`) with artifact track, 30 s raw `C3` EEG with spindle spans, 11–16 Hz sigma + Hilbert envelope (+ optional 1.5/2.0 SD thresholds), and 0.5–40 Hz cleaned ECG with R-peaks.
