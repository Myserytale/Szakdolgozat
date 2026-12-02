# Spectral & Sleep-Stage Analysis (`psd/`)

[← All Figure Categories](../README.md) · [Root `PLOTS.md`](../../../PLOTS.md)

## 1. NREM Stage-Wise PSD Comparison (N2 vs. N3 vs. N4)

![NREM Stage-Wise PSD Comparison](psd_stage_comparison.png)

- **Script:** [`W2vs3_4.py`](../../../initial_edf_parsing/psd/W2vs3_4.py)
- **Data & Method:** `BB0008_SP2.edf` (`C3`, 256 Hz); clean 10 s epochs (`artefacts == 0`) across N2 (`n=1002`), N3 (`n=101`), and N4 (`n=320`); 4 s Hann Welch PSD (50% overlap, 0.25 Hz resolution).
- **What It Shows:** **Left (log 0.5–25 Hz):** progressive delta (0.5–4 Hz) power build-up from N2 → N3 → N4. **Right (linear 8–20 Hz):** sigma spindle peak annotated in N2 (`14.50 Hz`, `3.54 µV²/Hz`) and attenuated/slower in N4.

---

## 2. Representative Clean 10 s Raw EEG Traces (N2, N3, N4)

![Representative Clean 10 s Raw EEG Traces](traces_stage_comparison.png)

- **Script:** [`W2vs3_4.py`](../../../initial_edf_parsing/psd/W2vs3_4.py)
- **Data & Method:** Representative artifact-clean 10 s raw `C3` traces from `BB0008_SP2.edf` plotted on a shared `±100 µV` scale, shading an interior YASA spindle burst in N2.
- **What It Shows:** Progression from low-voltage N2 background with a canonical spindle burst to emerging slow waves in N3 and continuous high-amplitude (>75 µV) delta oscillations in N4.
