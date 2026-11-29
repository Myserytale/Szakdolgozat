"""Macro Co-Evolution Plot: Sleep Stages, HR, Parasympathetic HRV, and Fast/Slow Spindles."""

import sys
import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecg import BAND_COLORS, FAST_CUTOFF_HZ, OUT_FIG_DIR, align_ecg_segments_with_spindles, extract_clean_tachogram
from night_spectrum_evolution_csv import (
    BED_WAKE_CSV, ECG_HYP_CSV, SPINDLES_CSV_DIR,
    compute_rolling_spindle_rate, load_bed_wake_windows, load_hypnogram_from_ecg_csv, load_spindle_df,
)
from plot_caption import PLOT_CAPTIONS, savefig_with_caption
from reading_working import load_ecg

# 1. Settings
SUBJECT, SP, DETECTOR, FS_GRID, EPOCH_SEC = "BB0008", 2, "yasa", 4.0, 30
STEM = f"{SUBJECT}_SP{SP}"
OUT_PATH = OUT_FIG_DIR / "ecg_spindle_full_night.png"

# 2. Load & align raw EDF tachogram, segment HRV CSV, and fast/slow spindles
off_s, on_s = load_bed_wake_windows(BED_WAKE_CSV)[STEM]
sleep_dur_h = (on_s - off_s) / 3600.0
hyp_1hz = load_hypnogram_from_ecg_csv(
    pd.read_csv(ECG_HYP_CSV, usecols=["subject", "sp", "hypno", "length"]), STEM
)
ecg_d = load_ecg(f"{STEM}.edf")
tach = extract_clean_tachogram(ecg_d["rpeaks"], ecg_d["fs"], len(ecg_d["ecg_raw"]), fs_grid=FS_GRID)

samples_ep = int(EPOCH_SEC * FS_GRID)
ihr_sleep = tach["ihr_bpm"][int(round(off_s * FS_GRID)) : int(round(on_s * FS_GRID))]
n_ep = min(len(hyp_1hz) // EPOCH_SEC, len(ihr_sleep) // samples_ep)
hyp_ep = hyp_1hz[: n_ep * EPOCH_SEC : EPOCH_SEC]
t_h = np.arange(n_ep, dtype=float) * EPOCH_SEC / 3600.0

ihr_mat = ihr_sleep[: n_ep * samples_ep].reshape(n_ep, samples_ep)
hr_30s = np.where(np.any(np.isfinite(ihr_mat), axis=1), np.nanmean(ihr_mat, axis=1), np.nan)

sp_df = load_spindle_df(SPINDLES_CSV_DIR / DETECTOR / f"{STEM}.csv", off_s, on_s)
sp_fast = sp_df[sp_df["frequency_Hz"] >= FAST_CUTOFF_HZ]
sp_slow = sp_df[sp_df["frequency_Hz"] < FAST_CUTOFF_HZ]
fast_rate = compute_rolling_spindle_rate(sp_fast, n_ep, epoch_sec=float(EPOCH_SEC), smooth_win=5)
slow_rate = compute_rolling_spindle_rate(sp_slow, n_ep, epoch_sec=float(EPOCH_SEC), smooth_win=5)

seg_df = align_ecg_segments_with_spindles(detector=DETECTOR).query("subject == @SUBJECT and sp == @SP")
t0, t1 = seg_df["seg_start_rel_s"].to_numpy(float) / 3600.0, seg_df["seg_end_rel_s"].to_numpy(float) / 3600.0
tmid = 0.5 * (t0 + t1)

# 3. Plot 4-row figure
fig, (ax_hyp, ax_hr, ax_hrv, ax_sp) = plt.subplots(
    4, 1, figsize=(14, 10.2), sharex=True, gridspec_kw={"height_ratios": [0.85, 1.15, 1.15, 1.25], "hspace": 0.30}
)
stage_to_y = {5: 0.0, 0: 1.0, 1: 2.0, 2: 3.0, 3: 4.0, 4: 5.0}
ax_hyp.step(t_h, np.array([stage_to_y.get(int(c), np.nan) for c in hyp_ep]), where="post", color="#222222", lw=1.2)
ax_hyp.set_yticks(range(6)); ax_hyp.set_yticklabels(["W", "REM", "N1", "N2", "N3", "N4"], fontsize=8.5)
ax_hyp.set_ylim(-0.4, 5.4); ax_hyp.invert_yaxis(); ax_hyp.set_xlim(0.0, sleep_dur_h)
ax_hyp.set_ylabel("Stage"); ax_hyp.grid(True, ls="--", alpha=0.3)
ax_hyp.set_title(f"{STEM} — Macro Co-Evolution: Sleep Architecture, Cardiac Activity & Fast/Slow Spindles", fontsize=11.5, fontweight="bold")

ax_hr.plot(t_h, hr_30s, color="#1f77b4", lw=1.1, alpha=0.85, label="Raw EDF IHR (30s epoch mean)")
hr_seg = seg_df["mean_hr_bpm"].to_numpy(float)
m_hr = np.isfinite(hr_seg)
ax_hr.hlines(hr_seg[m_hr], t0[m_hr], t1[m_hr], colors="#d62728", lw=2.3, label="NeuroKit2 CSV usable segments", zorder=4)
ax_hr.set_ylabel("Heart Rate (bpm)"); ax_hr.grid(True, ls="--", alpha=0.3); ax_hr.legend(loc="upper right", fontsize=8.5, ncol=2)
ax_hr.set_title("Heart Rate: Continuous Raw EDF Tachogram vs. Segment CSV", fontsize=10, fontweight="bold")

ax_hrv_r = ax_hrv.twinx()
rmssd, hf = seg_df["rmssd_ms"].to_numpy(float), seg_df["hf_power"].to_numpy(float)
m_rm, m_hf = np.isfinite(rmssd), np.isfinite(hf)
ax_hrv.hlines(rmssd[m_rm], t0[m_rm], t1[m_rm], colors="#2ca02c", lw=2.4, label="RMSSD (ms)")
ax_hrv.plot(tmid[m_rm], rmssd[m_rm], "o", color="#2ca02c", ms=3.2)
ax_hrv_r.hlines(hf[m_hf], t0[m_hf], t1[m_hf], colors="#9467bd", lw=2.0, ls="--", label="HF Power (s²)")
ax_hrv_r.plot(tmid[m_hf], hf[m_hf], "s", color="#9467bd", ms=3.0)
ax_hrv.set_ylabel("RMSSD (ms)", color="#2ca02c"); ax_hrv_r.set_ylabel("HF Power (s²)", color="#9467bd")
ax_hrv.tick_params(axis="y", colors="#2ca02c"); ax_hrv_r.tick_params(axis="y", colors="#9467bd")
ax_hrv.set_title("Segment-Level Parasympathetic HRV (Usable Segments)", fontsize=10, fontweight="bold")
ax_hrv.grid(True, ls="--", alpha=0.3)
h1, l1 = ax_hrv.get_legend_handles_labels(); h2, l2 = ax_hrv_r.get_legend_handles_labels()
ax_hrv.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5, ncol=2)

ax_sp.plot(t_h, fast_rate, color=BAND_COLORS["fast"], lw=1.9, label=f"Fast ≥{FAST_CUTOFF_HZ:.0f} Hz (n={len(sp_fast)})")
ax_sp.plot(t_h, slow_rate, color=BAND_COLORS["slow"], lw=1.9, label=f"Slow <{FAST_CUTOFF_HZ:.0f} Hz (n={len(sp_slow)})")
ax_sp.set_ylabel("Spindle Rate (/min)"); ax_sp.set_xlabel("Time from Lights-Off (hours)"); ax_sp.grid(True, ls="--", alpha=0.3)
ax_sp.set_title(f"{DETECTOR.upper()} Fast (≥13 Hz) vs. Slow (<13 Hz) Spindle Rate (C3, 2.5m avg)", fontsize=10, fontweight="bold")
ax_sp.legend(loc="upper right", fontsize=8.5, ncol=2)

fig.subplots_adjust(left=0.07, right=0.92, top=0.94, bottom=0.06)
savefig_with_caption(fig, OUT_PATH, *PLOT_CAPTIONS["ecg_spindle_full_night"], dpi=150)
print(f"Saved {OUT_PATH}")
if "--show" in sys.argv:
    plt.show()
plt.close(fig)
