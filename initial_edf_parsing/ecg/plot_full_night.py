"""Full-Night Sleep Architecture, Heart Rate, and Segment-Level Parasympathetic HRV.

Generates a 3-panel summary figure for a single forced-desynchrony night
(``BB0008_SP2``) aligning:
  1. 30-second sleep stage hypnogram (Wake, REM, N1–N4).
  2. Continuous instantaneous heart rate (IHR, bpm) from the raw EDF R-peaks
     (resampled to 4 Hz, then averaged into 30 s epochs) overlaid with the
     pre-computed NeuroKit2 segment-level mean HR from ``ECG_HYP_CSV``.
  3. Segment-level parasympathetic HRV metrics (RMSSD in ms on the left y-axis;
     log10 HF power in s² on the twin right y-axis).

Inputs:
  - ``BED_WAKE_CSV``: Lights-off / lights-on timestamps (seconds from EDF start).
  - ``ECG_HYP_CSV``: Pre-computed NeuroKit2 segment HRV & hypnogram CSV.
  - ``BB0008_SP2.edf``: Raw EDF containing ECG and R-peak annotations.

Output:
  - ``OUT_FIG_DIR / "ecg_spindle_full_night.png"`` (150 dpi PNG).
"""

import sys
import matplotlib

# Use a non-interactive backend when saving to disk unless --show is passed
if __name__ == "__main__" and "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from initial_edf_parsing.core.reading_working import (
    BED_WAKE_CSV,
    load_bed_wake_windows,
    load_ecg,
    plot_hypnogram_step,
)
from initial_edf_parsing.ecg.ecg import (
    ECG_HYP_CSV,
    OUT_FIG_DIR,
    extract_clean_tachogram,
    load_hypnogram_from_ecg_csv,
)

# 1. Settings: target participant/episode, uniform tachogram grid (4 Hz), and 30 s epoch size
SUBJECT, SP, FS_GRID, EPOCH_SEC = "BB0008", 2, 4.0, 30
STEM = f"{SUBJECT}_SP{SP}"
OUT_PATH = OUT_FIG_DIR / "ecg_spindle_full_night.png"


def main() -> None:
    """Load full-night ECG/HRV data for BB0008_SP2 and render the 3-row diagnostic plot."""
    # Step 1: Load sleep window, 1 Hz hypnogram, and raw ECG R-peaks -> 4 Hz tachogram
    # Look up lights-off and lights-on times (seconds) to compute total sleep window in hours
    off_s, on_s = load_bed_wake_windows(BED_WAKE_CSV)[STEM]
    sleep_dur_h = (on_s - off_s) / 3600.0
    # Reconstruct the 1 Hz hypnogram vector from the segment-level CSV
    hyp_1hz = load_hypnogram_from_ecg_csv(
        pd.read_csv(ECG_HYP_CSV, usecols=["subject", "sp", "hypno", "length"]), STEM
    )
    # Load raw ECG signal, sampling rate (Hz), and R-peak sample indices
    ecg_d = load_ecg(f"{STEM}.edf")
    # Convert R-peaks into a uniform 4 Hz instantaneous heart rate (bpm) tachogram
    tach = extract_clean_tachogram(ecg_d["rpeaks"], ecg_d["fs"], len(ecg_d["ecg_raw"]), fs_grid=FS_GRID)

    # Step 2: Average the 4 Hz heart-rate grid into 30-second sleep-scoring epochs
    # Number of 4 Hz samples per 30 s sleep-scoring epoch (30 * 4 = 120 samples)
    samples_ep = int(EPOCH_SEC * FS_GRID)
    # Slice the 4 Hz IHR array to the [lights-off, lights-on] sleep window
    ihr_sleep = tach["ihr_bpm"][int(round(off_s * FS_GRID)) : int(round(on_s * FS_GRID))]
    # Truncate both hypnogram and IHR to the same integer number of complete 30 s epochs
    n_ep = min(len(hyp_1hz) // EPOCH_SEC, len(ihr_sleep) // samples_ep)
    # Downsample 1 Hz hypnogram to one label per 30 s epoch and build epoch time axis in hours
    hyp_ep = hyp_1hz[: n_ep * EPOCH_SEC : EPOCH_SEC]
    t_h = np.arange(n_ep, dtype=float) * EPOCH_SEC / 3600.0

    # Reshape 4 Hz IHR into (n_ep, 120) so each row is one 30 s epoch, then take epoch means
    ihr_mat = ihr_sleep[: n_ep * samples_ep].reshape(n_ep, samples_ep)
    # Guard against all-NaN epochs (np.nanmean on an all-NaN row emits a RuntimeWarning)
    hr_30s = np.where(np.any(np.isfinite(ihr_mat), axis=1), np.nanmean(ihr_mat, axis=1), np.nan)

    # Step 3: Load pre-computed NeuroKit2 usable HRV segments and convert timestamps to hours
    # Filter the HRV CSV to usable segments for this night and sanitize ±inf values
    seg_df = pd.read_csv(ECG_HYP_CSV).query("subject == @SUBJECT and sp == @SP and usable_segment == 1").copy()
    seg_df = seg_df.replace([np.inf, -np.inf], np.nan)
    # Each period index is a 20-minute (1200 s) block; convert segment [start, end] to hours
    t0 = (seg_df["period"].to_numpy(float) * 1200.0 + seg_df["start"].to_numpy(float)) / 3600.0
    t1 = t0 + seg_df["length"].to_numpy(float) / 3600.0

    # Step 4: Draw the 3-row figure (Hypnogram, Heart Rate, Segment HRV) and save PNG
    fig, (ax_hyp, ax_hr, ax_hrv) = plt.subplots(
        3, 1, figsize=(13.5, 7.6), sharex=True, gridspec_kw={"height_ratios": [0.85, 1.15, 1.15], "hspace": 0.28}
    )
    # Row 1: Stepped hypnogram across the lights-off -> lights-on window
    plot_hypnogram_step(ax_hyp, t_h, hyp_ep, xlim=(0.0, sleep_dur_h))
    ax_hyp.set_title(f"{STEM} — Full-Night Sleep Stages, Heart Rate & Parasympathetic HRV", fontsize=11.5, fontweight="bold")
    ax_hyp.tick_params(labelbottom=False)

    # Row 2: Continuous 30 s epoch mean HR (blue line) vs. usable segment means (red horizontal bars)
    ax_hr.plot(t_h, hr_30s, color="#1f77b4", lw=1.1, alpha=0.85, label="Raw EDF IHR (30s epoch mean)")
    hr_seg = seg_df["mean_hr_bpm"].to_numpy(float)
    m_hr = np.isfinite(hr_seg)
    ax_hr.hlines(hr_seg[m_hr], t0[m_hr], t1[m_hr], colors="#d62728", lw=2.3, label="NeuroKit2 CSV usable segments", zorder=4)
    ax_hr.set_ylabel("Heart Rate (bpm)")
    ax_hr.grid(True, ls="--", alpha=0.3)
    ax_hr.legend(loc="upper right", fontsize=8.5, ncol=2)
    ax_hr.set_title("Heart Rate: Continuous Raw EDF Tachogram vs. Segment CSV", fontsize=10, fontweight="bold")
    ax_hr.tick_params(labelbottom=False)

    # Row 3: Dual y-axis HRV panel (left: RMSSD in ms; right: log10 HF power in s^2)
    ax_hrv_r = ax_hrv.twinx()
    rmssd = seg_df["rmssd_ms"].to_numpy(float)
    hf = seg_df["hf_power"].to_numpy(float)
    # Take base-10 log of strictly positive HF power values so skewed power spans are readable
    log_hf = np.where(hf > 0, np.log10(hf), np.nan)
    m_rm, m_hf = np.isfinite(rmssd), np.isfinite(log_hf)
    ax_hrv.hlines(rmssd[m_rm], t0[m_rm], t1[m_rm], colors="#2ca02c", lw=2.6, label="RMSSD (ms)")
    ax_hrv_r.hlines(log_hf[m_hf], t0[m_hf], t1[m_hf], colors="#9467bd", lw=2.2, ls="--", label=r"$\log_{10}$ HF Power ($\mathrm{s}^2$)")
    ax_hrv.set_ylabel("RMSSD (ms)", color="#2ca02c")
    ax_hrv_r.set_ylabel(r"$\log_{10}$ HF Power ($\mathrm{s}^2$)", color="#9467bd")
    ax_hrv.tick_params(axis="y", colors="#2ca02c")
    ax_hrv_r.tick_params(axis="y", colors="#9467bd")
    ax_hrv.set_xlabel("Time from Lights-Off (hours)")
    ax_hrv.set_title("Segment-Level Parasympathetic HRV (Usable Segments)", fontsize=10, fontweight="bold")
    ax_hrv.grid(True, ls="--", alpha=0.3)
    # Merge legend handles and labels from both twin axes into one unified legend box
    h1, l1 = ax_hrv.get_legend_handles_labels()
    h2, l2 = ax_hrv_r.get_legend_handles_labels()
    ax_hrv.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5, ncol=2)

    fig.subplots_adjust(left=0.07, right=0.92, top=0.93, bottom=0.075)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150)
    print(f"Saved {OUT_PATH}")
    if "--show" in sys.argv:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
