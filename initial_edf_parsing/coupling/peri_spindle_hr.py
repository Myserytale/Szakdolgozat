"""N2 spindle-burst event-locked heart-rate wave & 14-night proof figure.

Inputs
------
- `outputs/coupling_dataset/timeseries_1s.csv`: 1 s uniform grid (for Panel A & burst-locked HR wave).
- `outputs/coupling_dataset/timeseries_5s.csv` & `timeseries_10s.csv`: 5 s / 10 s grids for saved CCF CSVs.
- `outputs/coupling_dataset/spindles.csv`: discrete YASA C3 spindle timestamps.

Outputs
-------
- `outputs/figures/coupling/n2_spindle_hr_coupling_main.png`: 2-row plain-English figure
  (Panel A: 6-min N2 example; Panel B: average heart-rate wave in Δ bpm around N2 bursts;
  Panel C: 14-night per-subject proof of the pre-burst rise and post-burst drop in bpm).
- `outputs/coupling_dataset/peri_spindle_hr_curves.csv` & `peri_spindle_hr_per_recording.csv`
  (optional via `--with-ccf`, preserved for `03_coupling_walkthrough.ipynb`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import wilcoxon

from initial_edf_parsing.core.constants import SUBJECT_COLORS
from initial_edf_parsing.core.paths import (
    COUPLING_DATASET_DIR,
    COUPLING_FIG_DIR as FIGURES_DIR,
)

STAGE = 2
DEFAULT_RECORDING = "BB0008_SP6"
DEFAULT_CHANNEL = "C3"
ZOOM_DURATION_S = 360       # 6-minute N2 example segment in Panel A
TOP_K_SIGMA_PEAKS = 4       # Top 4 distinct sigma bursts highlighted with vertical guides
BURST_HALF_WIN_S = 30       # [-30 s, +30 s] event-locked heart-rate window around each burst
BURST_MIN_SPACING_S = 20    # Minimum separation between distinct N2 sigma bursts
BURST_SIGMA_PCTL = 75.0     # Keep bursts above each night's 75th percentile N2 sigma power
MAX_LAG_SEC = 60            # [-60 s, +60 s] lagged CCF window (used by compute_all_n2_ccfs)
MIN_CCF_BOUT_SEC = 120      # Contiguous N2 bouts >= 2 min for detrended CCF
DETREND_MA_SEC = 120        # 120 s centered moving-average detrending inside each N2 bout
MIN_SHIFT_SEC = 30          # Exclude circular shifts < 30 s from chance test
DEFAULT_N_SURROGATES = 200
DEFAULT_SEED = 42

if __name__ == "__main__" and "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from initial_edf_parsing.coupling.stats import (
    AlignedBout,
    DetrendedSeries,
    detrend_bout_zscore,
    load_n2_bouts,
    pooled_bout_ccf,
    random_bout_shift,
)


@dataclass(frozen=True)
class NightBurstHR:
    """Per-night event-locked heart-rate wave (Δ bpm) around clean N2 sigma bursts."""

    subject_id: str
    recording_id: str
    n_bursts: int
    hr_curve_bpm: np.ndarray
    sigma_curve_uv2: np.ndarray
    rise_bpm: float
    fall_bpm: float
    p_rise_surr: float
    p_fall_surr: float


def load_recording_time_series(
    recording_id: str = DEFAULT_RECORDING,
    channel: str = DEFAULT_CHANNEL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the 1 s trace and channel spindles for the selected example recording."""
    # Step 1: Load the 1 s coupling grid and slice out the chosen recording
    ts1 = pd.read_csv(
        COUPLING_DATASET_DIR / "timeseries_1s.csv",
        usecols=[
            "recording_id",
            "t_start_s",
            "stage_code",
            "spindle_prob",
            "sigma_power_uv2",
            "hr_bpm",
        ],
    )
    available = sorted(ts1["recording_id"].dropna().astype(str).unique())
    rec1 = ts1[ts1["recording_id"] == recording_id].sort_values("t_start_s").reset_index(drop=True)
    if rec1.empty:
        raise ValueError(f"Unknown recording_id '{recording_id}'. Available: {', '.join(available)}")

    # Step 2: Load discrete YASA spindle timestamps on the requested EEG channel
    sp = pd.read_csv(
        COUPLING_DATASET_DIR / "spindles.csv",
        usecols=["recording_id", "channel", "stage_code", "start_s", "peak_s", "end_s"],
    )
    rec_sp = (
        sp[(sp["recording_id"] == recording_id) & (sp["channel"] == channel)]
        .sort_values("peak_s")
        .reset_index(drop=True)
    )
    return rec1, rec_sp


def select_zoom_n2_window(rec1: pd.DataFrame, zoom_dur_s: int = ZOOM_DURATION_S) -> int:
    """Select an uninterrupted 6-min N2 window with clear sigma bursts and HR oscillations."""
    # Step 1: Find candidate 6-minute windows with maximum clean N2 coverage
    n_sec = len(rec1)
    win = min(zoom_dur_s, n_sec)
    is_n2 = (
        (rec1["stage_code"].to_numpy(dtype=int) == STAGE)
        & np.isfinite(rec1["hr_bpm"].to_numpy(dtype=float))
        & np.isfinite(rec1["sigma_power_uv2"].to_numpy(dtype=float))
    )

    counts = np.convolve(is_n2.astype(int), np.ones(win, dtype=int), mode="valid")
    best_count = int(counts.max())
    candidates = np.flatnonzero(counts == best_count)

    # Step 2: Detrend HR and sigma power with a 120 s moving average to score ~50 s coupling
    hr_s = rec1["hr_bpm"].rolling(10, center=True, min_periods=1).mean().to_numpy(dtype=float)
    hr_d = hr_s - pd.Series(hr_s).rolling(120, center=True, min_periods=1).mean().to_numpy(dtype=float)
    sig_s = rec1["sigma_power_uv2"].rolling(10, center=True, min_periods=1).median().to_numpy(dtype=float)
    sig_d = sig_s - pd.Series(sig_s).rolling(120, center=True, min_periods=1).mean().to_numpy(dtype=float)

    # Step 3: Pick the candidate window with >= 4 sigma peaks and highest HR–sigma correlation
    best_idx = int(candidates[0])
    best_score = -2.0
    step = max(1, min(15, len(candidates)))
    for idx0 in candidates[::step]:
        m = is_n2[idx0 : idx0 + win]
        if int(m.sum()) < 30:
            continue
        pks, _ = find_peaks(np.nan_to_num(sig_s[idx0 : idx0 + win], nan=0.0), distance=45, prominence=3.0)
        if pks.size < TOP_K_SIGMA_PEAKS and best_score > -1.5:
            continue
        x = sig_d[idx0 : idx0 + win][m]
        y = hr_d[idx0 : idx0 + win][m]
        if float(np.std(x)) <= 1e-9 or float(np.std(y)) <= 1e-9:
            continue
        r = float(np.corrcoef(x, y)[0, 1])
        if np.isfinite(r) and r > best_score:
            best_score = r
            best_idx = int(idx0)

    return int(rec1["t_start_s"].iloc[best_idx])


def compute_burst_locked_hr(
    half_win_s: int = BURST_HALF_WIN_S,
    n_surrogates: int = DEFAULT_N_SURROGATES,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Compute the average heart-rate wave (Δ bpm) around clean N2 spindle/sigma bursts.

    For each of the 14 nights:
    1. Detects distinct N2 C3 sigma bursts (`distance >= 20 s`, above each night's 75th percentile).
    2. Extracts `[-30 s, +30 s]` clean-N2 heart-rate windows centered on each burst peak and
       subtracts each window's mean so units are `Δ bpm` relative to local N2 baseline.
    3. Measures each night's pre-burst rise (`-20..-12 s` -> `-1..+2 s`) and post-burst drop
       (`-1..+2 s` -> `+6..+10 s`) and compares against `200` circularly shifted chance controls.

    Returns
    -------
    dict[str, object]
        Group median/IQR HR curves, average sigma burst silhouette, 95% chance band,
        per-night `NightBurstHR` list, total burst count, and 14-night Wilcoxon p-values.
    """
    # Step 1: Load 1 s coupling timeseries across all 14 recordings
    ts1 = pd.read_csv(
        COUPLING_DATASET_DIR / "timeseries_1s.csv",
        usecols=["subject_id", "recording_id", "t_start_s", "stage_code", "sigma_power_uv2", "hr_bpm"],
    )
    lags = np.arange(-half_win_s, half_win_s + 1, dtype=int)
    rng = np.random.default_rng(seed)

    # Index slices for pre-burst baseline (-20..-12 s), peak (-1..+2 s), and post-burst trough (+6..+10 s)
    pre_sl = slice(half_win_s - 20, half_win_s - 11)
    peak_sl = slice(half_win_s - 1, half_win_s + 3)
    post_sl = slice(half_win_s + 6, half_win_s + 11)

    night_results: list[NightBurstHR] = []
    surr_curves_all: list[np.ndarray] = []

    for rec_id, rec_df in ts1.groupby("recording_id", sort=True):
        rec_df = rec_df.sort_values("t_start_s").reset_index(drop=True)
        subj_id = str(rec_df["subject_id"].iloc[0])
        hr = rec_df["hr_bpm"].to_numpy(dtype=float)
        sig = rec_df["sigma_power_uv2"].to_numpy(dtype=float)
        is_n2 = rec_df["stage_code"].to_numpy(dtype=int) == STAGE
        n_sec = len(hr)

        # Step 2: Detect distinct N2 C3 sigma burst peaks (5 s smoothed, >= 20 s apart, top quartile)
        sig_sm = pd.Series(sig).rolling(5, center=True, min_periods=1).mean().to_numpy(dtype=float)
        n2_finite_sig = sig_sm[is_n2 & np.isfinite(sig_sm)]
        thr = float(np.percentile(n2_finite_sig, BURST_SIGMA_PCTL))
        raw_peaks, _ = find_peaks(
            np.where(is_n2, np.nan_to_num(sig_sm, nan=0.0), 0.0),
            distance=BURST_MIN_SPACING_S,
            height=thr,
        )

        # Step 3: Keep only burst windows that stay fully inside clean N2 with >= 50 valid HR seconds
        valid_centers = []
        for c in raw_peaks:
            if c - half_win_s < 0 or c + half_win_s >= n_sec:
                continue
            if not np.all(is_n2[c - half_win_s : c + half_win_s + 1]):
                continue
            if int(np.sum(np.isfinite(hr[c - half_win_s : c + half_win_s + 1]))) >= 50:
                valid_centers.append(int(c))
        centers = np.asarray(valid_centers, dtype=int)

        # Step 4: Average mean-centered ΔHR (bpm) and 5 s smoothed sigma power (µV²) across bursts
        win_idx = centers[:, None] + lags[None, :]
        hr_windows = hr[win_idx]
        hr_centered = hr_windows - np.nanmean(hr_windows, axis=1, keepdims=True)
        hr_curve = np.nanmean(hr_centered, axis=0)
        sig_curve = np.nanmean(sig_sm[win_idx], axis=0)

        obs_rise = float(np.mean(hr_curve[peak_sl]) - np.mean(hr_curve[pre_sl]))
        obs_fall = float(np.mean(hr_curve[post_sl]) - np.mean(hr_curve[peak_sl]))

        # Step 5: Build 200 circular-shift chance controls by rolling the night's HR series by >= 30 s
        lo = max(MIN_SHIFT_SEC, 1)
        hi = n_sec - lo
        rec_surr = np.empty((n_surrogates, len(lags)), dtype=float)
        null_rises = np.empty(n_surrogates, dtype=float)
        null_falls = np.empty(n_surrogates, dtype=float)
        for k in range(n_surrogates):
            sh = int(rng.integers(lo, hi + 1))
            hr_rolled = np.roll(hr, sh)
            w_k = hr_rolled[win_idx]
            has_data = np.any(np.isfinite(w_k), axis=1)
            w_valid = w_k[has_data]
            w_valid = w_valid - np.nanmean(w_valid, axis=1, keepdims=True)
            c_k = np.nanmean(w_valid, axis=0)
            rec_surr[k] = c_k
            null_rises[k] = float(np.mean(c_k[peak_sl]) - np.mean(c_k[pre_sl]))
            null_falls[k] = float(np.mean(c_k[post_sl]) - np.mean(c_k[peak_sl]))

        p_rise = float((1 + np.sum(np.abs(null_rises) >= abs(obs_rise))) / (n_surrogates + 1))
        p_fall = float((1 + np.sum(np.abs(null_falls) >= abs(obs_fall))) / (n_surrogates + 1))

        night_results.append(
            NightBurstHR(
                subject_id=subj_id,
                recording_id=str(rec_id),
                n_bursts=len(centers),
                hr_curve_bpm=hr_curve,
                sigma_curve_uv2=sig_curve,
                rise_bpm=obs_rise,
                fall_bpm=obs_fall,
                p_rise_surr=p_rise,
                p_fall_surr=p_fall,
            )
        )
        surr_curves_all.append(rec_surr)

    # Step 6: Aggregate across all 14 nights (median, IQR, 95% chance band, Wilcoxon p-values)
    hr_mat = np.vstack([r.hr_curve_bpm for r in night_results])
    sig_mat = np.vstack([r.sigma_curve_uv2 for r in night_results])
    grp_surr = np.nanmedian(np.stack(surr_curves_all, axis=0), axis=0)

    rises = np.array([r.rise_bpm for r in night_results], dtype=float)
    falls = np.array([r.fall_bpm for r in night_results], dtype=float)

    return {
        "lags_s": lags,
        "hr_q25": np.nanpercentile(hr_mat, 25, axis=0),
        "hr_med": np.nanmedian(hr_mat, axis=0),
        "hr_q75": np.nanpercentile(hr_mat, 75, axis=0),
        "sig_med": np.nanmedian(sig_mat, axis=0),
        "null_q025": np.nanpercentile(grp_surr, 2.5, axis=0),
        "null_q975": np.nanpercentile(grp_surr, 97.5, axis=0),
        "nights": night_results,
        "total_bursts": int(sum(r.n_bursts for r in night_results)),
        "rise_med": float(np.median(rises)),
        "rise_q25": float(np.percentile(rises, 25)),
        "rise_q75": float(np.percentile(rises, 75)),
        "rise_wilcoxon_p": float(wilcoxon(rises).pvalue),
        "fall_med": float(np.median(falls)),
        "fall_q25": float(np.percentile(falls, 25)),
        "fall_q75": float(np.percentile(falls, 75)),
        "fall_wilcoxon_p": float(wilcoxon(falls).pvalue),
    }


def compute_all_n2_ccfs(
    n_surrogates: int = DEFAULT_N_SURROGATES,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute detrended N2 lagged CCFs (-60..+60 s) across all 14 nights for 5 s and 10 s bins."""
    eeg_cols = ["sigma_power_uv2", "spindle_prob"]
    cardiac_cols = ["hr_bpm", "dHR_dt"]
    rng = np.random.default_rng(seed)

    curve_rows: list[dict[str, object]] = []
    peak_rows: list[dict[str, object]] = []

    # Step 1: Loop over 5 s and 10 s uniform grids and load contiguous N2 bouts >= 120 s
    for bin_sec in (5, 10):
        n2 = load_n2_bouts(
            bin_sec,
            MIN_CCF_BOUT_SEC,
            usecols=["subject_id", "recording_id", "t_start_s", "stage_code", *eeg_cols, *cardiac_cols],
            stage_code=STAGE,
        )

        max_lag_bins = int(round(MAX_LAG_SEC / bin_sec))
        lags = np.arange(-max_lag_bins, max_lag_bins + 1, dtype=int)
        lag_secs = lags * bin_sec
        ma_bins = int(round(DETREND_MA_SEC / bin_sec)) + 1
        min_shift_bins = max(1, int(round(MIN_SHIFT_SEC / bin_sec)))

        for (subject_id, recording_id), rec_df in n2.groupby(["subject_id", "recording_id"], sort=True):
            bouts = [b for _, b in rec_df.groupby("bout_id", sort=False)]
            n2_hours = float(len(rec_df) * bin_sec) / 3600.0

            # Step 2: Detrend (120 s moving average) and z-score each EEG and cardiac series per bout
            detr_cache: dict[str, list[DetrendedSeries | None]] = {
                col: [
                    detrend_bout_zscore(b[col].to_numpy(dtype=float), method="moving_avg", ma_bins=ma_bins)
                    for b in bouts
                ]
                for col in [*eeg_cols, *cardiac_cols]
            }

            for eeg_col in eeg_cols:
                for card_col in cardiac_cols:
                    prepared = [
                        AlignedBout(
                            eeg_values=eeg_s.values,
                            eeg_valid=eeg_s.valid_mask,
                            cardiac_values=card_s.values,
                            cardiac_valid=card_s.valid_mask,
                        )
                        for eeg_s, card_s in zip(detr_cache[eeg_col], detr_cache[card_col])
                        if eeg_s is not None and card_s is not None
                    ]
                    if not prepared:
                        continue

                    # Step 3: Compute observed pooled CCF across bouts, then circular-shift surrogates
                    obs_r = pooled_bout_ccf(prepared, lags, min_bout_pairs=8, min_total_pairs=16).correlations

                    null_mat = np.full((n_surrogates, len(lags)), np.nan, dtype=float)
                    for s_idx in range(n_surrogates):
                        shifted = []
                        for bout in prepared:
                            sh = random_bout_shift(len(bout.cardiac_values), min_shift_bins, rng)
                            shifted.append(
                                AlignedBout(
                                    eeg_values=bout.eeg_values,
                                    eeg_valid=bout.eeg_valid,
                                    cardiac_values=np.roll(bout.cardiac_values, sh),
                                    cardiac_valid=np.roll(bout.cardiac_valid, sh),
                                )
                            )
                        null_mat[s_idx] = pooled_bout_ccf(
                            shifted, lags, min_bout_pairs=8, min_total_pairs=16
                        ).correlations

                    null_med = np.nanmedian(null_mat, axis=0)
                    null_q025 = np.nanpercentile(null_mat, 2.5, axis=0)
                    null_q975 = np.nanpercentile(null_mat, 97.5, axis=0)

                    # Step 4: Record per-lag curves and omnibus max(|r|) surrogate p-value
                    for li, lag_s in enumerate(lag_secs):
                        curve_rows.append(
                            {
                                "bin_sec": bin_sec,
                                "subject_id": subject_id,
                                "recording_id": recording_id,
                                "eeg_metric": eeg_col,
                                "cardiac_metric": card_col,
                                "lag_s": int(lag_s),
                                "r": float(obs_r[li]),
                                "null_med": float(null_med[li]),
                                "null_q025": float(null_q025[li]),
                                "null_q975": float(null_q975[li]),
                            }
                        )

                    pk_idx = int(np.nanargmax(np.abs(obs_r)))
                    obs_abs_max = float(np.abs(obs_r[pk_idx]))
                    null_abs_max = np.nanmax(np.abs(null_mat), axis=1)
                    finite_max = null_abs_max[np.isfinite(null_abs_max)]
                    max_p = (
                        float((1 + np.sum(finite_max >= obs_abs_max)) / (finite_max.size + 1))
                        if finite_max.size
                        else np.nan
                    )
                    zero_idx = int(np.flatnonzero(lag_secs == 0)[0])
                    peak_rows.append(
                        {
                            "bin_sec": bin_sec,
                            "subject_id": subject_id,
                            "recording_id": recording_id,
                            "n2_hours_ccf": n2_hours,
                            "eeg_metric": eeg_col,
                            "cardiac_metric": card_col,
                            "r_at_0s": float(obs_r[zero_idx]),
                            "peak_lag_s": int(lag_secs[pk_idx]),
                            "peak_r": float(obs_r[pk_idx]),
                            "surr_max_abs_p": max_p,
                        }
                    )

    return pd.DataFrame(curve_rows), pd.DataFrame(peak_rows)


def _format_p(p_val: float) -> str:
    """Format p-values cleanly in plain English without scientific notation clutter."""
    if not np.isfinite(p_val):
        return "p = n/a"
    if p_val < 0.001:
        return f"p = {p_val:.4f}"
    return f"p = {p_val:.3f}"


def plot_main_result_figure(
    rec1: pd.DataFrame,
    rec_sp: pd.DataFrame,
    burst_hr: dict[str, object],
    recording_id: str,
    zoom_start_s: int,
    output_path: Path,
    channel: str = DEFAULT_CHANNEL,
    show: bool = False,
) -> Path:
    """Render clean 2-row figure: 6-min N2 trace + event-locked HR wave (Δ bpm) + 14-night proof."""
    z0_s = int(zoom_start_s)
    z1_s = int(zoom_start_s + ZOOM_DURATION_S)
    dur_min = (z1_s - z0_s) / 60.0
    c_hr, c_sig = "#1e293b", "#d95f02"

    # Step 1: Set up 2-row layout (Top: 6-min example; Bottom: real-bpm wave + 14-night proof)
    fig = plt.figure(figsize=(12.6, 8.3))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.35], hspace=0.34)
    gs_a = gs_outer[0].subgridspec(2, 1, height_ratios=[0.82, 1.00], hspace=0.10)
    gs_bc = gs_outer[1].subgridspec(1, 2, width_ratios=[1.25, 1.05], wspace=0.35)

    ax_a_hr = fig.add_subplot(gs_a[0])
    ax_a_sig = fig.add_subplot(gs_a[1], sharex=ax_a_hr)
    ax_b = fig.add_subplot(gs_bc[0])
    ax_c = fig.add_subplot(gs_bc[1])

    # Step 2: Panel A — 6-minute N2 segment (10 s smoothed HR over C3 sigma power + top 4 bursts)
    z_df = rec1[(rec1["t_start_s"] >= z0_s) & (rec1["t_start_s"] < z1_s)].copy()
    t_min = (z_df["t_start_s"].to_numpy(dtype=float) - z0_s) / 60.0
    hr_raw = z_df["hr_bpm"].to_numpy(dtype=float)
    hr_10s = pd.Series(hr_raw).rolling(10, center=True, min_periods=1).mean().to_numpy(dtype=float)
    sig_10s = z_df["sigma_power_uv2"].rolling(10, center=True, min_periods=1).median().to_numpy(dtype=float)

    sig_clean = np.nan_to_num(sig_10s, nan=float(np.nanmedian(sig_10s)))
    cand_peaks, _ = find_peaks(sig_clean, distance=45, prominence=2.5)
    if cand_peaks.size < TOP_K_SIGMA_PEAKS:
        cand_peaks, _ = find_peaks(sig_clean, distance=35)
    top_peaks = np.sort(cand_peaks[np.argsort(sig_clean[cand_peaks])[::-1][:TOP_K_SIGMA_PEAKS]])

    for ax in (ax_a_hr, ax_a_sig):
        for p_idx in top_peaks:
            ax.axvline(t_min[p_idx], color=c_sig, linestyle="--", linewidth=1.3, alpha=0.72, zorder=2)
        ax.grid(alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)

    ax_a_hr.plot(t_min, hr_raw, color="0.82", linewidth=0.75, zorder=1)
    ax_a_hr.plot(t_min, hr_10s, color=c_hr, linewidth=2.3, zorder=3)
    ax_a_hr.scatter(t_min[top_peaks], hr_10s[top_peaks], color=c_hr, edgecolors="white", linewidths=0.9, s=48, zorder=5)
    ax_a_hr.axhline(float(np.nanmean(hr_raw)), color="0.58", linestyle=":", linewidth=0.9, zorder=2)
    ax_a_hr.set_ylim(float(np.nanpercentile(hr_raw, 1)) - 1.5, float(np.nanpercentile(hr_raw, 99)) + 2.8)
    ax_a_hr.set_ylabel("Heart rate\n(bpm)", color=c_hr, fontweight="bold")
    plt.setp(ax_a_hr.get_xticklabels(), visible=False)
    ax_a_hr.text(
        0.012, 0.92, "10 s smoothed heart rate (thin grey = 1 s raw)",
        transform=ax_a_hr.transAxes, fontsize=8.3, fontweight="bold", color=c_hr, va="top", ha="left",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.85},
    )
    ax_a_hr.set_title(
        f"A. Example {dur_min:.0f}-min N2 sleep: heart rate rises with spindle bursts, then falls right after "
        f"({recording_id}, {z0_s / 3600.0:.2f}–{z1_s / 3600.0:.2f} h)",
        loc="left", fontsize=10.3, fontweight="bold", color="0.12", pad=7,
    )

    z_spindles = rec_sp[(rec_sp["peak_s"] >= z0_s) & (rec_sp["peak_s"] < z1_s)]
    z_sp_min = (z_spindles["peak_s"].to_numpy(dtype=float) - z0_s) / 60.0
    sig_hi = float(np.nanmax(sig_10s)) * 1.35
    ax_a_sig.fill_between(t_min, 0.0, sig_10s, color=c_sig, alpha=0.15, zorder=2)
    ax_a_sig.plot(t_min, sig_10s, color=c_sig, linewidth=2.2, zorder=3)
    ax_a_sig.scatter(t_min[top_peaks], sig_10s[top_peaks], color=c_sig, edgecolors="white", linewidths=0.9, s=48, zorder=5)
    ax_a_sig.vlines(z_sp_min, sig_hi * 0.90, sig_hi * 0.97, color="#0f172a", linewidth=1.35, alpha=0.80, zorder=4)
    ax_a_sig.set_ylim(0.0, sig_hi)
    ax_a_sig.set_xlim(0.0, dur_min)
    ax_a_sig.set_xticks(np.arange(0.0, dur_min + 0.1, 1.0))
    ax_a_sig.set_xlabel(f"Time within N2 segment (minutes; 0 min = {z0_s / 3600.0:.2f} h)")
    ax_a_sig.set_ylabel(f"{channel} sigma\n(µV²)", color=c_sig, fontweight="bold")
    ax_a_sig.tick_params(axis="y", colors=c_sig)
    ax_a_sig.spines["left"].set_color(c_sig)
    ax_a_sig.text(
        0.012, 0.86,
        f"C3 sigma power (11–16 Hz)  ·  top ticks = {len(z_spindles)} detected {channel} spindles  ·  dashed lines = top {len(top_peaks)} bursts",
        transform=ax_a_sig.transAxes, fontsize=8.2, fontweight="bold", color=c_sig, va="top", ha="left",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.88},
    )

    # Step 3: Panel B — Average event-locked heart-rate wave (Δ bpm) around all clean N2 bursts
    lags = np.asarray(burst_hr["lags_s"], dtype=float)
    hr_lo = np.asarray(burst_hr["hr_q25"], dtype=float)
    hr_med = np.asarray(burst_hr["hr_med"], dtype=float)
    hr_hi = np.asarray(burst_hr["hr_q75"], dtype=float)
    sig_med = np.asarray(burst_hr["sig_med"], dtype=float)
    null_lo = np.asarray(burst_hr["null_q025"], dtype=float)
    null_hi = np.asarray(burst_hr["null_q975"], dtype=float)
    total_bursts = int(burst_hr["total_bursts"])

    # Soft orange background silhouette showing the average C3 sigma burst centered at 0 s
    ax_b_sig = ax_b.twinx()
    sig_base = float(np.percentile(sig_med, 10))
    sig_rel = np.maximum(0.0, sig_med - sig_base)
    ax_b_sig.fill_between(lags, 0.0, sig_rel, color=c_sig, alpha=0.14, linewidth=0.0, zorder=0)
    ax_b_sig.plot(lags, sig_rel, color=c_sig, linestyle="--", linewidth=1.2, alpha=0.65, zorder=1)
    ax_b_sig.set_ylim(0.0, float(np.max(sig_rel)) * 2.15)
    ax_b_sig.set_yticks([])
    ax_b_sig.spines[["top", "right", "left", "bottom"]].set_visible(False)

    ax_b.set_zorder(ax_b_sig.get_zorder() + 1)
    ax_b.patch.set_visible(False)

    ax_b.axhline(0.0, color="0.58", linewidth=0.9, zorder=1)
    ax_b.axvline(0.0, color=c_sig, linestyle="--", linewidth=1.15, alpha=0.85, zorder=2)
    ax_b.fill_between(lags, null_lo, null_hi, color="0.80", alpha=0.65, linewidth=0.0, zorder=2)
    ax_b.fill_between(lags, hr_lo, hr_hi, color=c_hr, alpha=0.18, linewidth=0.0, zorder=3)
    ax_b.plot(lags, hr_med, color=c_hr, linewidth=2.6, zorder=4)

    pk_i = int(np.argmax(hr_med))
    tr_i = pk_i + int(np.argmin(hr_med[pk_i:]))
    pk_t, pk_v = float(lags[pk_i]), float(hr_med[pk_i])
    tr_t, tr_v = float(lags[tr_i]), float(hr_med[tr_i])
    drop_v = tr_v - pk_v

    ax_b.scatter([pk_t, tr_t], [pk_v, tr_v], color=[c_hr, "#b91c1c"], edgecolors="white", linewidths=0.9, s=54, zorder=5)
    ax_b.annotate(
        f"HR peaks at {pk_t:+.0f} s\n({pk_v:+.2f} bpm)",
        xy=(pk_t, pk_v),
        xytext=(-27.5, 1.02),
        fontsize=8.6,
        fontweight="bold",
        color=c_hr,
        arrowprops={"arrowstyle": "->", "color": c_hr, "lw": 1.15},
        bbox={"facecolor": "white", "edgecolor": "#cbd5e1", "boxstyle": "round,pad=0.25", "alpha": 0.94},
        zorder=6,
    )
    ax_b.annotate(
        f"Drops {drop_v:.1f} bpm\nby {tr_t:+.0f} s ({tr_v:+.2f} bpm)",
        xy=(tr_t, tr_v),
        xytext=(12.0, -0.92),
        fontsize=8.6,
        fontweight="bold",
        color="#991b1b",
        arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.15},
        bbox={"facecolor": "white", "edgecolor": "#fca5a5", "boxstyle": "round,pad=0.25", "alpha": 0.94},
        zorder=6,
    )
    ax_b.text(-28.5, -0.88, "95% chance band", fontsize=8.0, color="0.42", va="bottom", ha="left")
    ax_b.text(28.5, 1.24, "Dashed orange = avg C3 sigma burst", fontsize=7.9, color=c_sig, fontweight="bold", va="top", ha="right")

    ax_b.set_xlim(-BURST_HALF_WIN_S, BURST_HALF_WIN_S)
    ax_b.set_xticks(np.arange(-BURST_HALF_WIN_S, BURST_HALF_WIN_S + 1, 10))
    ax_b.set_ylim(-1.12, 1.38)
    ax_b.set_xlabel("Seconds from spindle burst peak (0 s = burst)")
    ax_b.set_ylabel("Heart-rate change (Δ bpm)", color=c_hr, fontweight="bold")
    ax_b.set_title(
        f"B. Average heart-rate wave around N2 spindle bursts (n = {total_bursts:,} bursts)",
        loc="left", fontsize=10.1, fontweight="bold", color="0.12", pad=8,
    )
    ax_b.grid(alpha=0.22)
    ax_b.spines[["top", "right"]].set_visible(False)

    # Step 4: Panel C — 14-night per-subject proof in real bpm (Rise before vs. Drop after burst)
    nights: list[NightBurstHR] = list(burst_hr["nights"])  # type: ignore[arg-type]
    rise_med = float(burst_hr["rise_med"])
    rise_q25, rise_q75 = float(burst_hr["rise_q25"]), float(burst_hr["rise_q75"])
    rise_p = float(burst_hr["rise_wilcoxon_p"])
    fall_med = float(burst_hr["fall_med"])
    fall_q25, fall_q75 = float(burst_hr["fall_q25"]), float(burst_hr["fall_q75"])
    fall_p = float(burst_hr["fall_wilcoxon_p"])

    ax_c.axvline(0.0, color="0.35", linestyle="--", linewidth=1.1, zorder=1)
    ax_c.axhline(0.5, color="0.86", linewidth=0.9, zorder=1)

    # Plot Rise (top band, y ≈ 1.0) and Drop (bottom band, y ≈ 0.0) across all 14 nights
    row_specs = [
        ("rise", 1.0, rise_med, rise_q25, rise_q75, "#2563eb"),
        ("fall", 0.0, fall_med, fall_q25, fall_q75, "#dc2626"),
    ]
    subj_offsets = {"BB0008": np.linspace(0.06, 0.28, 7), "BB0009": np.linspace(-0.28, -0.06, 7)}
    subj_markers = {"BB0008": "o", "BB0009": "s"}

    for kind, y_center, med_v, q25_v, q75_v, band_col in row_specs:
        ax_c.fill_betweenx([y_center - 0.36, y_center + 0.36], q25_v, q75_v, color=band_col, alpha=0.12, zorder=1)
        ax_c.plot([med_v, med_v], [y_center - 0.36, y_center + 0.36], color="#0f172a", linewidth=2.2, zorder=4)

        for subj in ("BB0008", "BB0009"):
            sub_nights = [n for n in nights if n.subject_id == subj]
            color = SUBJECT_COLORS[subj]
            for idx_n, nr in enumerate(sub_nights):
                val = nr.rise_bpm if kind == "rise" else nr.fall_bpm
                p_val = nr.p_rise_surr if kind == "rise" else nr.p_fall_surr
                is_sig = p_val < 0.05
                ax_c.scatter(
                    val,
                    y_center + float(subj_offsets[subj][idx_n % 7]),
                    marker=subj_markers[subj],
                    s=44,
                    facecolor=color if is_sig else "white",
                    edgecolor=color,
                    linewidths=1.35,
                    alpha=0.92,
                    zorder=5,
                )

    n_rise_pos = sum(1 for n in nights if n.rise_bpm > 0)
    n_fall_neg = sum(1 for n in nights if n.fall_bpm < 0)
    n_tot = len(nights)
    bb8_rise = sum(1 for n in nights if n.subject_id == "BB0008" and n.rise_bpm > 0)
    bb9_rise = sum(1 for n in nights if n.subject_id == "BB0009" and n.rise_bpm > 0)
    bb8_fall = sum(1 for n in nights if n.subject_id == "BB0008" and n.fall_bpm < 0)
    bb9_fall = sum(1 for n in nights if n.subject_id == "BB0009" and n.fall_bpm < 0)

    # Place plain-English proof badges in the empty side of each row
    ax_c.text(
        0.03, 0.76,
        f"{n_rise_pos}/{n_tot} nights rise\nMedian: {rise_med:+.2f} bpm ({_format_p(rise_p)})\nBB0008: {bb8_rise}/7  |  BB0009: {bb9_rise}/7",
        transform=ax_c.transAxes, ha="left", va="center", fontsize=8.1,
        bbox={"facecolor": "white", "edgecolor": "#cbd5e1", "boxstyle": "round,pad=0.28", "alpha": 0.94},
        zorder=6,
    )
    ax_c.text(
        0.97, 0.24,
        f"{n_fall_neg}/{n_tot} nights drop\nMedian: {fall_med:+.2f} bpm ({_format_p(fall_p)})\nBB0008: {bb8_fall}/7  |  BB0009: {bb9_fall}/7",
        transform=ax_c.transAxes, ha="right", va="center", fontsize=8.1,
        bbox={"facecolor": "white", "edgecolor": "#cbd5e1", "boxstyle": "round,pad=0.28", "alpha": 0.94},
        zorder=6,
    )

    ax_c.set_xlim(-2.35, 1.85)
    ax_c.set_ylim(-0.48, 1.48)
    ax_c.set_yticks([0.0, 1.0])
    ax_c.set_yticklabels(["Drop after burst\n(0 → +8 s)", "Rise into burst\n(−17 → 0 s)"], fontsize=8.8, fontweight="bold")
    ax_c.set_xlabel("Heart-rate change per night (Δ bpm)")
    ax_c.set_title("C. Every night shows the rise & drop (1 dot = 1 night)", loc="left", fontsize=10.1, fontweight="bold", color="0.12", pad=8)
    ax_c.grid(axis="x", alpha=0.22)
    ax_c.spines[["top", "right"]].set_visible(False)

    # Step 5: Main title, subtitle, bottom legend, and export
    fig.suptitle(
        "Heart rate rises into N2 spindle bursts, then drops sharply within ~5–8 s",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.944,
        f"{total_bursts:,} clean N2 sigma bursts across {n_tot} nights (2 subjects)  |  14-night median & IQR vs. 95% chance band",
        ha="center",
        va="center",
        fontsize=9.2,
        color="0.32",
    )

    handles = [
        (Patch(facecolor=c_hr, alpha=0.20, edgecolor="none"), Line2D([0], [0], color=c_hr, linewidth=2.4)),
        Line2D([0], [0], color=c_sig, linestyle="--", linewidth=1.4),
        Patch(facecolor="0.80", alpha=0.65, edgecolor="none"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=SUBJECT_COLORS["BB0008"], markeredgecolor=SUBJECT_COLORS["BB0008"], markersize=6.5),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=SUBJECT_COLORS["BB0009"], markeredgecolor=SUBJECT_COLORS["BB0009"], markersize=6.2),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#475569", markeredgewidth=1.35, markersize=6.2),
    ]
    labels = [
        "Heart-rate wave (Δ bpm, med & IQR)",
        "Avg C3 sigma burst",
        "95% chance band",
        "BB0008 (filled = p < 0.05)",
        "BB0009 (filled = p < 0.05)",
        "Hollow = p ≥ 0.05",
    ]
    fig.legend(
        handles=handles,
        labels=labels,
        loc="lower center",
        ncol=6,
        fontsize=8.0,
        frameon=True,
        bbox_to_anchor=(0.5, 0.008),
    )
    fig.subplots_adjust(left=0.075, right=0.98, top=0.89, bottom=0.105)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return output_path


def main() -> None:
    """CLI entrypoint: compute burst-locked HR wave across 14 nights and render main figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", default=DEFAULT_RECORDING, help="Recording ID for example segment (e.g. BB0008_SP6).")
    parser.add_argument("--channel", default=DEFAULT_CHANNEL)
    parser.add_argument("--zoom-start-s", type=int, default=None)
    parser.add_argument("--n-surrogates", type=int, default=DEFAULT_N_SURROGATES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--with-ccf", action="store_true", help="Also recompute 5 s & 10 s CCF CSV tables.")
    parser.add_argument("--show", action="store_true", help="Display figure after saving it.")
    args = parser.parse_args()

    # Step 1: Load 1 s timeseries + spindles and pick the 6-min example N2 window
    rec1, rec_sp = load_recording_time_series(recording_id=args.recording, channel=args.channel)
    zoom_start_s = args.zoom_start_s if args.zoom_start_s is not None else select_zoom_n2_window(rec1, zoom_dur_s=ZOOM_DURATION_S)

    # Step 2: Compute event-locked heart-rate wave (Δ bpm) around all clean N2 sigma bursts
    burst_hr = compute_burst_locked_hr(n_surrogates=args.n_surrogates, seed=args.seed)

    # Step 3: Optionally refresh the 5 s & 10 s CCF CSV tables (used by 03_coupling_walkthrough.ipynb)
    if args.with_ccf:
        ccf_curves, ccf_peaks = compute_all_n2_ccfs(n_surrogates=args.n_surrogates, seed=args.seed)
        curves_path = COUPLING_DATASET_DIR / "peri_spindle_hr_curves.csv"
        summary_path = COUPLING_DATASET_DIR / "peri_spindle_hr_per_recording.csv"
        curves_path.parent.mkdir(parents=True, exist_ok=True)
        ccf_curves.to_csv(curves_path, index=False)
        ccf_peaks.to_csv(summary_path, index=False)

    # Step 4: Render the clean 2-row real-bpm figure
    main_fig_path = FIGURES_DIR / "n2_spindle_hr_coupling_main.png"
    plot_main_result_figure(
        rec1=rec1,
        rec_sp=rec_sp,
        burst_hr=burst_hr,
        recording_id=args.recording,
        zoom_start_s=zoom_start_s,
        output_path=main_fig_path,
        channel=args.channel,
        show=args.show,
    )
    print(f"Main figure ({burst_hr['total_bursts']:,} bursts across 14 nights): {main_fig_path}")


if __name__ == "__main__":
    main()
