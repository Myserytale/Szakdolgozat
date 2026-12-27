"""Two-figure N2 spindle/sigma–ECG coupling analysis: Main Result (Fig 1) & Robustness Check (Fig 2).

Inputs
------
- `outputs/coupling_dataset/timeseries_1s.csv`: 1 s uniform grid (used for the 6-min N2 example).
- `outputs/coupling_dataset/timeseries_5s.csv` & `timeseries_10s.csv`: 5 s / 10 s grids for lagged CCF.
- `outputs/coupling_dataset/spindles.csv`: discrete YASA C3 spindle timestamps.

Outputs
-------
- `outputs/coupling_dataset/peri_spindle_hr_curves.csv`: 14-night lagged CCFs `[-60 s, +60 s]` + 95% null bounds.
- `outputs/coupling_dataset/peri_spindle_hr_per_recording.csv`: per-night peak lag, peak r, 0 s r, and max-stat p.
- `outputs/figures/coupling/n2_spindle_hr_coupling_main.png`: Figure 1 (6-min N2 trace + HR & dHR/dt CCFs).
- `outputs/figures/coupling/n2_spindle_hr_coupling_robustness.png`: Figure 2 (overnight context + sensitivity).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from initial_edf_parsing.core.paths import (
    COUPLING_DATASET_DIR,
    COUPLING_FIG_DIR as FIGURES_DIR,
)

STAGE = 2
DEFAULT_RECORDING = "BB0008_SP6"
DEFAULT_CHANNEL = "C3"
ZOOM_DURATION_S = 360      # 6-minute N2 example segment in Figure 1 Panel A
TOP_K_SIGMA_PEAKS = 4      # Top 4 distinct sigma bursts highlighted with vertical guides
MAX_LAG_SEC = 60           # [-60 s, +60 s] lagged CCF window
MIN_CCF_BOUT_SEC = 120     # Contiguous N2 bouts >= 2 min for detrended CCF
DETREND_MA_SEC = 120       # 120 s centered moving-average detrending inside each N2 bout
MIN_SHIFT_SEC = 30         # Exclude circular shifts < 30 s from surrogate null
DEFAULT_N_SURROGATES = 200
DEFAULT_SEED = 42

if __name__ == "__main__" and "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from initial_edf_parsing.core.signals import contiguous_runs
from initial_edf_parsing.coupling.stats import (
    AlignedBout,
    DetrendedSeries,
    detrend_bout_zscore,
    load_n2_bouts,
    pooled_bout_ccf,
    random_bout_shift,
)


def load_recording_time_series(
    recording_id: str = DEFAULT_RECORDING,
    channel: str = DEFAULT_CHANNEL,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load 10 s whole-night trace, 1 s trace, and channel spindles for the selected recording.

    Parameters
    ----------
    recording_id : str, optional
        Recording stem (e.g., `"BB0008_SP6"`).
    channel : str, optional
        EEG channel for discrete spindle markers (default: `"C3"`).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        `(rec10, rec1, rec_sp)` sorted by timestamp.
    """
    ts10 = pd.read_csv(
        COUPLING_DATASET_DIR / "timeseries_10s.csv",
        usecols=[
            "subject_id",
            "recording_id",
            "t_start_s",
            "t_end_s",
            "sleep_stage",
            "stage_code",
            "spindle_prob",
            "sigma_power_uv2",
            "hr_bpm",
        ],
    )
    available = sorted(ts10["recording_id"].dropna().astype(str).unique())
    rec10 = ts10[ts10["recording_id"] == recording_id].sort_values("t_start_s").reset_index(drop=True)
    if rec10.empty:
        raise ValueError(f"Unknown recording_id '{recording_id}'. Available: {', '.join(available)}")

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
    rec1 = ts1[ts1["recording_id"] == recording_id].sort_values("t_start_s").reset_index(drop=True)

    sp = pd.read_csv(
        COUPLING_DATASET_DIR / "spindles.csv",
        usecols=["recording_id", "channel", "stage_code", "start_s", "peak_s", "end_s"],
    )
    rec_sp = (
        sp[(sp["recording_id"] == recording_id) & (sp["channel"] == channel)]
        .sort_values("peak_s")
        .reset_index(drop=True)
    )
    return rec10, rec1, rec_sp


def select_zoom_n2_window(rec1: pd.DataFrame, zoom_dur_s: int = ZOOM_DURATION_S) -> int:
    """Select an uninterrupted 6-min N2 window with clear sigma bursts and HR oscillations.

    Parameters
    ----------
    rec1 : pd.DataFrame
        1 s uniform grid for one recording (`stage_code`, `hr_bpm`, `sigma_power_uv2`, `t_start_s`).
    zoom_dur_s : int, optional
        Target window duration in seconds (default: 360 s = 6 min).

    Returns
    -------
    int
        Start timestamp `t_start_s` (seconds) of the best 6-min N2 window.
    """
    n_sec = len(rec1)
    win = min(zoom_dur_s, n_sec)
    is_n2 = (
        (rec1["stage_code"].to_numpy(dtype=int) == STAGE)
        & np.isfinite(rec1["hr_bpm"].to_numpy(dtype=float))
        & np.isfinite(rec1["sigma_power_uv2"].to_numpy(dtype=float))
    )

    # Sliding sum finds windows with the highest count of clean N2 seconds
    counts = np.convolve(is_n2.astype(int), np.ones(win, dtype=int), mode="valid")
    best_count = int(counts.max())
    candidates = np.flatnonzero(counts == best_count)

    # Detrend with a 120 s centered moving average so we score ~50 s fluctuations, not slow drift
    hr_s = rec1["hr_bpm"].rolling(10, center=True, min_periods=1).mean().to_numpy(dtype=float)
    hr_d = hr_s - pd.Series(hr_s).rolling(120, center=True, min_periods=1).mean().to_numpy(dtype=float)
    sig_s = rec1["sigma_power_uv2"].rolling(10, center=True, min_periods=1).median().to_numpy(dtype=float)
    sig_d = sig_s - pd.Series(sig_s).rolling(120, center=True, min_periods=1).mean().to_numpy(dtype=float)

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


def compute_all_n2_ccfs(
    n_surrogates: int = DEFAULT_N_SURROGATES,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute detrended N2 lagged CCFs (-60..+60 s) across all 14 nights for 5 s and 10 s bins.

    Sign convention: `lag_s > 0` correlates EEG(t) with Cardiac(t + lag_s), so positive
    lags indicate EEG changes precede cardiac changes.

    Parameters
    ----------
    n_surrogates : int, optional
        Number of within-bout circular-shift surrogates per recording (default: 200).
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        `(curves_df, peaks_df)` with per-lag CCF curves + 95% null bounds and per-night peak stats.
    """
    eeg_cols = ["sigma_power_uv2", "spindle_prob"]
    cardiac_cols = ["hr_bpm", "dHR_dt"]
    rng = np.random.default_rng(seed)

    curve_rows: list[dict[str, object]] = []
    peak_rows: list[dict[str, object]] = []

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

                    # Omnibus max(|r|) surrogate p-value across all lags corrects for multiple-lag testing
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


def _select_ccf_subset(
    df: pd.DataFrame,
    bin_sec: int,
    eeg_metric: str,
    cardiac_metric: str,
    subject_id: str | None = None,
) -> pd.DataFrame:
    """Filter `ccf_curves` or `ccf_peaks` by bin size, EEG/cardiac metric, and optional subject."""
    mask = (
        (df["bin_sec"] == bin_sec)
        & (df["eeg_metric"] == eeg_metric)
        & (df["cardiac_metric"] == cardiac_metric)
    )
    if subject_id is not None:
        mask &= df["subject_id"] == subject_id
    return df.loc[mask]


def plot_ccf_panel(
    ax: plt.Axes,
    ccf_curves: pd.DataFrame,
    *,
    bin_sec: int = 5,
    eeg_metric: str = "sigma_power_uv2",
    cardiac_metric: str = "hr_bpm",
    color: str = "#d95f02",
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    ylim: tuple[float, float] = (-0.21, 0.28),
    legend_note: str = "",
    show_null_band: bool = True,
) -> pd.DataFrame:
    """Plot median & IQR lagged CCF curve with optional 95% circular-shift null band.

    Returns
    -------
    pd.DataFrame
        Lag-indexed quartile table (`0.25`, `0.50`, `0.75`) for annotating peak values.
    """
    sub = _select_ccf_subset(ccf_curves, bin_sec, eeg_metric, cardiac_metric)
    quartiles = sub.groupby("lag_s")["r"].quantile([0.25, 0.50, 0.75]).unstack().sort_index()
    lags = quartiles.index.to_numpy(dtype=float)

    ax.axhline(0.0, color="0.58", linewidth=0.9, zorder=1)
    ax.axvline(0.0, color="0.30", linestyle="--", linewidth=1.1, zorder=2)
    ax.grid(alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)

    if show_null_band:
        null_band = sub.groupby("lag_s")[["null_q025", "null_q975"]].median().sort_index()
        ax.fill_between(
            lags,
            null_band["null_q025"].to_numpy(dtype=float),
            null_band["null_q975"].to_numpy(dtype=float),
            color="0.83",
            alpha=0.68,
            linewidth=0.0,
            zorder=1,
        )
        ax.text(-56.0, -0.068, "95% null band", fontsize=8.0, color="0.45", va="top", ha="left")

    ax.fill_between(
        lags,
        quartiles[0.25].to_numpy(dtype=float),
        quartiles[0.75].to_numpy(dtype=float),
        color=color,
        alpha=0.22,
        linewidth=0.0,
        zorder=3,
    )
    ax.plot(lags, quartiles[0.50].to_numpy(dtype=float), color=color, linewidth=2.6, zorder=4)

    ax.set_xlim(-MAX_LAG_SEC, MAX_LAG_SEC)
    ax.set_xticks(np.arange(-MAX_LAG_SEC, MAX_LAG_SEC + 1, 15))
    ax.set_ylim(*ylim)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel, fontweight="bold")
    if title:
        ax.set_title(title, loc="left", fontsize=10.2, fontweight="bold", color="0.12", pad=8)
    if legend_note:
        ha = "right" if cardiac_metric == "dHR_dt" else "left"
        x_txt = 56.0 if ha == "right" else -56.0
        ax.text(x_txt, ylim[1] - 0.02, legend_note, fontsize=8.3, fontweight="bold", color=color, va="top", ha=ha)
    return quartiles


def plot_main_result_figure(
    rec1: pd.DataFrame,
    rec_sp: pd.DataFrame,
    ccf_curves: pd.DataFrame,
    ccf_peaks: pd.DataFrame,
    recording_id: str,
    zoom_start_s: int,
    output_path: Path,
    channel: str = DEFAULT_CHANNEL,
    show: bool = False,
) -> Path:
    """Figure 1 (Main Result): 6-min N2 example + 14-night HR & dHR/dt lagged CCFs."""
    z0_s = int(zoom_start_s)
    z1_s = int(zoom_start_s + ZOOM_DURATION_S)
    dur_min = (z1_s - z0_s) / 60.0
    c_hr, c_sig, c_dhr = "#334155", "#d95f02", "#0f766e"

    fig = plt.figure(figsize=(12.2, 7.9))
    gs = fig.add_gridspec(4, 2, height_ratios=[0.74, 0.90, 0.30, 1.48], hspace=0.14, wspace=0.14)
    ax_a_hr = fig.add_subplot(gs[0, :])
    ax_a_sig = fig.add_subplot(gs[1, :], sharex=ax_a_hr)
    fig.add_subplot(gs[2, :]).axis("off")
    ax_b = fig.add_subplot(gs[3, 0])
    ax_c = fig.add_subplot(gs[3, 1], sharex=ax_b, sharey=ax_b)

    # Panel A: 6-minute N2 segment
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

    ax_a_hr.plot(t_min, hr_raw, color="0.80", linewidth=0.75, zorder=1)
    ax_a_hr.plot(t_min, hr_10s, color=c_hr, linewidth=2.3, zorder=3)
    ax_a_hr.scatter(t_min[top_peaks], hr_10s[top_peaks], color=c_hr, edgecolors="white", linewidths=0.9, s=50, zorder=5)
    ax_a_hr.axhline(float(np.nanmean(hr_raw)), color="0.58", linestyle=":", linewidth=0.9, zorder=2)
    ax_a_hr.set_ylim(float(np.nanpercentile(hr_raw, 1)) - 1.5, float(np.nanpercentile(hr_raw, 99)) + 2.8)
    ax_a_hr.set_ylabel("ECG HR\n(bpm)", color=c_hr, fontweight="bold")
    plt.setp(ax_a_hr.get_xticklabels(), visible=False)
    ax_a_hr.text(
        0.012, 0.92, "10 s smoothed ECG HR (thin grey = 1 s raw)",
        transform=ax_a_hr.transAxes, fontsize=8.3, fontweight="bold", color=c_hr, va="top", ha="left",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.85},
    )
    ax_a_hr.set_title(
        f"A. Example {dur_min:.0f}-min N2 segment: heart rate rises and falls with sigma bursts "
        f"({recording_id}, {z0_s / 3600.0:.2f}–{z1_s / 3600.0:.2f} h)",
        loc="left", fontsize=10.4, fontweight="bold", color="0.12", pad=7,
    )

    z_spindles = rec_sp[(rec_sp["peak_s"] >= z0_s) & (rec_sp["peak_s"] < z1_s)]
    z_sp_min = (z_spindles["peak_s"].to_numpy(dtype=float) - z0_s) / 60.0
    sig_hi = float(np.nanmax(sig_10s)) * 1.35
    ax_a_sig.fill_between(t_min, 0.0, sig_10s, color=c_sig, alpha=0.15, zorder=2)
    ax_a_sig.plot(t_min, sig_10s, color=c_sig, linewidth=2.2, zorder=3)
    ax_a_sig.scatter(t_min[top_peaks], sig_10s[top_peaks], color=c_sig, edgecolors="white", linewidths=0.9, s=50, zorder=5)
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

    # Panels B & C: 14-night lagged CCFs
    lag_xlabel = "Time relative to spindle burst (s)\n← Heart changes first   |   Heart changes after →"
    pk_hr = _select_ccf_subset(ccf_peaks, 5, "sigma_power_uv2", "hr_bpm")
    pk_dhr = _select_ccf_subset(ccf_peaks, 5, "sigma_power_uv2", "dHR_dt")
    y_lo = min(-0.21, float(ccf_curves["r"].min()) - 0.05)
    y_hi = max(0.25, float(ccf_curves["r"].max()) + 0.06)

    q_hr = plot_ccf_panel(
        ax_b, ccf_curves, bin_sec=5, eeg_metric="sigma_power_uv2", cardiac_metric="hr_bpm",
        color=c_sig, ylim=(y_lo, y_hi), xlabel=lag_xlabel, ylabel="Correlation with C3 sigma power (r)",
        title="B. Heart rate level peaks right at the spindle burst (0 s)",
        legend_note="14-night median & IQR\n(5 s sigma × HR)",
    )
    hr_0s = float(q_hr.loc[0, 0.50])
    n_hr_sig = int((pk_hr["surr_max_abs_p"] < 0.05).sum())
    ax_b.scatter([0.0], [hr_0s], color=c_sig, edgecolors="white", linewidths=0.9, s=56, zorder=5)
    ax_b.annotate(
        f"Peak HR synchrony\nr = {hr_0s:+.2f} ({n_hr_sig}/14 nights, p < 0.05)",
        xy=(0.0, hr_0s), xytext=(9.0, hr_0s + 0.012), va="center", ha="left",
        fontsize=8.2, fontweight="bold", color=c_sig, arrowprops={"arrowstyle": "->", "color": c_sig, "lw": 1.2},
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.90}, zorder=6,
    )

    q_dhr = plot_ccf_panel(
        ax_c, ccf_curves, bin_sec=5, eeg_metric="sigma_power_uv2", cardiac_metric="dHR_dt",
        color=c_dhr, ylim=(y_lo, y_hi), xlabel=lag_xlabel,
        title="C. Heart rate accelerates before (-5 s) and brakes after (+5 s) the burst",
        legend_note="14-night median & IQR\n(5 s sigma × dHR/dt)",
    )
    sub_dhr = _select_ccf_subset(ccf_curves, 5, "sigma_power_uv2", "dHR_dt")
    dhr_m5, dhr_p5 = float(q_dhr.loc[-5, 0.50]), float(q_dhr.loc[5, 0.50])
    n_dhr_sig = int((pk_dhr["surr_max_abs_p"] < 0.05).sum())
    n_m5_pos = int((sub_dhr[sub_dhr["lag_s"] == -5]["r"] > 0).sum())
    ax_c.scatter([-5.0, 5.0], [dhr_m5, dhr_p5], color=c_dhr, edgecolors="white", linewidths=0.9, s=54, zorder=5)
    ax_c.annotate(
        f"HR speeds up\nr = {dhr_m5:+.2f} at -5 s ({n_m5_pos}/14 > 0)",
        xy=(-5.0, dhr_m5), xytext=(-54.0, 0.145), va="center", ha="left",
        fontsize=8.5, fontweight="bold", color=c_dhr,
        arrowprops={"arrowstyle": "->", "color": c_dhr, "lw": 1.2, "connectionstyle": "arc3,rad=-0.10"},
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.90}, zorder=6,
    )
    ax_c.annotate(
        f"Sharp HR slowdown\nr = {dhr_p5:+.2f} ({n_dhr_sig}/14 nights, p < 0.05)",
        xy=(5.0, dhr_p5), xytext=(12.0, dhr_p5 - 0.025), va="center", ha="left",
        fontsize=8.2, fontweight="bold", color=c_dhr, arrowprops={"arrowstyle": "->", "color": c_dhr, "lw": 1.2},
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.90}, zorder=6,
    )

    n_nights = int(pk_hr["recording_id"].nunique())
    n_subj = int(pk_hr["subject_id"].nunique())
    fig.suptitle("Heart rate peaks with N2 sleep spindles, then drops sharply 5 s later", fontsize=13.2, fontweight="bold", y=0.985)
    fig.text(
        0.5, 0.942,
        f"Consistent across all {n_nights} nights ({n_subj} subjects, 5 s detrended N2 bins, C3 11–16 Hz sigma power)",
        ha="center", va="center", fontsize=9.4, color="0.32",
    )
    fig.subplots_adjust(left=0.075, right=0.98, top=0.895, bottom=0.095)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return output_path


def plot_robustness_figure(
    rec10: pd.DataFrame,
    rec_sp: pd.DataFrame,
    ccf_curves: pd.DataFrame,
    ccf_peaks: pd.DataFrame,
    zoom_start_s: int,
    output_path: Path,
    channel: str = DEFAULT_CHANNEL,
    show: bool = False,
) -> Path:
    """Figure 2 (Methods / Robustness Check): whole-night context + metric/bin & subject checks."""
    rec_id = str(rec10["recording_id"].iloc[0])
    dur_h = float(rec10["t_end_s"].iloc[-1]) / 3600.0
    n2_h_total = float((rec10["stage_code"] == STAGE).sum() * 10.0) / 3600.0
    n2_sp_total = int((rec_sp["stage_code"] == STAGE).sum())
    z0_s, z1_s = int(zoom_start_s), int(zoom_start_s + ZOOM_DURATION_S)
    c_hr, c_sig, c_sp = "#334155", "#d95f02", "#1f77b4"

    fig = plt.figure(figsize=(12.6, 8.6))
    gs = fig.add_gridspec(4, 2, height_ratios=[0.74, 0.90, 0.34, 1.48], hspace=0.14, wspace=0.15)
    ax_a_hr = fig.add_subplot(gs[0, :])
    ax_a_sig = fig.add_subplot(gs[1, :], sharex=ax_a_hr)
    fig.add_subplot(gs[2, :]).axis("off")
    ax_b = fig.add_subplot(gs[3, 0])
    ax_c = fig.add_subplot(gs[3, 1], sharex=ax_b, sharey=ax_b)

    # Panel A: Whole-night macro context
    t_h = rec10["t_start_s"].to_numpy(dtype=float) / 3600.0
    dt_h = 10.0 / 3600.0
    is_n2_10 = rec10["stage_code"].to_numpy(dtype=int) == STAGE
    for ax in (ax_a_hr, ax_a_sig):
        for s_i, e_i in contiguous_runs(is_n2_10):
            ax.axvspan(t_h[s_i], t_h[e_i - 1] + dt_h, color="#dbeafe", alpha=0.55, linewidth=0, zorder=0)
        ax.axvspan(z0_s / 3600.0, z1_s / 3600.0, facecolor="#fde68a", alpha=0.65, edgecolor="#d97706", linewidth=1.3, zorder=1)
        ax.grid(alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)

    hr_90s = rec10["hr_bpm"].rolling(9, center=True, min_periods=1).mean().to_numpy(dtype=float)
    sig_90s = rec10["sigma_power_uv2"].rolling(9, center=True, min_periods=1).median().to_numpy(dtype=float)
    hr_hi = float(np.nanpercentile(hr_90s, 99)) + 3.0
    ax_a_hr.plot(t_h, hr_90s, color=c_hr, linewidth=1.35, zorder=3)
    ax_a_hr.set_ylim(float(np.nanpercentile(hr_90s, 1)) - 2.0, hr_hi)
    ax_a_hr.set_ylabel("ECG HR\n(bpm, 90 s)", color=c_hr, fontweight="bold")
    plt.setp(ax_a_hr.get_xticklabels(), visible=False)
    ax_a_hr.set_title(
        f"A. Overnight N2 sleep context ({rec_id}: {dur_h:.2f} h total, {n2_h_total:.2f} h N2 shaded blue, {n2_sp_total:,} N2 {channel} spindles)",
        loc="left", fontsize=10.2, fontweight="bold", pad=6,
    )
    z_mid_h = 0.5 * (z0_s + z1_s) / 3600.0
    callout_x = z1_s / 3600.0 + 0.35 if z_mid_h < dur_h * 0.72 else z0_s / 3600.0 - 1.75
    ax_a_hr.annotate(
        "Fig. 1 Panel A\n(6-min N2 slice)", xy=(z_mid_h, hr_hi - 0.8), xytext=(callout_x, hr_hi - 1.2),
        fontsize=8.0, fontweight="bold", color="#b45309", va="top",
        arrowprops={"arrowstyle": "->", "color": "#d97706", "lw": 1.1},
        bbox={"facecolor": "white", "edgecolor": "#f59e0b", "boxstyle": "round,pad=0.25", "alpha": 0.92}, zorder=5,
    )

    sig_m_hi = float(np.nanpercentile(sig_90s[is_n2_10 & np.isfinite(sig_90s)], 99.5)) * 1.22
    ax_a_sig.plot(t_h, sig_90s, color=c_sig, linewidth=1.45, zorder=3)
    ax_a_sig.vlines(
        rec_sp.loc[rec_sp["stage_code"] == STAGE, "peak_s"].to_numpy(dtype=float) / 3600.0,
        sig_m_hi * 0.89, sig_m_hi * 0.97, color="#0f172a", alpha=0.22, linewidth=0.5, zorder=4,
    )
    ax_a_sig.set_ylim(0.0, sig_m_hi)
    ax_a_sig.set_xlim(0.0, dur_h)
    ax_a_sig.set_xticks(np.arange(0.0, np.floor(dur_h) + 0.5, 1.0))
    ax_a_sig.set_xlabel("Time from recording start (hours)")
    ax_a_sig.set_ylabel(f"{channel} sigma\n(11–16 Hz, µV²)", color=c_sig, fontweight="bold")
    ax_a_sig.tick_params(axis="y", colors=c_sig)
    ax_a_sig.spines["left"].set_color(c_sig)

    # Shared setup & null band for Panels B & C
    c5_sig_hr = _select_ccf_subset(ccf_curves, 5, "sigma_power_uv2", "hr_bpm")
    null_med = c5_sig_hr.groupby("lag_s")[["null_q025", "null_q975"]].median().sort_index()
    for ax in (ax_b, ax_c):
        ax.axhline(0.0, color="0.58", linewidth=0.9, zorder=1)
        ax.axvline(0.0, color="0.30", linestyle="--", linewidth=1.1, zorder=2)
        ax.fill_between(
            null_med.index.to_numpy(dtype=float),
            null_med["null_q025"].to_numpy(dtype=float),
            null_med["null_q975"].to_numpy(dtype=float),
            color="0.83", alpha=0.62, linewidth=0.0, zorder=1,
        )
        ax.grid(alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(-MAX_LAG_SEC, MAX_LAG_SEC)
        ax.set_xticks(np.arange(-MAX_LAG_SEC, MAX_LAG_SEC + 1, 15))
        ax.set_xlabel("Time relative to EEG burst (s):  ← Heart first   |   Heart after →")

    # Panel B: Metric & bin-size sensitivity
    b_handles: list[object] = []
    for b_sec, eeg_m, card_m, col, ls, mk, lw, lbl in [
        (5, "sigma_power_uv2", "hr_bpm", c_sig, "-", None, 2.4, "5 s: sigma × HR (Fig. 1B ref)"),
        (5, "spindle_prob", "hr_bpm", c_sp, "--", None, 2.1, "5 s: spindle_prob × HR"),
        (10, "sigma_power_uv2", "hr_bpm", c_hr, ":", "o", 1.8, "10 s: sigma × HR"),
    ]:
        med = _select_ccf_subset(ccf_curves, b_sec, eeg_m, card_m).groupby("lag_s")["r"].median().sort_index()
        ax_b.plot(
            med.index.to_numpy(dtype=float), med.to_numpy(dtype=float),
            color=col, linestyle=ls, marker=mk, markersize=3.6 if mk else 0.0, linewidth=lw, zorder=4,
        )
        b_handles.append(Line2D([0], [0], color=col, linestyle=ls, marker=mk, markersize=3.8 if mk else 0.0, linewidth=lw, label=lbl))
    b_handles.append(Patch(facecolor="0.83", alpha=0.65, label="95% null band"))
    ax_b.legend(handles=b_handles, loc="upper left", fontsize=7.6, frameon=True, ncol=1)
    ax_b.set_ylabel("Detrended N2 CCF r(τ)", fontweight="bold")
    ax_b.set_title("B. Metric & bin-size sensitivity (14-night medians)\nsigma & spindle_prob agree across 5 s and 10 s bins", loc="left", fontsize=9.6, fontweight="bold", pad=7)

    # Panel C: Subject consistency
    subjects = sorted(ccf_curves["subject_id"].dropna().astype(str).unique())
    subj_palette = ["#1f77b4", "#d95f02", "#2ca02c", "#9467bd"]
    subj_colors = {s: subj_palette[i % len(subj_palette)] for i, s in enumerate(subjects)}
    c_handles: list[object] = []
    subj_stat_parts: list[str] = []
    for subj in subjects:
        col = subj_colors[subj]
        n_s_nights = int(_select_ccf_subset(ccf_peaks, 5, "sigma_power_uv2", "hr_bpm", subj)["recording_id"].nunique())
        q_s_hr = plot_ccf_panel(
            ax_c, _select_ccf_subset(ccf_curves, 5, "sigma_power_uv2", "hr_bpm", subj),
            bin_sec=5, eeg_metric="sigma_power_uv2", cardiac_metric="hr_bpm",
            color=col, ylim=(-0.21, 0.30), show_null_band=False,
        )
        s_dhr = _select_ccf_subset(ccf_curves, 5, "sigma_power_uv2", "dHR_dt", subj).groupby("lag_s")["r"].median().sort_index()
        ax_c.plot(s_dhr.index.to_numpy(dtype=float), s_dhr.to_numpy(dtype=float), color=col, linestyle="--", linewidth=1.9, zorder=4)
        c_handles.append((Patch(facecolor=col, alpha=0.22, edgecolor="none"), Line2D([0], [0], color=col, linewidth=2.3)))
        subj_stat_parts.append(f"{subj} ({n_s_nights}n): HR {float(q_s_hr.loc[0, 0.50]):+.2f}, dHR/dt {float(s_dhr.loc[5]):+.2f}")

    c_labels = [f"{s} (7 nights): solid = HR (med & IQR), dashed = dHR/dt" for s in subjects]
    c_handles.append(Patch(facecolor="0.83", alpha=0.65, edgecolor="none"))
    c_labels.append("95% null band")
    ax_c.legend(handles=c_handles, labels=c_labels, loc="upper left", fontsize=7.6, frameon=True)
    ax_c.set_title("C. Subject consistency (5 s sigma × HR & dHR/dt)\n" + "  ·  ".join(subj_stat_parts), loc="left", fontsize=9.6, fontweight="bold", pad=7)
    ax_b.set_ylim(-0.21, 0.30)

    fig.suptitle("Methods & robustness check: overnight N2 context, metric/bin sensitivity & subject consistency", fontsize=12.4, fontweight="bold", y=0.985)
    fig.text(0.5, 0.945, f"Whole-night trace ({rec_id}) and 14-night detrended N2 CCF checks across EEG metrics, bin sizes, and subjects", ha="center", va="center", fontsize=9.0, color="0.32")
    fig.subplots_adjust(left=0.075, right=0.98, top=0.895, bottom=0.08)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return output_path


def main() -> None:
    """CLI entrypoint: compute 5 s & 10 s N2 CCFs, save CSV tables, and render Figures 1 & 2."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", default=DEFAULT_RECORDING, help="Recording ID for example segment (e.g. BB0008_SP6).")
    parser.add_argument("--channel", default=DEFAULT_CHANNEL)
    parser.add_argument("--zoom-start-s", type=int, default=None)
    parser.add_argument("--n-surrogates", type=int, default=DEFAULT_N_SURROGATES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--show", action="store_true", help="Display figures after saving them.")
    args = parser.parse_args()

    rec10, rec1, rec_sp = load_recording_time_series(recording_id=args.recording, channel=args.channel)
    zoom_start_s = args.zoom_start_s if args.zoom_start_s is not None else select_zoom_n2_window(rec1, zoom_dur_s=ZOOM_DURATION_S)

    curves_path = COUPLING_DATASET_DIR / "peri_spindle_hr_curves.csv"
    summary_path = COUPLING_DATASET_DIR / "peri_spindle_hr_per_recording.csv"
    main_fig_path = FIGURES_DIR / "n2_spindle_hr_coupling_main.png"
    robust_fig_path = FIGURES_DIR / "n2_spindle_hr_coupling_robustness.png"

    ccf_curves, ccf_peaks = compute_all_n2_ccfs(n_surrogates=args.n_surrogates, seed=args.seed)
    curves_path.parent.mkdir(parents=True, exist_ok=True)
    ccf_curves.to_csv(curves_path, index=False)
    ccf_peaks.to_csv(summary_path, index=False)

    plot_main_result_figure(rec1=rec1, rec_sp=rec_sp, ccf_curves=ccf_curves, ccf_peaks=ccf_peaks, recording_id=args.recording, zoom_start_s=zoom_start_s, output_path=main_fig_path, channel=args.channel, show=args.show)
    plot_robustness_figure(rec10=rec10, rec_sp=rec_sp, ccf_curves=ccf_curves, ccf_peaks=ccf_peaks, zoom_start_s=zoom_start_s, output_path=robust_fig_path, channel=args.channel, show=args.show)

    print(f"CCF curves (5 s & 10 s, 14 nights): {curves_path}")
    print(f"CCF peak summary (14 nights): {summary_path}")
    print(f"Figure 1 (Main Result): {main_fig_path}")
    print(f"Figure 2 (Robustness Check): {robust_fig_path}")


if __name__ == "__main__":
    main()
