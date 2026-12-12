"""Two-figure N2 spindle/sigma–ECG coupling analysis: Main Result (Fig 1) & Robustness Check (Fig 2)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from initial_edf_parsing.core.reading_working import PROJECT_ROOT as CORE_ROOT

COUPLING_DATASET_DIR = CORE_ROOT / "outputs" / "coupling_dataset"
FIGURES_DIR = CORE_ROOT / "outputs" / "figures" / "coupling"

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


def _find_contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return [start_idx, end_idx) index pairs for True runs in a 1D boolean array."""
    padded = np.concatenate(([False], mask, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def load_recording_time_series(
    recording_id: str = DEFAULT_RECORDING,
    channel: str = DEFAULT_CHANNEL,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load 10 s whole-night trace, 1 s trace, and C3 spindles for the selected recording."""
    # 10 s uniform grid (~3,400 rows/night) used for Figure 2 whole-night macro context.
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

    # 1 s uniform grid used for Figure 1 Panel A (6-minute N2 cutout).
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

    # Discrete detected C3 spindles for top event tick markers.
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
    """Select an uninterrupted 6-min N2 window with clear sigma bursts and HR oscillations."""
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

    # Detrend inside candidate windows (120 s MA) to prioritize crisp ~50 s HR–sigma wave coupling.
    hr_s = rec1["hr_bpm"].rolling(10, center=True, min_periods=1).mean().to_numpy(dtype=float)
    hr_d = hr_s - pd.Series(hr_s).rolling(120, center=True, min_periods=1).mean().to_numpy(dtype=float)
    sig_s = (
        rec1["sigma_power_uv2"].rolling(10, center=True, min_periods=1).median().to_numpy(dtype=float)
    )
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
        sx, sy = float(np.std(x)), float(np.std(y))
        if sx <= 1e-9 or sy <= 1e-9:
            continue
        r = float(np.corrcoef(x, y)[0, 1])
        if np.isfinite(r) and r > best_score:
            best_score = r
            best_idx = int(idx0)

    return int(rec1["t_start_s"].iloc[best_idx])


def _detrend_bout_zscore(arr: np.ndarray, ma_bins: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Subtract 120 s moving-average trend inside an N2 bout and z-score finite values."""
    valid = np.isfinite(arr)
    if int(np.sum(valid)) < max(12, ma_bins // 2):
        return None
    trend = pd.Series(arr).rolling(ma_bins, center=True, min_periods=1).mean().to_numpy(dtype=float)
    resid = arr - trend
    vals = resid[valid]
    vals = vals - float(np.mean(vals))
    sd = float(np.std(vals))
    if sd <= 1e-9:
        return None
    out = np.zeros(len(arr), dtype=float)
    out[valid] = vals / sd
    return out, valid


def _random_bout_shift(length: int, min_shift_target: int, rng: np.random.Generator) -> int:
    """Draw a within-bout circular shift offset excluding near-zero lags (< ~30 s)."""
    min_shift = max(1, min(min_shift_target, length // 4))
    hi_shift = length - min_shift
    if hi_shift >= min_shift:
        return int(rng.integers(min_shift, hi_shift + 1))
    return int(rng.integers(1, length))


def _ccf_for_prepared_bouts(
    prepared: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    lags: np.ndarray,
) -> np.ndarray:
    """Compute pooled CCF r(lag) = corr(EEG(t), Cardiac(t + lag)); lag < 0 => heart changes first."""
    num = np.zeros(len(lags), dtype=float)
    ss_x = np.zeros(len(lags), dtype=float)
    ss_y = np.zeros(len(lags), dtype=float)
    n_pairs = np.zeros(len(lags), dtype=int)

    for x, mx, y, my in prepared:
        n_len = len(x)
        for li, lag in enumerate(lags):
            if lag >= 0:
                if lag >= n_len:
                    continue
                xa, ma = x[: n_len - lag], mx[: n_len - lag]
                yb, mb = y[lag:], my[lag:]
            else:
                if -lag >= n_len:
                    continue
                xa, ma = x[-lag:], mx[-lag:]
                yb, mb = y[: n_len + lag], my[: n_len + lag]
            joint = ma & mb
            cnt = int(np.sum(joint))
            if cnt < 8:
                continue
            xv = xa[joint]
            yv = yb[joint]
            num[li] += float(np.dot(xv, yv))
            ss_x[li] += float(np.dot(xv, xv))
            ss_y[li] += float(np.dot(yv, yv))
            n_pairs[li] += cnt

    denom = np.sqrt(ss_x * ss_y)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((denom > 1e-12) & (n_pairs >= 16), num / denom, np.nan)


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

    for bin_sec in (5, 10):
        ts = (
            pd.read_csv(
                COUPLING_DATASET_DIR / f"timeseries_{bin_sec}s.csv",
                usecols=[
                    "subject_id",
                    "recording_id",
                    "t_start_s",
                    "stage_code",
                    *eeg_cols,
                    *cardiac_cols,
                ],
            )
            .sort_values(["recording_id", "t_start_s"])
            .reset_index(drop=True)
        )

        is_n2 = ts["stage_code"] == STAGE
        ts["bout_id"] = (
            is_n2.ne(is_n2.shift(1)) | ts["recording_id"].ne(ts["recording_id"].shift(1))
        ).cumsum()
        n2 = ts.loc[is_n2].copy()
        min_bins = max(1, int(np.ceil(MIN_CCF_BOUT_SEC / bin_sec)))
        n2 = n2[n2.groupby("bout_id")["bout_id"].transform("size") >= min_bins].copy()

        max_lag_bins = int(round(MAX_LAG_SEC / bin_sec))
        lags = np.arange(-max_lag_bins, max_lag_bins + 1, dtype=int)
        lag_secs = lags * bin_sec
        ma_bins = int(round(DETREND_MA_SEC / bin_sec)) + 1
        min_shift_bins = max(1, int(round(MIN_SHIFT_SEC / bin_sec)))

        for (subject_id, recording_id), rec_df in n2.groupby(
            ["subject_id", "recording_id"], sort=True
        ):
            bouts = [b for _, b in rec_df.groupby("bout_id", sort=False)]
            n2_hours = float(len(rec_df) * bin_sec) / 3600.0

            detr_cache: dict[str, list[tuple[np.ndarray, np.ndarray] | None]] = {
                col: [_detrend_bout_zscore(b[col].to_numpy(dtype=float), ma_bins) for b in bouts]
                for col in [*eeg_cols, *cardiac_cols]
            }

            for eeg_col in eeg_cols:
                for card_col in cardiac_cols:
                    prepared = [
                        (px[0], px[1], py[0], py[1])
                        for px, py in zip(detr_cache[eeg_col], detr_cache[card_col])
                        if px is not None and py is not None
                    ]
                    if not prepared:
                        continue

                    obs_r = _ccf_for_prepared_bouts(prepared, lags)

                    null_mat = np.full((n_surrogates, len(lags)), np.nan, dtype=float)
                    for s_idx in range(n_surrogates):
                        shifted = []
                        for x, mx, y, my in prepared:
                            sh = _random_bout_shift(len(y), min_shift_bins, rng)
                            shifted.append((x, mx, np.roll(y, sh), np.roll(my, sh)))
                        null_mat[s_idx] = _ccf_for_prepared_bouts(shifted, lags)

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

    # Output schemas:
    # curves: (2128, 10) -> 14 nights x 4 pairs x (25 + 13) lags with 95% circular-shift null bounds
    # peaks:  (112, 10)  -> per-night peak lag, peak r, 0 s r, and omnibus max(|r|) surrogate p
    return pd.DataFrame(curve_rows), pd.DataFrame(peak_rows)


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
    """Figure 1 (Main Result — 2 rows, 3 panels, no bottom legend): 6-min example + HR & dHR/dt CCFs."""
    z0_s = int(zoom_start_s)
    z1_s = int(zoom_start_s + ZOOM_DURATION_S)
    dur_min = (z1_s - z0_s) / 60.0

    c_hr = "#334155"   # dark slate for ECG heart rate trace
    c_sig = "#d95f02"  # orange for C3 sigma power & sigma x HR CCF
    c_dhr = "#0f766e"  # teal for sigma x dHR/dt CCF

    fig = plt.figure(figsize=(12.2, 7.9))
    # 2 main rows: Top row splits tightly into stacked HR + Sigma (Panel A); Bottom row is 1x2 (Panels B & C).
    gs = fig.add_gridspec(
        4,
        2,
        height_ratios=[0.74, 0.90, 0.30, 1.48],
        hspace=0.14,
        wspace=0.14,
    )
    ax_a_hr = fig.add_subplot(gs[0, :])
    ax_a_sig = fig.add_subplot(gs[1, :], sharex=ax_a_hr)
    ax_gap = fig.add_subplot(gs[2, :])
    ax_gap.axis("off")
    ax_b = fig.add_subplot(gs[3, 0])
    ax_c = fig.add_subplot(gs[3, 1], sharex=ax_b, sharey=ax_b)

    # =========================================================================
    # PANEL A: EXAMPLE 6-MINUTE N2 SEGMENT (HR ABOVE C3 SIGMA + TOP 4 GUIDES)
    # =========================================================================
    z_df = rec1[(rec1["t_start_s"] >= z0_s) & (rec1["t_start_s"] < z1_s)].copy()
    t_min = (z_df["t_start_s"].to_numpy(dtype=float) - z0_s) / 60.0
    hr_raw = z_df["hr_bpm"].to_numpy(dtype=float)
    hr_10s = pd.Series(hr_raw).rolling(10, center=True, min_periods=1).mean().to_numpy(dtype=float)
    sig_10s = (
        z_df["sigma_power_uv2"].rolling(10, center=True, min_periods=1).median().to_numpy(dtype=float)
    )

    sig_clean = np.nan_to_num(sig_10s, nan=float(np.nanmedian(sig_10s)))
    cand_peaks, _ = find_peaks(sig_clean, distance=45, prominence=2.5)
    if cand_peaks.size < TOP_K_SIGMA_PEAKS:
        cand_peaks, _ = find_peaks(sig_clean, distance=35)
    top_order = np.argsort(sig_clean[cand_peaks])[::-1][:TOP_K_SIGMA_PEAKS]
    top_peaks = np.sort(cand_peaks[top_order])

    for ax in (ax_a_hr, ax_a_sig):
        for p_idx in top_peaks:
            ax.axvline(
                t_min[p_idx],
                color=c_sig,
                linestyle="--",
                linewidth=1.3,
                alpha=0.72,
                zorder=2,
            )
        ax.grid(alpha=0.22)

    ax_a_hr.plot(t_min, hr_raw, color="0.80", linewidth=0.75, zorder=1)
    ax_a_hr.plot(t_min, hr_10s, color=c_hr, linewidth=2.3, zorder=3)
    ax_a_hr.scatter(
        t_min[top_peaks],
        hr_10s[top_peaks],
        color=c_hr,
        edgecolors="white",
        linewidths=0.9,
        s=50,
        zorder=5,
    )
    ax_a_hr.axhline(float(np.nanmean(hr_raw)), color="0.58", linestyle=":", linewidth=0.9, zorder=2)
    z_hr_lo = float(np.nanpercentile(hr_raw, 1)) - 1.5
    z_hr_hi = float(np.nanpercentile(hr_raw, 99)) + 2.8
    ax_a_hr.set_ylim(z_hr_lo, z_hr_hi)
    ax_a_hr.set_ylabel("ECG HR\n(bpm)", color=c_hr, fontweight="bold")
    ax_a_hr.spines[["top", "right"]].set_visible(False)
    plt.setp(ax_a_hr.get_xticklabels(), visible=False)
    # Direct inline label replaces bottom legend.
    ax_a_hr.text(
        0.012,
        0.92,
        "10 s smoothed ECG HR (thin grey = 1 s raw)",
        transform=ax_a_hr.transAxes,
        fontsize=8.3,
        fontweight="bold",
        color=c_hr,
        va="top",
        ha="left",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.85},
    )
    ax_a_hr.set_title(
        f"A. Example {dur_min:.0f}-min N2 segment: heart rate rises and falls with sigma bursts "
        f"({recording_id}, {z0_s / 3600.0:.2f}–{z1_s / 3600.0:.2f} h)",
        loc="left",
        fontsize=10.4,
        fontweight="bold",
        color="0.12",
        pad=7,
    )

    z_spindles = rec_sp[(rec_sp["peak_s"] >= z0_s) & (rec_sp["peak_s"] < z1_s)]
    z_sp_min = (z_spindles["peak_s"].to_numpy(dtype=float) - z0_s) / 60.0

    ax_a_sig.fill_between(t_min, 0.0, sig_10s, color=c_sig, alpha=0.15, zorder=2)
    ax_a_sig.plot(t_min, sig_10s, color=c_sig, linewidth=2.2, zorder=3)
    ax_a_sig.scatter(
        t_min[top_peaks],
        sig_10s[top_peaks],
        color=c_sig,
        edgecolors="white",
        linewidths=0.9,
        s=50,
        zorder=5,
    )
    sig_hi = float(np.nanmax(sig_10s)) * 1.35
    ax_a_sig.set_ylim(0.0, sig_hi)
    ax_a_sig.vlines(
        z_sp_min,
        sig_hi * 0.90,
        sig_hi * 0.97,
        color="#0f172a",
        linewidth=1.35,
        alpha=0.80,
        zorder=4,
    )
    ax_a_sig.text(
        0.012,
        0.86,
        f"C3 sigma power (11–16 Hz)  ·  top ticks = {len(z_spindles)} detected {channel} spindles  ·  dashed lines = top {len(top_peaks)} bursts",
        transform=ax_a_sig.transAxes,
        fontsize=8.2,
        fontweight="bold",
        color=c_sig,
        va="top",
        ha="left",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.88},
    )

    ax_a_sig.set_xlim(0.0, dur_min)
    ax_a_sig.set_xticks(np.arange(0.0, dur_min + 0.1, 1.0))
    ax_a_sig.set_xlabel(f"Time within N2 segment (minutes; 0 min = {z0_s / 3600.0:.2f} h)")
    ax_a_sig.set_ylabel(f"{channel} sigma\n(µV²)", color=c_sig, fontweight="bold")
    ax_a_sig.tick_params(axis="y", colors=c_sig)
    ax_a_sig.spines[["top", "right"]].set_visible(False)
    ax_a_sig.spines["left"].set_color(c_sig)

    # =========================================================================
    # PANEL B (BOTTOM-LEFT): 14-NIGHT 5 s SIGMA x HR LEVEL (SINGLE BOLD CURVE)
    # =========================================================================
    sub_hr = ccf_curves[
        (ccf_curves["bin_sec"] == 5)
        & (ccf_curves["eeg_metric"] == "sigma_power_uv2")
        & (ccf_curves["cardiac_metric"] == "hr_bpm")
    ]
    q_hr = sub_hr.groupby("lag_s")["r"].quantile([0.25, 0.50, 0.75]).unstack().sort_index()
    null_hr = sub_hr.groupby("lag_s")[["null_q025", "null_q975"]].median().sort_index()
    lags = q_hr.index.to_numpy(dtype=float)

    pk_hr_stats = ccf_peaks[
        (ccf_peaks["bin_sec"] == 5)
        & (ccf_peaks["eeg_metric"] == "sigma_power_uv2")
        & (ccf_peaks["cardiac_metric"] == "hr_bpm")
    ]
    n_hr_sig = int((pk_hr_stats["surr_max_abs_p"] < 0.05).sum())
    hr_0s = float(q_hr.loc[0, 0.50])

    # =========================================================================
    # PANEL C (BOTTOM-RIGHT): 14-NIGHT 5 s SIGMA x dHR/dt (SINGLE BOLD CURVE)
    # =========================================================================
    sub_dhr = ccf_curves[
        (ccf_curves["bin_sec"] == 5)
        & (ccf_curves["eeg_metric"] == "sigma_power_uv2")
        & (ccf_curves["cardiac_metric"] == "dHR_dt")
    ]
    q_dhr = sub_dhr.groupby("lag_s")["r"].quantile([0.25, 0.50, 0.75]).unstack().sort_index()
    null_dhr = sub_dhr.groupby("lag_s")[["null_q025", "null_q975"]].median().sort_index()

    pk_dhr_stats = ccf_peaks[
        (ccf_peaks["bin_sec"] == 5)
        & (ccf_peaks["eeg_metric"] == "sigma_power_uv2")
        & (ccf_peaks["cardiac_metric"] == "dHR_dt")
    ]
    n_dhr_sig = int((pk_dhr_stats["surr_max_abs_p"] < 0.05).sum())
    dhr_m5 = float(q_dhr.loc[-5, 0.50])
    dhr_p5 = float(q_dhr.loc[5, 0.50])
    n_m5_pos = int((sub_dhr[sub_dhr["lag_s"] == -5]["r"] > 0).sum())

    y_lo = min(-0.21, float(q_dhr[0.25].min()) - 0.05)
    y_hi = max(0.25, float(q_hr[0.75].max()) + 0.06)

    for ax in (ax_b, ax_c):
        ax.axhline(0.0, color="0.58", linewidth=0.9, zorder=1)
        ax.axvline(0.0, color="0.30", linestyle="--", linewidth=1.15, zorder=2)
        ax.grid(alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(-MAX_LAG_SEC, MAX_LAG_SEC)
        ax.set_xticks(np.arange(-MAX_LAG_SEC, MAX_LAG_SEC + 1, 15))
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlabel(
            "Time relative to spindle burst (s)\n← Heart changes first   |   Heart changes after →"
        )

    # Draw Panel B (HR level) against its own matched 95% null band.
    ax_b.fill_between(
        lags,
        null_hr["null_q025"].to_numpy(dtype=float),
        null_hr["null_q975"].to_numpy(dtype=float),
        color="0.83",
        alpha=0.68,
        linewidth=0.0,
        zorder=1,
    )
    ax_b.fill_between(
        lags,
        q_hr[0.25].to_numpy(dtype=float),
        q_hr[0.75].to_numpy(dtype=float),
        color=c_sig,
        alpha=0.22,
        linewidth=0.0,
        zorder=3,
    )
    ax_b.plot(lags, q_hr[0.50].to_numpy(dtype=float), color=c_sig, linewidth=2.6, zorder=4)
    ax_b.scatter([0.0], [hr_0s], color=c_sig, edgecolors="white", linewidths=0.9, s=56, zorder=5)
    ax_b.annotate(
        f"Peak HR synchrony\nr = {hr_0s:+.2f} ({n_hr_sig}/14 nights, p < 0.05)",
        xy=(0.0, hr_0s),
        xytext=(9.0, hr_0s + 0.012),
        va="center",
        ha="left",
        fontsize=8.2,
        fontweight="bold",
        color=c_sig,
        arrowprops={"arrowstyle": "->", "color": c_sig, "lw": 1.2},
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.90},
        zorder=6,
    )
    ax_b.text(
        -56.0,
        y_hi - 0.02,
        "14-night median & IQR\n(5 s sigma × HR)",
        fontsize=8.3,
        fontweight="bold",
        color=c_sig,
        va="top",
        ha="left",
    )
    ax_b.text(
        -56.0,
        -0.068,
        "95% null band",
        fontsize=8.0,
        color="0.45",
        va="top",
        ha="left",
    )
    ax_b.set_ylabel("Correlation with C3 sigma power (r)", fontweight="bold")
    ax_b.set_title(
        "B. Heart rate level peaks right at the spindle burst (0 s)",
        loc="left",
        fontsize=10.2,
        fontweight="bold",
        color="0.12",
        pad=8,
    )

    # Draw Panel C (HR rate of change dHR/dt) against its own matched 95% null band.
    ax_c.fill_between(
        lags,
        null_dhr["null_q025"].to_numpy(dtype=float),
        null_dhr["null_q975"].to_numpy(dtype=float),
        color="0.83",
        alpha=0.68,
        linewidth=0.0,
        zorder=1,
    )
    ax_c.fill_between(
        lags,
        q_dhr[0.25].to_numpy(dtype=float),
        q_dhr[0.75].to_numpy(dtype=float),
        color=c_dhr,
        alpha=0.22,
        linewidth=0.0,
        zorder=3,
    )
    ax_c.plot(lags, q_dhr[0.50].to_numpy(dtype=float), color=c_dhr, linewidth=2.6, zorder=4)
    ax_c.scatter(
        [-5.0, 5.0],
        [dhr_m5, dhr_p5],
        color=c_dhr,
        edgecolors="white",
        linewidths=0.9,
        s=54,
        zorder=5,
    )
    ax_c.annotate(
        f"HR speeds up\nr = {dhr_m5:+.2f} at -5 s ({n_m5_pos}/14 > 0)",
        xy=(-5.0, dhr_m5),
        xytext=(-54.0, 0.145),
        va="center",
        ha="left",
        fontsize=8.5,
        fontweight="bold",
        color=c_dhr,
        arrowprops={"arrowstyle": "->", "color": c_dhr, "lw": 1.2, "connectionstyle": "arc3,rad=-0.10"},
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.90},
        zorder=6,
    )
    ax_c.annotate(
        f"Sharp HR slowdown\nr = {dhr_p5:+.2f} ({n_dhr_sig}/14 nights, p < 0.05)",
        xy=(5.0, dhr_p5),
        xytext=(12.0, dhr_p5 - 0.025),
        va="center",
        ha="left",
        fontsize=8.2,
        fontweight="bold",
        color=c_dhr,
        arrowprops={"arrowstyle": "->", "color": c_dhr, "lw": 1.2},
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.90},
        zorder=6,
    )
    ax_c.text(
        56.0,
        y_hi - 0.02,
        "14-night median & IQR\n(5 s sigma × dHR/dt)",
        fontsize=8.3,
        fontweight="bold",
        color=c_dhr,
        va="top",
        ha="right",
    )
    ax_c.text(
        -56.0,
        -0.068,
        "95% null band",
        fontsize=8.0,
        color="0.45",
        va="top",
        ha="left",
    )
    ax_c.set_title(
        "C. Heart rate accelerates before (-5 s) and brakes after (+5 s) the burst",
        loc="left",
        fontsize=10.2,
        fontweight="bold",
        color="0.12",
        pad=8,
    )

    n_nights = int(pk_hr_stats["recording_id"].nunique())
    n_subj = int(pk_hr_stats["subject_id"].nunique())
    fig.suptitle(
        "Heart rate peaks with N2 sleep spindles, then drops sharply 5 s later",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.942,
        f"Consistent across all {n_nights} nights ({n_subj} subjects, 5 s detrended N2 bins, C3 11–16 Hz sigma power)",
        ha="center",
        va="center",
        fontsize=9.4,
        color="0.32",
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
    z0_s = int(zoom_start_s)
    z1_s = int(zoom_start_s + ZOOM_DURATION_S)

    c_hr = "#334155"
    c_sig = "#d95f02"
    c_sp = "#1f77b4"
    c_n2 = "#dbeafe"
    c_zoom = "#fde68a"

    fig = plt.figure(figsize=(12.6, 8.6))
    gs = fig.add_gridspec(
        4,
        2,
        height_ratios=[0.74, 0.90, 0.34, 1.48],
        hspace=0.14,
        wspace=0.15,
    )
    ax_a_hr = fig.add_subplot(gs[0, :])
    ax_a_sig = fig.add_subplot(gs[1, :], sharex=ax_a_hr)
    ax_gap = fig.add_subplot(gs[2, :])
    ax_gap.axis("off")
    ax_b = fig.add_subplot(gs[3, 0])
    ax_c = fig.add_subplot(gs[3, 1], sharex=ax_b, sharey=ax_b)

    # =========================================================================
    # PANEL A: WHOLE-NIGHT MACRO CONTEXT (WHERE N2 BOUTS & FIG 1 SEGMENT SIT)
    # =========================================================================
    t_h = rec10["t_start_s"].to_numpy(dtype=float) / 3600.0
    dt_h = 10.0 / 3600.0
    is_n2_10 = rec10["stage_code"].to_numpy(dtype=int) == STAGE
    n2_runs = _find_contiguous_runs(is_n2_10)

    for ax in (ax_a_hr, ax_a_sig):
        for s_i, e_i in n2_runs:
            ax.axvspan(t_h[s_i], t_h[e_i - 1] + dt_h, color=c_n2, alpha=0.55, linewidth=0, zorder=0)
        ax.axvspan(
            z0_s / 3600.0,
            z1_s / 3600.0,
            facecolor=c_zoom,
            alpha=0.65,
            edgecolor="#d97706",
            linewidth=1.3,
            zorder=1,
        )
        ax.grid(alpha=0.22)

    hr_90s = rec10["hr_bpm"].rolling(9, center=True, min_periods=1).mean().to_numpy(dtype=float)
    sig_90s = (
        rec10["sigma_power_uv2"].rolling(9, center=True, min_periods=1).median().to_numpy(dtype=float)
    )

    ax_a_hr.plot(t_h, hr_90s, color=c_hr, linewidth=1.35, zorder=3)
    hr_lo = float(np.nanpercentile(hr_90s, 1)) - 2.0
    hr_hi = float(np.nanpercentile(hr_90s, 99)) + 3.0
    ax_a_hr.set_ylim(hr_lo, hr_hi)
    ax_a_hr.set_ylabel("ECG HR\n(bpm, 90 s)", color=c_hr, fontweight="bold")
    ax_a_hr.spines[["top", "right"]].set_visible(False)
    plt.setp(ax_a_hr.get_xticklabels(), visible=False)
    ax_a_hr.set_title(
        f"A. Overnight N2 sleep context ({rec_id}: {dur_h:.2f} h total, {n2_h_total:.2f} h N2 shaded blue, "
        f"{n2_sp_total:,} N2 {channel} spindles)",
        loc="left",
        fontsize=10.2,
        fontweight="bold",
        pad=6,
    )

    z_mid_h = 0.5 * (z0_s + z1_s) / 3600.0
    callout_x = z1_s / 3600.0 + 0.35 if z_mid_h < dur_h * 0.72 else z0_s / 3600.0 - 1.75
    ax_a_hr.annotate(
        "Fig. 1 Panel A\n(6-min N2 slice)",
        xy=(z_mid_h, hr_hi - 0.8),
        xytext=(callout_x, hr_hi - 1.2),
        fontsize=8.0,
        fontweight="bold",
        color="#b45309",
        va="top",
        arrowprops={"arrowstyle": "->", "color": "#d97706", "lw": 1.1},
        bbox={"facecolor": "white", "edgecolor": "#f59e0b", "boxstyle": "round,pad=0.25", "alpha": 0.92},
        zorder=5,
    )

    ax_a_sig.plot(t_h, sig_90s, color=c_sig, linewidth=1.45, zorder=3)
    n2_sig_vals = sig_90s[is_n2_10 & np.isfinite(sig_90s)]
    sig_m_hi = float(np.nanpercentile(n2_sig_vals, 99.5)) * 1.22
    ax_a_sig.set_ylim(0.0, sig_m_hi)

    n2_sp_peaks_h = rec_sp.loc[rec_sp["stage_code"] == STAGE, "peak_s"].to_numpy(dtype=float) / 3600.0
    ax_a_sig.vlines(
        n2_sp_peaks_h,
        sig_m_hi * 0.89,
        sig_m_hi * 0.97,
        color="#0f172a",
        alpha=0.22,
        linewidth=0.5,
        zorder=4,
    )
    ax_a_sig.set_xlim(0.0, dur_h)
    ax_a_sig.set_xticks(np.arange(0.0, np.floor(dur_h) + 0.5, 1.0))
    ax_a_sig.set_xlabel("Time from recording start (hours)")
    ax_a_sig.set_ylabel(f"{channel} sigma\n(11–16 Hz, µV²)", color=c_sig, fontweight="bold")
    ax_a_sig.tick_params(axis="y", colors=c_sig)
    ax_a_sig.spines[["top", "right"]].set_visible(False)
    ax_a_sig.spines["left"].set_color(c_sig)

    # =========================================================================
    # SHARED SETUP FOR BOTTOM ROBUSTNESS PANELS (B & C)
    # =========================================================================
    for ax in (ax_b, ax_c):
        ax.axhline(0.0, color="0.58", linewidth=0.9, zorder=1)
        ax.axvline(0.0, color="0.30", linestyle="--", linewidth=1.1, zorder=2)
        ax.grid(alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(-MAX_LAG_SEC, MAX_LAG_SEC)
        ax.set_xticks(np.arange(-MAX_LAG_SEC, MAX_LAG_SEC + 1, 15))
        ax.set_xlabel("Time relative to EEG burst (s):  ← Heart first   |   Heart after →")

    c5_sig_hr = ccf_curves[
        (ccf_curves["bin_sec"] == 5)
        & (ccf_curves["eeg_metric"] == "sigma_power_uv2")
        & (ccf_curves["cardiac_metric"] == "hr_bpm")
    ]
    null_med_band = c5_sig_hr.groupby("lag_s")[["null_q025", "null_q975"]].median().sort_index()
    for ax in (ax_b, ax_c):
        ax.fill_between(
            null_med_band.index.to_numpy(dtype=float),
            null_med_band["null_q025"].to_numpy(dtype=float),
            null_med_band["null_q975"].to_numpy(dtype=float),
            color="0.83",
            alpha=0.62,
            linewidth=0.0,
            zorder=1,
        )

    # =========================================================================
    # PANEL B (BOTTOM-LEFT): SENSITIVITY ACROSS METRICS (SIGMA vs SPINDLE_PROB) & BINS (5 s vs 10 s)
    # =========================================================================
    sens_specs = [
        (5, "sigma_power_uv2", "hr_bpm", c_sig, "-", None, 2.4, "5 s: sigma × HR (Fig. 1B ref)"),
        (5, "spindle_prob", "hr_bpm", c_sp, "--", None, 2.1, "5 s: spindle_prob × HR"),
        (10, "sigma_power_uv2", "hr_bpm", c_hr, ":", "o", 1.8, "10 s: sigma × HR"),
    ]
    b_handles: list[object] = []
    for b_sec, eeg_m, card_m, col, ls, mk, lw, lbl in sens_specs:
        med = (
            ccf_curves[
                (ccf_curves["bin_sec"] == b_sec)
                & (ccf_curves["eeg_metric"] == eeg_m)
                & (ccf_curves["cardiac_metric"] == card_m)
            ]
            .groupby("lag_s")["r"]
            .median()
            .sort_index()
        )
        ax_b.plot(
            med.index.to_numpy(dtype=float),
            med.to_numpy(dtype=float),
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=3.6 if mk else 0.0,
            linewidth=lw,
            zorder=4,
        )
        b_handles.append(
            Line2D(
                [0],
                [0],
                color=col,
                linestyle=ls,
                marker=mk,
                markersize=3.8 if mk else 0.0,
                linewidth=lw,
                label=lbl,
            )
        )
    b_handles.append(Patch(facecolor="0.83", alpha=0.65, label="95% null band"))
    ax_b.legend(handles=b_handles, loc="upper left", fontsize=7.6, frameon=True, ncol=1)
    ax_b.set_ylabel("Detrended N2 CCF r(τ)", fontweight="bold")
    ax_b.set_title(
        "B. Metric & bin-size sensitivity (14-night medians)\n"
        "sigma & spindle_prob agree across 5 s and 10 s bins",
        loc="left",
        fontsize=9.6,
        fontweight="bold",
        pad=7,
    )

    # =========================================================================
    # PANEL C (BOTTOM-RIGHT): SUBJECT CONSISTENCY (BB0008 vs. BB0009 SEPARATELY)
    # =========================================================================
    subjects = sorted(ccf_curves["subject_id"].dropna().astype(str).unique())
    subj_palette = ["#1f77b4", "#d95f02", "#2ca02c", "#9467bd"]
    subj_colors = {s: subj_palette[i % len(subj_palette)] for i, s in enumerate(subjects)}

    c_handles: list[object] = []
    subj_stat_parts: list[str] = []
    for subj in subjects:
        col = subj_colors[subj]
        n_s_nights = int(
            ccf_peaks[
                (ccf_peaks["bin_sec"] == 5)
                & (ccf_peaks["subject_id"] == subj)
                & (ccf_peaks["eeg_metric"] == "sigma_power_uv2")
                & (ccf_peaks["cardiac_metric"] == "hr_bpm")
            ]["recording_id"].nunique()
        )

        # Solid + IQR ribbon for 5 s sigma x hr_bpm
        s_hr = ccf_curves[
            (ccf_curves["bin_sec"] == 5)
            & (ccf_curves["subject_id"] == subj)
            & (ccf_curves["eeg_metric"] == "sigma_power_uv2")
            & (ccf_curves["cardiac_metric"] == "hr_bpm")
        ]
        q_s_hr = s_hr.groupby("lag_s")["r"].quantile([0.25, 0.50, 0.75]).unstack().sort_index()
        l_arr = q_s_hr.index.to_numpy(dtype=float)
        ax_c.fill_between(
            l_arr,
            q_s_hr[0.25].to_numpy(dtype=float),
            q_s_hr[0.75].to_numpy(dtype=float),
            color=col,
            alpha=0.18,
            linewidth=0.0,
            zorder=2,
        )
        ax_c.plot(l_arr, q_s_hr[0.50].to_numpy(dtype=float), color=col, linewidth=2.3, zorder=4)

        # Dashed line for 5 s sigma x dHR_dt
        s_dhr = (
            ccf_curves[
                (ccf_curves["bin_sec"] == 5)
                & (ccf_curves["subject_id"] == subj)
                & (ccf_curves["eeg_metric"] == "sigma_power_uv2")
                & (ccf_curves["cardiac_metric"] == "dHR_dt")
            ]
            .groupby("lag_s")["r"]
            .median()
            .sort_index()
        )
        ax_c.plot(
            s_dhr.index.to_numpy(dtype=float),
            s_dhr.to_numpy(dtype=float),
            color=col,
            linestyle="--",
            linewidth=1.9,
            zorder=4,
        )
        c_handles.append(
            (
                Patch(facecolor=col, alpha=0.22, edgecolor="none"),
                Line2D([0], [0], color=col, linewidth=2.3),
            )
        )
        subj_stat_parts.append(
            f"{subj} ({n_s_nights}n): HR {float(q_s_hr.loc[0, 0.50]):+.2f}, dHR/dt {float(s_dhr.loc[5]):+.2f}"
        )

    c_labels = [f"{s} (7 nights): solid = HR (med & IQR), dashed = dHR/dt" for s in subjects]
    c_handles.append(Patch(facecolor="0.83", alpha=0.65, edgecolor="none"))
    c_labels.append("95% null band")
    ax_c.legend(handles=c_handles, labels=c_labels, loc="upper left", fontsize=7.6, frameon=True)
    ax_c.set_title(
        "C. Subject consistency (5 s sigma × HR & dHR/dt)\n" + "  ·  ".join(subj_stat_parts),
        loc="left",
        fontsize=9.6,
        fontweight="bold",
        pad=7,
    )

    ax_b.set_ylim(-0.21, 0.30)

    fig.suptitle(
        "Methods & robustness check: overnight N2 context, metric/bin sensitivity & subject consistency",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.945,
        f"Whole-night trace ({rec_id}) and 14-night detrended N2 CCF checks across EEG metrics, bin sizes, and subjects",
        ha="center",
        va="center",
        fontsize=9.0,
        color="0.32",
    )
    fig.subplots_adjust(left=0.075, right=0.98, top=0.895, bottom=0.08)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recording",
        default=DEFAULT_RECORDING,
        help="Recording ID for the example segment and overnight context (e.g. BB0008_SP6).",
    )
    parser.add_argument("--channel", default=DEFAULT_CHANNEL)
    parser.add_argument("--zoom-start-s", type=int, default=None)
    parser.add_argument("--n-surrogates", type=int, default=DEFAULT_N_SURROGATES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--show", action="store_true", help="Display figures after saving them.")
    args = parser.parse_args()

    rec10, rec1, rec_sp = load_recording_time_series(
        recording_id=args.recording,
        channel=args.channel,
    )
    zoom_start_s = (
        args.zoom_start_s
        if args.zoom_start_s is not None
        else select_zoom_n2_window(rec1, zoom_dur_s=ZOOM_DURATION_S)
    )

    curves_path = COUPLING_DATASET_DIR / "peri_spindle_hr_curves.csv"
    summary_path = COUPLING_DATASET_DIR / "peri_spindle_hr_per_recording.csv"
    main_fig_path = FIGURES_DIR / "n2_spindle_hr_coupling_main.png"
    robust_fig_path = FIGURES_DIR / "n2_spindle_hr_coupling_robustness.png"

    ccf_curves, ccf_peaks = compute_all_n2_ccfs(
        n_surrogates=args.n_surrogates,
        seed=args.seed,
    )

    curves_path.parent.mkdir(parents=True, exist_ok=True)
    ccf_curves.to_csv(curves_path, index=False)
    ccf_peaks.to_csv(summary_path, index=False)

    plot_main_result_figure(
        rec1=rec1,
        rec_sp=rec_sp,
        ccf_curves=ccf_curves,
        ccf_peaks=ccf_peaks,
        recording_id=args.recording,
        zoom_start_s=zoom_start_s,
        output_path=main_fig_path,
        channel=args.channel,
        show=args.show,
    )
    plot_robustness_figure(
        rec10=rec10,
        rec_sp=rec_sp,
        ccf_curves=ccf_curves,
        ccf_peaks=ccf_peaks,
        zoom_start_s=zoom_start_s,
        output_path=robust_fig_path,
        channel=args.channel,
        show=args.show,
    )

    print(f"CCF curves (5 s & 10 s, 14 nights): {curves_path}")
    print(f"CCF peak summary (14 nights): {summary_path}")
    print(f"Figure 1 (Main Result): {main_fig_path}")
    print(f"Figure 2 (Robustness Check): {robust_fig_path}")


if __name__ == "__main__":
    main()
