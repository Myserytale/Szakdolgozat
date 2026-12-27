"""ECG tachogram, HRV-segment alignment, EDR, and spindle/slow-wave coupling.

Core library module for the ``initial_edf_parsing/ecg/`` analysis and plotting
scripts. Provides four main capabilities:
  1. Per-night HRV normalization (``load_per_night_hypno_ecg``): loads the
     34-subject / 230-night segment HRV CSV, flags suspect T-wave double-count
     segments, and computes global, per-subject, per-night, and duration-
     weighted z-scores plus same-night N2 baseline deltas.
  2. Artifact-cleaned tachogram & EDR extraction (``extract_clean_tachogram``,
     ``extract_tachogram_from_beats``, ``extract_edr_from_beats``): cleans
     R-peak timestamps with NeuroKit2 Kubios artifact correction, resamples IHR
     (bpm) and R-R interval (ms) onto a uniform time grid, or reconstructs
     ECG-Derived Respiration (0.16–0.38 Hz) purely from beat-by-beat QRS R–S
     amplitude (uV, zero bpm used).
  3. Segment & infraslow EEG–ECG coupling (``align_ecg_segments_with_spindles``,
     ``compute_micro_and_infraslow``): aligns YASA fast/slow spindles to HRV
     segments and computes 0.006–0.04 Hz infraslow sigma–HR cross-correlation
     and Welch PSDs across all 14 EDFs.
  4. EDR respiratory phase-locking & SWA coupling (``compute_edr_spindle_and_swa``):
     tests fast/slow spindle phase-locking to CDF-uniformized EDR phase against
     local ±5–15 s jitter surrogates, and relates 90 s breathing steadiness to
     slow-wave activity.

Inputs:
  - ``ECG_HYP_34_CSV`` / ``ECG_HYP_CSV`` (NeuroKit2 segment HRV CSVs)
  - ``ECG_MORPHOLOGY_CSV_DIR/*.csv`` (beat-level R-peaks and QRS amplitudes)
  - ``SPINDLES_CSV_DIR/yasa/*.csv``, ``SLOW_WAVES_CSV_DIR/*.csv``, ``HYPART_DIR/*.hypart``,
    ``BED_WAKE_CSV``, and raw EDFs (EEG channels P3/C3 for envelopes/demo).
"""

from pathlib import Path
import warnings

import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, detrend, hilbert, sosfiltfilt, welch

from initial_edf_parsing.core.constants import (
    AASM_STAGE_MAP,
    AASM_STAGE_ORDER,
    BAND_COLORS,
    FAST_COLOR,
    REF_CUTOFF_HZ,
    SLOW_COLOR,
    STAGE_SHORT,
    SUBJECT_COLORS,
)
from initial_edf_parsing.core.datasets import (
    _filter_events_to_window,
    discover_ecg_beat_stems,
    load_ecg_beats_df,
    load_hypnogram_from_ecg_csv,
    load_slow_wave_df,
    load_spindle_df,
)
from initial_edf_parsing.core.paths import (
    BED_WAKE_CSV,
    ECG_FIG_DIR,
    ECG_HYP_34_CSV,
    ECG_HYP_CSV,
    ECG_MORPHOLOGY_CSV_DIR,
    HYPART_DIR,
    PROJECT_ROOT,
    SLOW_WAVES_CSV_DIR,
    SPINDLES_CSV_DIR,
)
from initial_edf_parsing.core.reading_working import (
    contiguous_runs,
    load_bed_wake_windows,
    load_hypart,
    load_recording,
)
from initial_edf_parsing.core.signals import (
    hilbert_envelope,
    rayleigh_stats as _rayleigh_stats,
)

# ---------------------------------------------------------------------------
# Paths & constants (re-exported for compatibility)
# ---------------------------------------------------------------------------
OUT_FIG_DIR = ECG_FIG_DIR

STAGE_MAP = STAGE_SHORT
NORM_METRICS = (
    "mean_hr_bpm",
    "sdnn_ms",
    "rmssd_ms",
    "poincare_sd2",
    "sd1_sd2",
    "log10_lf_hf",
    "sample_entropy",
)
FAST_CUTOFF_HZ = REF_CUTOFF_HZ


# ---------------------------------------------------------------------------
# CSV loaders (re-exported from core.datasets) & per-night table loader
# ---------------------------------------------------------------------------
def load_per_night_hypno_ecg(
    ecg_csv_path: Path = ECG_HYP_34_CSV,
    filter_twave_double_count: bool = False,
) -> pd.DataFrame:
    """Load 34-subject SWS-merged ECG/HRV segments and add multi-level normalizations.

    Args:
        ecg_csv_path: Path to the 34-subject segment HRV CSV (default
            ``ECG_HYP_34_CSV``).
        filter_twave_double_count: If True, drop segments suspected of T-wave
            double-counting (``mean_hr_bpm > 95`` and ``rmssd_ms > 120``).

    Returns:
        DataFrame of usable segments with derived HRV ratios, stage labels,
        4 normalization tiers (``z_global_*``, ``z_subj_*``, ``z_night_*``,
        ``z_night_w_*``), and physical-unit deltas relative to same-night N2.
    """
    # Step 1: Load usable stage-labeled segments and optionally drop T-wave double-counts
    df = pd.read_csv(ecg_csv_path)
    df = df[(df["usable_segment"] == 1) & (df["hypno"].isin(AASM_STAGE_MAP))].copy()
    df = df.replace([np.inf, -np.inf], np.nan)

    # Heuristic flag for T-wave double-counting (artificially doubles HR and inflates RMSSD)
    df["is_twave_suspect"] = (df["mean_hr_bpm"] > 95.0) & (df["rmssd_ms"] > 120.0)
    if filter_twave_double_count:
        df = df[~df["is_twave_suspect"]].copy()

    # Step 2: Compute Poincaré SD1/SD2, log10 spectral ratios, and stage/NREM depth codes
    # Derived Poincaré vagal/sympathetic ratio and log10 spectral HRV metrics
    df["sd1_sd2"] = np.where(
        df["poincare_sd2"] > 0, df["poincare_sd1"] / df["poincare_sd2"], np.nan
    )
    df["log10_lf_hf"] = np.where(
        df["lf_hf_ratio"] > 0, np.log10(df["lf_hf_ratio"].to_numpy(float)), np.nan
    )
    # Step 3: Compute log10 HF power and within-stage / within-night z-scores
    df["log10_hf_power"] = np.where(
        df["hf_power"] > 0, np.log10(df["hf_power"].to_numpy(float)), np.nan
    )
    df["stage_label"] = df["hypno"].map(AASM_STAGE_MAP)
    # Ordinal NREM depth (REM is NaN): Wake=0, N1=1, N2=2, SWS=3
    df["nrem_depth"] = df["hypno"].map({5: 0, 1: 1, 2: 2, 3: 3})
    df = df.reset_index(drop=True)

    # Step 3: Add 4 normalization tiers (global, per-subject, per-night, weighted per-night)
    night_groups = df.groupby(["subject", "sp"]).groups
    lengths = df["length"].to_numpy(float)

    for col in NORM_METRICS:
        # 4 z-score tiers: pooled global, per-subject, per-night, and duration-weighted per-night
        df[f"z_global_{col}"] = safe_zscore(df[col])
        df[f"z_subj_{col}"] = df.groupby("subject")[col].transform(safe_zscore)
        df[f"z_night_{col}"] = df.groupby(["subject", "sp"])[col].transform(safe_zscore)

        vals = df[col].to_numpy(float)
        zw = np.full(len(df), np.nan, dtype=np.float64)
        for idx in night_groups.values():
            zw[idx] = weighted_zscore(vals[idx], lengths[idx])
        df[f"z_night_w_{col}"] = zw

    # Step 4: Compute same-night N2 baselines and physical-unit delta-from-N2 columns
    # Same-night duration-weighted N2 reference baselines in physical units
    n2_groups = df[df["hypno"] == 2].groupby(["subject", "sp"]).groups
    for ref_col, out_col in (
        ("mean_hr_bpm", "night_n2_hr_bpm"),
        ("poincare_sd2", "night_n2_sd2_ms"),
        ("sd1_sd2", "night_n2_sd1_sd2"),
        ("log10_lf_hf", "night_n2_log10_lf_hf"),
    ):
        ref_vals = np.full(len(df), np.nan, dtype=np.float64)
        col_arr = df[ref_col].to_numpy(float)
        for night_key, n2_idx in n2_groups.items():
            v_n2, w_n2 = col_arr[n2_idx], lengths[n2_idx]
            m = np.isfinite(v_n2) & np.isfinite(w_n2) & (w_n2 > 0)
            if np.any(m):
                ref_vals[night_groups[night_key]] = float(
                    np.average(v_n2[m], weights=w_n2[m])
                )
        df[out_col] = ref_vals

    # Physical-unit deviations from each night's own N2 baseline
    df["delta_hr_from_n2_bpm"] = df["mean_hr_bpm"] - df["night_n2_hr_bpm"]
    df["delta_log10_lf_hf_from_n2"] = df["log10_lf_hf"] - df["night_n2_log10_lf_hf"]
    df["pct_sd1_sd2_from_n2"] = np.where(
        df["night_n2_sd1_sd2"] > 0,
        100.0 * (df["sd1_sd2"] - df["night_n2_sd1_sd2"]) / df["night_n2_sd1_sd2"],
        np.nan,
    )
    return df


# ---------------------------------------------------------------------------
# Normalization & signal utilities
# ---------------------------------------------------------------------------
def safe_zscore(s: pd.Series) -> pd.Series:
    """Return sample z-scores, or all-NaN if fewer than 2 finite values or zero variance."""
    valid = s.dropna()
    sd = float(valid.std(ddof=1)) if len(valid) >= 2 else np.nan
    if np.isfinite(sd) and sd > 0:
        return (s - float(valid.mean())) / sd
    return pd.Series(np.nan, index=s.index)


def weighted_zscore(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return duration-weighted z-scores over finite positive-weight entries.

    Args:
        values: 1D array of metric values.
        weights: 1D array of positive weights (e.g., segment durations in seconds).

    Returns:
        1D float64 array of weighted z-scores (``NaN`` for invalid entries).
    """
    vals = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    out = np.full(len(vals), np.nan, dtype=np.float64)
    mask = np.isfinite(vals) & np.isfinite(w) & (w > 0)
    if np.sum(mask) < 2:
        return out
    mu = float(np.average(vals[mask], weights=w[mask]))
    sd = float(np.sqrt(np.average((vals[mask] - mu) ** 2, weights=w[mask])))
    if np.isfinite(sd) and sd > 0:
        out[mask] = (vals[mask] - mu) / sd
    return out


def _valid_span_mask(
    t_grid: np.ndarray, t_events: np.ndarray, max_gap_s: float
) -> np.ndarray:
    """Return boolean mask True inside ``[t_events[0], t_events[-1]]`` except across gaps > ``max_gap_s``."""
    mask = (t_grid >= t_events[0]) & (t_grid <= t_events[-1])
    # Mask out any uniform-grid samples falling inside missing-beat gaps > max_gap_s
    for idx in np.where(np.diff(t_events) > max_gap_s)[0]:
        mask &= ~((t_grid > t_events[idx]) & (t_grid < t_events[idx + 1]))
    return mask


def masked_xcorr_lags(
    x: np.ndarray,
    y: np.ndarray,
    max_lag: int,
    step: int = 1,
    min_valid: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute lag-wise Pearson ``corr(x(t), y(t + lag))`` over the ``(T - |lag|)`` overlap.

    Args:
        x: 1D float reference signal.
        y: 1D float target signal.
        max_lag: Maximum absolute lag in samples (evaluates ``[-max_lag, +max_lag]``).
        step: Sample step between consecutive lags (default 1).
        min_valid: Minimum mutually finite samples required per lag.

    Returns:
        ``(lags, r_values)`` 1D float64 arrays. Negative lag means ``y`` leads ``x``;
        positive lag means ``y`` lags ``x``.
    """
    lags = np.arange(-max_lag, max_lag + 1, step, dtype=int)
    out = np.full(len(lags), np.nan, dtype=np.float64)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    for i, lag in enumerate(lags):
        xs, ys = (x[: n - lag], y[lag:]) if lag >= 0 else (x[-lag:], y[: n + lag])
        m = np.isfinite(xs) & np.isfinite(ys)
        if np.sum(m) < min_valid:
            continue
        xv, yv = xs[m], ys[m]
        xm, ym = xv - np.mean(xv), yv - np.mean(yv)
        denom = np.sqrt(np.dot(xm, xm) * np.dot(ym, ym))
        if denom > 0:
            out[i] = float(np.dot(xm, ym) / denom)
    return lags.astype(np.float64), out


def smooth_derivative(sig: np.ndarray, sigma_s: float) -> np.ndarray:
    """Compute a Gaussian-smoothed time derivative while masking NaN gaps.

    Args:
        sig: 1D float signal (sampled at 1 Hz when ``sigma_s`` is in seconds).
        sigma_s: Gaussian smoothing standard deviation in samples/seconds.

    Returns:
        1D float64 array of smoothed first derivatives, with ``NaN`` wherever
        the Gaussian kernel's NaN-indicator weight exceeds 5%.
    """
    valid = np.isfinite(sig)
    if np.sum(valid) < 10:
        return np.full_like(sig, np.nan, dtype=np.float64)
    idx = np.arange(len(sig), dtype=np.float64)
    # Linearly interpolate across NaNs so gaussian_filter1d can convolve cleanly
    filled = np.interp(idx, idx[valid], sig[valid])
    deriv = gaussian_filter1d(filled, sigma=sigma_s, order=1, mode="nearest")
    if not np.all(valid):
        # Measure how much invalid-sample weight bleeds into each time point, and mask >5%
        gap_dist = gaussian_filter1d(
            (~valid).astype(np.float64), sigma=sigma_s, mode="nearest"
        )
        deriv[gap_dist > 0.05] = np.nan
    return deriv


def _bandpass_sigma_envelope(
    sig_eeg: np.ndarray, fs: float, band: tuple[float, float], step: int, n_out: int
) -> np.ndarray:
    """Compute a 4 s smoothed Hilbert power envelope for ``band``, downsampled by ``step``."""
    power = hilbert_envelope(sig_eeg, fs, band) ** 2
    roll_win = int(round(4.0 * fs))
    min_p = max(1, int(round(fs)))
    env = (
        pd.Series(power)
        .rolling(roll_win, center=True, min_periods=min_p)
        .mean()
        .to_numpy(float)
    )
    return env[::step][:n_out]


# ---------------------------------------------------------------------------
# Tachogram & EDR (CSV-first, NeuroKit2-backed)
# ---------------------------------------------------------------------------
def _tachogram_from_peak_times(
    t_peaks_s: np.ndarray,
    duration_s: float,
    fs_grid: float = 4.0,
    rr_bounds: tuple[float, float] = (300.0, 2000.0),
    max_gap_s: float = 5.0,
    fixpeaks_method: str = "Kubios",
    interpolation_method: str = "linear",
    internal_fs: float = 256.0,
) -> dict:
    """Clean R-peak timestamps via NeuroKit2 (``signal_fixpeaks``) and resample HR/RR uniformly.

    Args:
        t_peaks_s: 1D array of R-peak timestamps in seconds.
        duration_s: Total recording duration in seconds.
        fs_grid: Target uniform output grid sampling rate in Hz (default 4.0 Hz).
        rr_bounds: Physiological ``(min_ms, max_ms)`` R-R interval bounds
            (default ``(300.0, 2000.0)`` ms, i.e., 30–200 bpm).
        max_gap_s: Maximum inter-beat gap (s) across which interpolation is trusted.
        fixpeaks_method: NeuroKit2 peak-cleaning algorithm (default ``"Kubios"``).
        interpolation_method: Interpolation passed to ``nk.ecg_rate`` / ``nk.signal_period``.
        internal_fs: Integer-sample rate (Hz) used when calling ``nk.signal_fixpeaks``.

    Returns:
        Dict with ``t_grid`` (s), ``ihr_bpm`` (bpm), ``rr_ms`` (ms),
        ``valid_grid_mask`` (bool), and ``good_fraction`` (0–1).
    """
    # Step 1: Initialize output grid and return empty dict if too few R-peaks
    t_raw = np.asarray(t_peaks_s, dtype=np.float64).ravel()
    t_raw = t_raw[np.isfinite(t_raw)]
    n_grid = int(np.floor(float(duration_s) * float(fs_grid)))
    t_grid = np.arange(n_grid, dtype=np.float64) / float(fs_grid)
    nan_grid = np.full(n_grid, np.nan, dtype=np.float64)
    empty = {
        "t_grid": t_grid,
        "ihr_bpm": nan_grid,
        "rr_ms": nan_grid.copy(),
        "valid_grid_mask": np.zeros(n_grid, dtype=bool),
        "good_fraction": 0.0,
    }
    if len(t_raw) < 3 or n_grid == 0:
        return empty

    # Step 2: Run NeuroKit2 iterative Kubios artifact correction on R-peaks
    # Convert peak times (s) to integer sample indices for NeuroKit2 iterative Kubios cleaning
    peaks_samples = np.rint(t_raw * float(internal_fs)).astype(np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        artifacts, peaks_fixed = nk.signal_fixpeaks(
            peaks_samples,
            sampling_rate=float(internal_fs),
            iterative=True,
            method=fixpeaks_method,
        )
    peaks_fixed = np.asarray(peaks_fixed, dtype=np.int64).ravel()
    if len(peaks_fixed) < 2:
        return empty

    # Estimate fraction of original beats free of ectopic/missed/extra/longshort flags
    n_artifacts = (
        sum(
            len(artifacts.get(k, ()))
            for k in ("ectopic", "missed", "extra", "longshort")
        )
        if isinstance(artifacts, dict)
        else 0
    )
    good_fraction = float(np.clip(1.0 - n_artifacts / max(len(t_raw), 1), 0.0, 1.0))

    # Step 3: Resample cleaned peaks onto uniform grid and mask long gaps / invalid R-R
    # Map cleaned peak indices onto the target uniform grid and interpolate IHR (bpm) & RR (ms)
    peaks_grid = peaks_fixed.astype(np.float64) * (float(fs_grid) / float(internal_fs))
    peaks_grid = peaks_grid[(peaks_grid >= 0.0) & (peaks_grid < float(n_grid))]
    if len(peaks_grid) < 2:
        return empty
    ihr_grid = np.asarray(
        nk.ecg_rate(
            peaks_grid,
            sampling_rate=float(fs_grid),
            desired_length=n_grid,
            interpolation_method=interpolation_method,
        ),
        dtype=np.float64,
    )
    rr_grid = (
        np.asarray(
            nk.signal_period(
                peaks_grid,
                sampling_rate=float(fs_grid),
                desired_length=n_grid,
                interpolation_method=interpolation_method,
            ),
            dtype=np.float64,
        )
        * 1000.0
    )

    # Mask out long beat-drop gaps and any non-physiological R-R intervals
    mask = _valid_span_mask(t_grid, t_raw, max_gap_s)
    mask &= np.isfinite(rr_grid) & (rr_grid >= rr_bounds[0]) & (rr_grid <= rr_bounds[1])
    ihr_grid[~mask], rr_grid[~mask] = np.nan, np.nan
    return {
        "t_grid": t_grid,
        "ihr_bpm": ihr_grid,
        "rr_ms": rr_grid,
        "valid_grid_mask": mask,
        "good_fraction": good_fraction,
    }


def extract_tachogram_from_beats(
    beats_df: pd.DataFrame,
    duration_s: float | None = None,
    fs_grid: float = 4.0,
    rr_bounds: tuple[float, float] = (300.0, 2000.0),
    max_gap_s: float = 5.0,
    fixpeaks_method: str = "Kubios",
    interpolation_method: str = "linear",
) -> dict:
    """Build a clean uniform-grid HR/RR tachogram directly from an ``ecg_morphology_csv`` DataFrame."""
    t_peaks = beats_df["R_peak_s"].to_numpy(dtype=np.float64)
    dur = (
        float(duration_s)
        if duration_s is not None
        else (float(np.nanmax(t_peaks)) + 1.0 / float(fs_grid) if len(t_peaks) else 0.0)
    )
    return _tachogram_from_peak_times(
        t_peaks,
        duration_s=dur,
        fs_grid=fs_grid,
        rr_bounds=rr_bounds,
        max_gap_s=max_gap_s,
        fixpeaks_method=fixpeaks_method,
        interpolation_method=interpolation_method,
    )


def extract_clean_tachogram(
    rpeaks: np.ndarray,
    fs: float,
    n_samples: int,
    fs_grid: float = 4.0,
    rr_bounds: tuple[float, float] = (300.0, 2000.0),
    max_gap_s: float = 5.0,
    fixpeaks_method: str = "Kubios",
    interpolation_method: str = "linear",
) -> dict:
    """Build a clean uniform-grid HR/RR tachogram from integer R-peak sample indices."""
    t_peaks = np.asarray(rpeaks, dtype=np.float64).ravel() / float(fs)
    return _tachogram_from_peak_times(
        t_peaks,
        duration_s=n_samples / float(fs),
        fs_grid=fs_grid,
        rr_bounds=rr_bounds,
        max_gap_s=max_gap_s,
        fixpeaks_method=fixpeaks_method,
        interpolation_method=interpolation_method,
        internal_fs=float(fs),
    )


def extract_edr_from_beats(
    beats_df: pd.DataFrame,
    duration_s: float | None = None,
    fs_grid: float = 8.0,
) -> dict:
    """Reconstruct continuous ECG-Derived Respiration (0.16–0.38 Hz) from QRS R–S height.

    Uses beat-by-beat ``(R_mV - S_mV) * 1000`` (in uV) — no heart rate / bpm
    information enters the respiratory signal.

    Args:
        beats_df: Beat DataFrame with ``R_peak_s``, ``R_mV``, ``S_mV``, ``RR_ms``.
        duration_s: Total recording duration (s); defaults to last beat time.
        fs_grid: Uniform EDR resampling rate in Hz (default 8.0 Hz).

    Returns:
        Dict with ``t_grid`` (s), ``edr_uv`` (cubic-interpolated QRS height,
        NaN across >5 s gaps), ``edr_bp_uv`` (0.16–0.38 Hz bandpass wave),
        ``raw_phase`` (Hilbert angle in radians), and cleaned beat arrays.
    """
    # Step 1: Extract beat timestamps, QRS R-S height (uV), and R-R intervals (ms)
    t_beats = beats_df["R_peak_s"].to_numpy(dtype=np.float64)
    # Convert QRS R-S amplitude from mV to uV
    qrs_uv = (
        beats_df["R_mV"].to_numpy(dtype=np.float64)
        - beats_df["S_mV"].to_numpy(dtype=np.float64)
    ) * 1000.0
    rr_ms = beats_df["RR_ms"].to_numpy(dtype=np.float64)

    dur = float(duration_s) if duration_s is not None else float(np.nanmax(t_beats))
    n_grid = int(np.floor(dur * float(fs_grid)))
    t_grid = np.arange(n_grid, dtype=np.float64) / float(fs_grid)

    # Step 2: Reject non-physiological R-R intervals and >35% QRS-height outliers
    # Keep beats with finite values and physiological R-R intervals (350–1800 ms)
    plausible = (
        np.isfinite(t_beats)
        & np.isfinite(rr_ms)
        & np.isfinite(qrs_uv)
        & (rr_ms >= 350.0)
        & (rr_ms <= 1800.0)
    )
    t_plaus, q_plaus, rr_plaus = t_beats[plausible], qrs_uv[plausible], rr_ms[plausible]
    # Reject beat amplitude outliers (>35% away from local 21-beat rolling median)
    med21 = (
        pd.Series(q_plaus)
        .rolling(21, center=True, min_periods=5)
        .median()
        .bfill()
        .ffill()
        .to_numpy(float)
    )
    good_q = np.abs(q_plaus - med21) / np.maximum(med21, 1.0) < 0.35

    # Step 3: Cubic-interpolate onto 8 Hz grid, bandpass 0.16–0.38 Hz, and extract Hilbert phase
    t_good, q_good, rr_good = t_plaus[good_q], q_plaus[good_q], rr_plaus[good_q]
    # Cubic-spline interpolate discrete beat QRS heights onto the uniform 8 Hz grid
    edr_uv = interp1d(
        t_good, q_good, kind="cubic", bounds_error=False, fill_value=np.nan
    )(t_grid)
    edr_uv[~_valid_span_mask(t_grid, t_good, max_gap_s=5.0)] = np.nan

    # Fill short gaps before zero-phase 0.16–0.38 Hz respiratory bandpass + Hilbert phase
    edr_fill = (
        pd.Series(edr_uv)
        .interpolate(limit=int(round(5.0 * fs_grid)))
        .bfill()
        .ffill()
        .to_numpy(float)
    )
    sos_resp = butter(
        3, (0.16, 0.38), btype="bandpass", fs=float(fs_grid), output="sos"
    )
    edr_bp_uv = sosfiltfilt(sos_resp, edr_fill)
    return {
        "t_grid": t_grid,
        "edr_uv": edr_uv,
        "edr_bp_uv": edr_bp_uv,
        "raw_phase": np.angle(hilbert(edr_bp_uv)),
        "beat_t_s": t_good,
        "beat_qrs_uv": q_good,
        "beat_rr_ms": rr_good,
    }


# ---------------------------------------------------------------------------
# Coupling analyses
# ---------------------------------------------------------------------------
def align_ecg_segments_with_spindles(
    subjects: tuple[str, ...] = ("BB0008", "BB0009"),
    ecg_csv_path: Path = ECG_HYP_CSV,
) -> pd.DataFrame:
    """Align usable NeuroKit2 HRV segments with YASA slow (<13 Hz) and fast (>=13 Hz) spindles.

    Args:
        subjects: Tuple of subject IDs to include (default ``("BB0008", "BB0009")``).
        ecg_csv_path: Path to the segment HRV CSV (default ``ECG_HYP_CSV``).

    Returns:
        DataFrame with one row per usable HRV segment, enriched with spindle
        counts, densities (/min), mean amplitude/frequency, and within-stage /
        within-night z-scores.
    """
    # Step 1: Load usable HRV segments and convert (period, start) to recording seconds
    df = pd.read_csv(ecg_csv_path)
    df = (
        df[df["subject"].isin(subjects) & (df["usable_segment"] == 1)]
        .copy()
        .replace([np.inf, -np.inf], np.nan)
    )
    # Step 1: Initialize collectors across all 14 beat CSVs
    windows = load_bed_wake_windows(BED_WAKE_CSV)
    # Period index counts 20-min (1200 s) blocks from lights-off; convert to seconds
    df["seg_start_rel_s"] = df["period"].astype(float) * 1200.0 + df["start"].astype(
        float
    )
    df["seg_end_rel_s"] = df["seg_start_rel_s"] + df["length"].astype(float)
    df["stage_label"] = df["hypno"].map(STAGE_MAP).fillna("Unknown")

    for col in ("spindle_count", "slow_count", "fast_count"):
        df[col] = 0
    for col in (
        "spindle_density",
        "slow_density",
        "fast_density",
        "spindle_amp_uV",
        "spindle_freq_Hz",
    ):
        df[col] = np.nan

    # Step 2: Match YASA slow (<13 Hz) and fast (>=13 Hz) spindles to each segment
    for (subj, sp), g in df.groupby(["subject", "sp"]):
        stem = f"{subj}_SP{int(sp)}"
        off_s, on_s = windows[stem]
        sp_df = load_spindle_df(SPINDLES_CSV_DIR / "yasa" / f"{stem}.csv", off_s, on_s)
        mid = (
            sp_df["mid_rel_s"].to_numpy(float)
            if not sp_df.empty
            else np.array([], float)
        )
        freqs = (
            sp_df["frequency_Hz"].to_numpy(float)
            if not sp_df.empty
            else np.array([], float)
        )
        amps = (
            sp_df["amplitude_uV"].to_numpy(float)
            if not sp_df.empty
            else np.array([], float)
        )

        # Match spindles whose midpoint falls inside each HRV segment [start, end)
        for idx, row in g.iterrows():
            m = (mid >= row["seg_start_rel_s"]) & (mid < row["seg_end_rel_s"])
            n_sp = int(np.sum(m))
            n_sl = int(np.sum(m & (freqs < FAST_CUTOFF_HZ)))
            n_fa = int(np.sum(m & (freqs >= FAST_CUTOFF_HZ)))
            dur_min = float(row["length"]) / 60.0
            df.loc[idx, ["spindle_count", "slow_count", "fast_count"]] = [
                n_sp,
                n_sl,
                n_fa,
            ]
            if dur_min > 0:
                df.loc[idx, ["spindle_density", "slow_density", "fast_density"]] = [
                    n_sp / dur_min,
                    n_sl / dur_min,
                    n_fa / dur_min,
                ]
            if n_sp > 0:
                df.loc[idx, ["spindle_amp_uV", "spindle_freq_Hz"]] = [
                    float(amps[m].mean()),
                    float(freqs[m].mean()),
                ]

    # Step 3: Compute log10 HF power and within-stage / within-night z-scores
    df["log10_hf_power"] = np.where(
        df["hf_power"] > 0, np.log10(df["hf_power"].to_numpy(float)), np.nan
    )
    # Add within-(subject, stage) and within-night z-scores for downstream correlations
    for col in (
        "spindle_density",
        "slow_density",
        "fast_density",
        "mean_hr_bpm",
        "rmssd_ms",
        "hf_power",
        "lf_hf_ratio",
    ):
        df[f"z_{col}"] = df.groupby(["subject", "hypno"])[col].transform(safe_zscore)
        df[f"z_night_{col}"] = df.groupby(["subject", "sp"])[col].transform(safe_zscore)
    return df.reset_index(drop=True)


def compute_micro_and_infraslow(
    fs_grid: float = 4.0,
    eeg_channel: str = "P3",
) -> dict:
    """Compute N2 vs. SWS HR infraslow PSD and night-level P3 sigma–HR xcorr (0.006–0.04 Hz).

    Reads R-peaks from ``outputs/ecg_morphology_csv/`` and EEG from EDF only for
    the parietal sigma envelope.

    Args:
        fs_grid: Uniform sampling rate (Hz) for IHR and sigma envelopes (default 4.0 Hz).
        eeg_channel: EEG channel label for fast/slow sigma envelopes (default ``"P3"``).

    Returns:
        Dict with ``f_mhz``, ``psd_hr_n2``, ``psd_hr_sws``, ``tau_s``,
        ``xc_fast_nights``, ``xc_slow_nights``, and ``xc_surr_nights``.
    """
    # Step 1: Configure 256 s Welch windows and 0.006–0.04 Hz infraslow bandpass filter
    max_lag = int(round(60.0 * fs_grid))
    # 256 s Welch segments with 192 s (75%) overlap -> ~3.9 mHz frequency resolution
    nperseg = int(round(256.0 * fs_grid))
    noverlap = int(round(192.0 * fs_grid))
    sos_infra = butter(3, (0.006, 0.04), btype="bandpass", fs=fs_grid, output="sos")

    psd_hr_n2, psd_hr_sws = [], []
    xc_fast_nights, xc_slow_nights, xc_surr_nights = [], [], []
    f_psd: np.ndarray | None = None

    # Step 2: For each night, compute 4 Hz tachogram, P3 sigma envelopes, and clean stage masks
    for stem in discover_ecg_beat_stems():
        sig_eeg, fs_raw, hyp, art, art_idx = load_recording(f"{stem}.edf", eeg_channel)
        fs = float(fs_raw)
        beats_df = load_ecg_beats_df(stem, usecols=("R_peak_s",))
        tach = extract_tachogram_from_beats(
            beats_df, duration_s=len(hyp) / fs, fs_grid=fs_grid
        )
        ihr, vmask = tach["ihr_bpm"], tach["valid_grid_mask"]
        step = int(round(fs / fs_grid))

        # 4 s smoothed Hilbert power envelopes for fast (13-15.5 Hz) & slow (11-13 Hz) sigma
        env_f = _bandpass_sigma_envelope(sig_eeg, fs, (13.0, 15.5), step, len(ihr))
        env_s = _bandpass_sigma_envelope(sig_eeg, fs, (11.0, 13.0), step, len(ihr))

        art_clean = art[:, art_idx] == 0
        clean_n2 = ((hyp == 2) & art_clean)[::step][: len(ihr)] & vmask
        clean_sws = (np.isin(hyp, [3, 4]) & art_clean)[::step][: len(ihr)] & vmask

        # Step 3: Compute N2 Welch HR PSD and infraslow sigma–HR cross-correlations (+ surrogate)
        night_xf, night_xs, night_xsur = [], [], []
        for s0, s1 in contiguous_runs(clean_n2, nperseg):
            hr_seg = detrend(ihr[s0:s1])
            f_p, p_hr = welch(
                hr_seg, fs=fs_grid, window="hann", nperseg=nperseg, noverlap=noverlap
            )
            f_psd = f_p
            psd_hr_n2.append(p_hr)

            # Convert sigma power to dB before 0.006-0.04 Hz infraslow bandpass filtering
            f_inf = sosfiltfilt(
                sos_infra, detrend(10.0 * np.log10(np.maximum(env_f[s0:s1], 1e-4)))
            )
            s_inf = sosfiltfilt(
                sos_infra, detrend(10.0 * np.log10(np.maximum(env_s[s0:s1], 1e-4)))
            )
            hr_inf = sosfiltfilt(sos_infra, hr_seg)
            night_xf.append(masked_xcorr_lags(f_inf, hr_inf, max_lag, min_valid=10)[1])
            night_xs.append(masked_xcorr_lags(s_inf, hr_inf, max_lag, min_valid=10)[1])
            # Time-reversed HR surrogate preserves HR autocorrelation while breaking true coupling
            night_xsur.append(
                masked_xcorr_lags(f_inf, hr_inf[::-1], max_lag, min_valid=10)[1]
            )

        if night_xf:
            xc_fast_nights.append(np.nanmean(np.vstack(night_xf), axis=0))
            xc_slow_nights.append(np.nanmean(np.vstack(night_xs), axis=0))
            xc_surr_nights.append(np.nanmean(np.vstack(night_xsur), axis=0))

        # Step 4: Compute SWS Welch HR PSD across clean SWS runs
        for s0, s1 in contiguous_runs(clean_sws, nperseg):
            f_p, p_hr = welch(
                detrend(ihr[s0:s1]),
                fs=fs_grid,
                window="hann",
                nperseg=nperseg,
                noverlap=noverlap,
            )
            if f_psd is None:
                f_psd = f_p
            psd_hr_sws.append(p_hr)

    f_mhz = f_psd * 1000.0 if f_psd is not None else np.array([], dtype=float)
    return {
        "eeg_channel": eeg_channel,
        "f_mhz": f_mhz,
        "psd_hr_n2": np.vstack(psd_hr_n2),
        "psd_hr_sws": np.vstack(psd_hr_sws),
        "tau_s": np.arange(-max_lag, max_lag + 1, dtype=float) / fs_grid,
        "xc_fast_nights": np.vstack(xc_fast_nights),
        "xc_slow_nights": np.vstack(xc_slow_nights),
        "xc_surr_nights": np.vstack(xc_surr_nights),
    }


def _collect_edr_epoch_rows(
    stem: str,
    subj: str,
    off_s: float,
    on_s: float,
    hyp: np.ndarray,
    fs: float,
    edr_d: dict,
    sw_mid_s: np.ndarray,
    fs_grid: float,
) -> list[dict]:
    """Compute 90 s sliding-window respiratory steadiness, HR, and SWA density per 30 s epoch."""
    # Step 1: Loop over interior 30 s epochs and assign dominant AASM sleep stage
    edr_uv = edr_d["edr_uv"]
    t_beats_rr, rr_good = edr_d["beat_t_s"], edr_d["beat_rr_ms"]
    n_epochs = int((on_s - off_s) // 30.0)
    # Merge N3 and N4 into a single SWS code (3)
    hyp_m = np.where(hyp == 4, 3, hyp)
    nperseg_w, noverlap_w = int(round(32.0 * fs_grid)), int(round(16.0 * fs_grid))

    rows: list[dict] = []
    for ep in range(1, n_epochs - 1):
        e0, e1 = (
            int(round((off_s + ep * 30.0) * fs)),
            int(round((off_s + (ep + 1) * 30.0) * fs)),
        )
        s_blk = hyp_m[e0:e1]
        if len(s_blk) == 0:
            continue
        stg = int(stats.mode(s_blk, keepdims=False).mode)
        if stg not in AASM_STAGE_MAP:
            continue

        # Step 2: Extract 90 s centered EDR window and check >=85% coverage & >=45 beats
        # 90 s window centered on epoch ep: [ep-1, ep+2)
        t0_w, t1_w = off_s + (ep - 1) * 30.0, off_s + (ep + 2) * 30.0
        g0, g1 = int(round(t0_w * fs_grid)), int(round(t1_w * fs_grid))
        if (
            g0 < 0
            or g1 > len(edr_uv)
            or float(np.mean(np.isfinite(edr_uv[g0:g1]))) < 0.85
        ):
            continue
        bm = (t_beats_rr >= t0_w) & (t_beats_rr < t1_w)
        if int(np.sum(bm)) < 45:
            continue

        # Step 3: Compute Welch EDR spectral regularity, peak breathing rate, HR, and SWA rate
        ew = pd.Series(edr_uv[g0:g1]).interpolate().bfill().ffill().to_numpy(float)
        f_p, p_e = welch(
            ew - np.mean(ew),
            fs=fs_grid,
            window="hann",
            nperseg=nperseg_w,
            noverlap=noverlap_w,
        )
        # Respiratory band (0.14–0.42 Hz = 8.4–25.2 breaths/min); regularity = 1 - normalized Shannon entropy
        rb = (f_p >= 0.14) & (f_p <= 0.42)
        pr = p_e[rb] / (np.sum(p_e[rb]) + 1e-12)
        resp_reg = float(1.0 + np.sum(pr * np.log(pr + 1e-12)) / np.log(len(pr)))
        resp_brpm = float(f_p[rb][int(np.argmax(p_e[rb]))] * 60.0)
        hr_bpm = float(np.mean(60000.0 / rr_good[bm]))
        # Slow-wave rate per 1.5 min (90 s window), floored at 0.1 for safe log10
        swa_uv2 = max(int(np.sum((sw_mid_s >= t0_w) & (sw_mid_s < t1_w))) / 1.5, 0.1)

        rows.append(
            {
                "stem": stem,
                "subject": subj,
                "epoch": ep,
                "hypno": stg,
                "stage_label": AASM_STAGE_MAP[stg],
                "resp_reg": resp_reg,
                "resp_brpm": resp_brpm,
                "hr_bpm": hr_bpm,
                "swa_uv2": swa_uv2,
                "log10_swa": float(np.log10(swa_uv2)),
            }
        )
    return rows


def _build_edr_demo_bundle(
    stem: str,
    demo_window_s: tuple[float, float],
    edr_d: dict,
    sp_n2: pd.DataFrame,
    fs_grid: float,
) -> dict:
    """Extract a short raw demo window (C3 EEG + EDR + fast spindle spans) for Panel A."""
    sig_c3, fs_eeg, _, _, _ = load_recording(f"{stem}.edf", "C3")
    eeg_bp = sosfiltfilt(
        butter(3, (0.5, 30.0), btype="bandpass", fs=fs_eeg, output="sos"), sig_c3
    )
    w0, w1 = demo_window_s
    i0_e, i1_e = int(round(w0 * fs_eeg)), int(round(w1 * fs_eeg))
    i0_g, i1_g = int(round(w0 * fs_grid)), int(round(w1 * fs_grid))

    bm_d = (edr_d["beat_t_s"] >= w0) & (edr_d["beat_t_s"] <= w1)
    q_win = edr_d["beat_qrs_uv"][bm_d]
    edr_bp_win = edr_d["edr_bp_uv"][i0_g:i1_g]
    sp_fast = sp_n2[
        (sp_n2["frequency_Hz"] >= FAST_CUTOFF_HZ)
        & (sp_n2["start_s"] >= w0)
        & (sp_n2["end_s"] <= w1)
    ]
    return {
        "stem": stem,
        "w0_s": w0,
        "w1_s": w1,
        "t_eeg_s": np.arange(i1_e - i0_e, dtype=float) / float(fs_eeg),
        "eeg_c3_uv": eeg_bp[i0_e:i1_e],
        "beat_t_rel_s": edr_d["beat_t_s"][bm_d] - w0,
        "beat_qrs_centered_uv": q_win - float(np.mean(q_win)),
        "t_edr_rel_s": np.arange(i1_g - i0_g, dtype=float) / fs_grid,
        "edr_bp_centered_uv": edr_bp_win - float(np.mean(edr_bp_win)),
        "fast_spans": [
            (float(s - w0), float(e - w0))
            for s, e in zip(sp_fast["start_s"], sp_fast["end_s"])
        ],
    }


def _run_phase_surrogates(
    surr_inputs: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    bin_edges: np.ndarray,
    fs_grid: float,
    n_surrogates: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run ±5–15 s local time-jitter surrogates for fast-spindle respiratory phase locking."""
    surr_hists = np.zeros((n_surrogates, len(bin_edges) - 1), dtype=float)
    surr_z_arr = np.zeros(n_surrogates, dtype=float)
    j_lo, j_hi = int(round(5.0 * fs_grid)), int(round(15.0 * fs_grid))

    for s_i in range(n_surrogates):
        sh_ph = []
        for u_ang, cn2, idx in surr_inputs:
            # Randomly shift each spindle by ±[5, 15] s (destroys breath-phase alignment, keeps slow N2 rate)
            jit = rng.choice([-1, 1], size=len(idx)) * rng.integers(
                j_lo, j_hi + 1, size=len(idx)
            )
            j_idx = np.clip(idx + jit, 0, len(u_ang) - 1)
            j_idx = j_idx[cn2[j_idx]]
            sh_ph.append(u_ang[j_idx])
        cat = np.concatenate(sh_ph)
        cnt, _ = np.histogram(cat, bins=bin_edges)
        exp = len(cat) / (len(bin_edges) - 1)
        surr_hists[s_i] = 100.0 * (cnt - exp) / exp
        # Rayleigh Z = N * PLV^2
        surr_z_arr[s_i] = float(len(cat) * (np.abs(np.mean(np.exp(1j * cat))) ** 2))

    return (
        np.percentile(surr_hists, 5.0, axis=0),
        np.percentile(surr_hists, 95.0, axis=0),
        surr_z_arr,
    )


def compute_edr_spindle_and_swa(
    demo_stem: str = "BB0008_SP2",
    demo_window_s: tuple[float, float] = (5880.0, 5902.0),
    fs_grid: float = 8.0,
    n_surrogates: int = 200,
    hypart_fs: float = 256.0,
) -> dict:
    """Quantify EDR respiratory spindle phase-locking and constant-bpm slow-wave coupling.

    Args:
        demo_stem: Recording stem used for the 22 s raw demo bundle.
        demo_window_s: ``(start_s, end_s)`` window for the raw demo bundle.
        fs_grid: Uniform EDR grid sampling rate in Hz (default 8.0 Hz).
        n_surrogates: Number of ±5–15 s jitter surrogates (default 200).
        hypart_fs: Sampling rate (Hz) of the ``.hypart`` arrays (default 256.0 Hz).

    Returns:
        Dict with ``fast_phases``, ``slow_phases``, Rayleigh stats (``fast_stats``,
        ``slow_stats``, ``bb8_stats``, ``bb9_stats``), 12-bin phase modulation
        arrays, surrogate envelopes, ``epoch_df``, and ``demo`` bundle.
    """
    # Step 1: Initialize collectors across all 14 beat CSVs
    windows = load_bed_wake_windows(BED_WAKE_CSV)
    rng = np.random.default_rng(42)

    fast_ph_by_subj: dict[str, list[np.ndarray]] = {"BB0008": [], "BB0009": []}
    slow_ph_list: list[np.ndarray] = []
    surr_inputs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    ep_rows: list[dict] = []
    demo_bundle = None

    # Step 2: For each night, compute 4 Hz tachogram, P3 sigma envelopes, and clean stage masks
    for stem in discover_ecg_beat_stems():
        # Step 2: Reconstruct 8 Hz EDR and CDF-uniformize respiratory phase over clean N2
        subj = stem.split("_")[0]
        off_s, on_s = windows[stem]
        hyp, art, art_chs = load_hypart(HYPART_DIR / f"{stem}.hypart")
        art_c3 = art[
            :, next(i for i, n in enumerate(art_chs) if n.startswith("ArtiFFT C3-"))
        ]
        duration_s = len(hyp) / float(hypart_fs)

        beats_df = load_ecg_beats_df(
            stem, usecols=("R_peak_s", "R_mV", "S_mV", "RR_ms")
        )
        edr_d = extract_edr_from_beats(beats_df, duration_s=duration_s, fs_grid=fs_grid)
        edr_uv, raw_phase = edr_d["edr_uv"], edr_d["raw_phase"]
        step = int(round(hypart_fs / fs_grid))

        clean_n2 = ((hyp == 2) & (art_c3 == 0))[::step][: len(raw_phase)] & np.isfinite(
            edr_uv
        )
        # CDF-uniformize respiratory phase over clean N2 so asymmetric breath shapes
        # do not create artificial phase clustering under the null hypothesis
        unif_phase = np.full_like(raw_phase, np.nan)
        n_clean = int(np.sum(clean_n2))
        if n_clean > 10:
            unif_phase[clean_n2] = (
                2.0 * np.pi * (stats.rankdata(raw_phase[clean_n2]) / n_clean) - np.pi
            )

        # Step 3: Sample EDR phase at YASA fast/slow spindle midpoints and collect 90 s epochs
        sp_n2 = pd.read_csv(SPINDLES_CSV_DIR / "yasa" / f"{stem}.csv").query(
            "sleep_stage == 'N2'"
        )
        for is_fast, label in (
            (sp_n2["frequency_Hz"] >= FAST_CUTOFF_HZ, "fast"),
            (sp_n2["frequency_Hz"] < FAST_CUTOFF_HZ, "slow"),
        ):
            sub_sp = sp_n2[is_fast]
            mid_s = 0.5 * (
                sub_sp["start_s"].to_numpy(float) + sub_sp["end_s"].to_numpy(float)
            )
            idx = np.clip(np.round(mid_s * fs_grid).astype(int), 0, len(unif_phase) - 1)
            idx = idx[clean_n2[idx]]
            if label == "fast":
                fast_ph_by_subj[subj].append(unif_phase[idx])
                surr_inputs.append((unif_phase, clean_n2, idx))
            else:
                slow_ph_list.append(unif_phase[idx])

        sw_df = load_slow_wave_df(SLOW_WAVES_CSV_DIR / f"{stem}.csv", off_s, on_s)
        sw_mid_s = sw_df["mid_rel_s"].to_numpy(float) + off_s
        ep_rows.extend(
            _collect_edr_epoch_rows(
                stem, subj, off_s, on_s, hyp, hypart_fs, edr_d, sw_mid_s, fs_grid
            )
        )

        if stem == demo_stem:
            demo_bundle = _build_edr_demo_bundle(
                stem, demo_window_s, edr_d, sp_n2, fs_grid
            )

    # Step 4: Bin spindle phase modulation (12 x 30°), run 200 jitter surrogates, and z-score epochs
    fast_all = np.concatenate(fast_ph_by_subj["BB0008"] + fast_ph_by_subj["BB0009"])
    bb8_fast = np.concatenate(fast_ph_by_subj["BB0008"])
    bb9_fast = np.concatenate(fast_ph_by_subj["BB0009"])
    slow_all = np.concatenate(slow_ph_list)

    # 12 equal 30-degree phase bins from -180 to +180 deg
    bin_edges = np.linspace(-np.pi, np.pi, 13)
    bin_centers_deg = np.degrees(0.5 * (bin_edges[:-1] + bin_edges[1:]))

    def _hist_pct(ph_arr: np.ndarray) -> np.ndarray:
        cnt, _ = np.histogram(ph_arr, bins=bin_edges)
        exp = len(ph_arr) / 12.0
        return 100.0 * (cnt - exp) / exp

    surr_lo, surr_hi, surr_z_arr = _run_phase_surrogates(
        surr_inputs, bin_edges, fs_grid, n_surrogates, rng
    )

    # Within-night z-scores and night-mean-centered log10 SWA for Panel D
    epoch_df = pd.DataFrame(ep_rows)
    epoch_df["zn_resp_reg"] = epoch_df.groupby("stem")["resp_reg"].transform(
        safe_zscore
    )
    epoch_df["zn_hr"] = epoch_df.groupby("stem")["hr_bpm"].transform(safe_zscore)
    epoch_df["delta_log10_swa"] = epoch_df["log10_swa"] - epoch_df.groupby("stem")[
        "log10_swa"
    ].transform("mean")
    epoch_df["zn_log_swa"] = epoch_df.groupby("stem")["log10_swa"].transform(
        safe_zscore
    )

    return {
        "fast_phases": fast_all,
        "slow_phases": slow_all,
        "fast_stats": _rayleigh_stats(fast_all),
        "slow_stats": _rayleigh_stats(slow_all),
        "bb8_stats": _rayleigh_stats(bb8_fast),
        "bb9_stats": _rayleigh_stats(bb9_fast),
        "bin_centers_deg": bin_centers_deg,
        "fast_pct": _hist_pct(fast_all),
        "slow_pct": _hist_pct(slow_all),
        "surr_pct_lo": surr_lo,
        "surr_pct_hi": surr_hi,
        "surr_z_arr": surr_z_arr,
        "epoch_df": epoch_df.dropna().reset_index(drop=True),
        "demo": demo_bundle,
    }
