"""Shared N2 bout extraction, detrending, circular-shift surrogate, and CCF utilities.

Inputs
------
- `outputs/coupling_dataset/timeseries_{bin_sec}s.csv` (1 s, 5 s, or 10 s uniform grids).

Outputs
-------
- Contiguous N2 bout DataFrames labeled with `bout_id`.
- `DetrendedSeries`, `AlignedBout`, and `CCFResult` dataclasses for clean within-bout
  cross-correlation and circular-shift surrogate testing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from initial_edf_parsing.core.paths import COUPLING_DATASET_DIR


@dataclass(frozen=True)
class DetrendedSeries:
    """Detrended and z-scored 1D series with finite-sample mask.

    Attributes
    ----------
    values : np.ndarray
        1D float64 array of length `N` (mean 0, SD 1 over valid entries; 0.0 at invalid entries).
    valid_mask : np.ndarray
        1D boolean array of length `N` (True where the original sample was finite).
    """

    values: np.ndarray
    valid_mask: np.ndarray


@dataclass(frozen=True)
class AlignedBout:
    """Detrended EEG and cardiac arrays for one contiguous N2 bout.

    Attributes
    ----------
    eeg_values : np.ndarray
        1D float64 detrended/z-scored EEG series (length `N`).
    eeg_valid : np.ndarray
        1D bool mask of finite EEG samples (length `N`).
    cardiac_values : np.ndarray
        1D float64 detrended/z-scored cardiac series (length `N`).
    cardiac_valid : np.ndarray
        1D bool mask of finite cardiac samples (length `N`).
    """

    eeg_values: np.ndarray
    eeg_valid: np.ndarray
    cardiac_values: np.ndarray
    cardiac_valid: np.ndarray


@dataclass(frozen=True)
class CCFResult:
    """Pooled cross-correlation curve and median contributing sample pairs.

    Attributes
    ----------
    correlations : np.ndarray
        1D float64 array of Pearson r(lag) values (same length as `lags`, NaN if underpowered).
    median_pairs : int
        Median number of valid sample pairs across lags.
    """

    correlations: np.ndarray
    median_pairs: int


def label_n2_bouts(df: pd.DataFrame, stage_code: int = 2) -> pd.DataFrame:
    """Sort by `(recording_id, t_start_s)`, assign contiguous `bout_id`, and keep `stage_code`.

    Parameters
    ----------
    df : pd.DataFrame
        Timeseries table containing `recording_id`, `t_start_s`, and `stage_code`.
    stage_code : int, optional
        Sleep stage integer code to isolate (default: 2 for N2).

    Returns
    -------
    pd.DataFrame
        Filtered copy containing only rows in `stage_code`, each labeled with a unique
        contiguous `bout_id` integer (resets whenever stage or recording changes).
    """
    # Step 1: Sort chronologically within each recording so contiguous bouts are adjacent
    sorted_df = df.sort_values(["recording_id", "t_start_s"]).reset_index(drop=True)
    # Step 2: Mark target sleep stage rows and increment bout_id whenever stage or recording changes
    is_stage = sorted_df["stage_code"] == stage_code
    bout_change = is_stage.ne(is_stage.shift(1)) | sorted_df["recording_id"].ne(
        sorted_df["recording_id"].shift(1)
    )
    sorted_df["bout_id"] = bout_change.cumsum()
    # Step 3: Return only rows belonging to the target stage
    return sorted_df.loc[is_stage].copy()


def load_n2_bouts(
    bin_sec: int,
    min_bout_sec: int,
    *,
    usecols: Sequence[str] | None = None,
    stage_code: int = 2,
) -> pd.DataFrame:
    """Load `timeseries_{bin_sec}s.csv`, assign N2 `bout_id`, and filter bouts >= `min_bout_sec`.

    Parameters
    ----------
    bin_sec : int
        Grid bin width in seconds (1, 5, or 10).
    min_bout_sec : int
        Minimum contiguous bout duration in seconds.
    usecols : Sequence[str] | None, optional
        Subset of CSV columns to load for memory efficiency.
    stage_code : int, optional
        Target sleep stage code (default: 2 for N2).

    Returns
    -------
    pd.DataFrame
        Filtered N2 bout table with `bout_id` column.
    """
    # Step 1: Load the uniform timeseries CSV and label contiguous N2 bouts
    ts_path = COUPLING_DATASET_DIR / f"timeseries_{bin_sec}s.csv"
    df = pd.read_csv(ts_path, usecols=list(usecols) if usecols is not None else None)
    n2 = label_n2_bouts(df, stage_code=stage_code)
    # Step 2: Keep only bouts at least `min_bout_sec` long (converted to bin count)
    min_bins = max(int(np.ceil(min_bout_sec / bin_sec)), 1)
    bout_sizes = n2.groupby("bout_id")["bout_id"].transform("size")
    return n2.loc[bout_sizes >= min_bins].copy()


def detrend_bout_zscore(
    arr: np.ndarray,
    *,
    method: str = "linear",
    ma_bins: int | None = None,
    min_valid: int = 12,
) -> DetrendedSeries | None:
    """Detrend (`linear` or `moving_avg`) and z-score finite entries; zero-fill NaNs.

    Parameters
    ----------
    arr : np.ndarray
        1D float array for a single N2 bout (may contain NaNs from artifact masking).
    method : {"linear", "moving_avg"}, optional
        Detrending strategy: straight-line fit or centered moving-average subtraction.
    ma_bins : int | None, optional
        Window size in bins when `method="moving_avg"` (e.g., 25 bins for 120 s at 5 s/bin).
    min_valid : int, optional
        Minimum number of finite samples required to accept the bout.

    Returns
    -------
    DetrendedSeries | None
        Z-scored residuals (0.0 at NaN positions) + boolean valid mask, or None if too few
        valid samples or near-zero variance.
    """
    # Step 1: Identify finite samples (True = valid, False = NaN/artifact gap)
    valid = np.isfinite(arr)
    # Step 2: Remove slow trend (either straight-line fit or centered rolling mean)
    if method == "linear":
        if int(np.sum(valid)) < min_valid:
            return None
        t_idx = np.flatnonzero(valid).astype(float)
        vals = arr[valid].astype(float)
        # Fit y = slope * t + intercept on valid samples only and take residuals
        slope, intercept = np.polyfit(t_idx, vals, 1)
        resid = vals - (slope * t_idx + intercept)
    elif method == "moving_avg":
        if ma_bins is None:
            raise ValueError("ma_bins must be provided when method='moving_avg'.")
        if int(np.sum(valid)) < max(min_valid, ma_bins // 2):
            return None
        # Centered rolling mean ignores NaNs so slow >2 min trends are removed smoothly
        trend = (
            pd.Series(arr)
            .rolling(ma_bins, center=True, min_periods=1)
            .mean()
            .to_numpy(dtype=float)
        )
        resid = (arr - trend)[valid]
        resid = resid - float(np.mean(resid))
    else:
        raise ValueError(f"Unknown detrend method: {method!r}")

    # Step 3: Z-score the residuals (mean 0, SD 1) and zero-fill NaN positions
    sd = float(np.std(resid))
    if sd <= 1e-9:
        return None
    # Zero-fill NaNs so dot products in pooled_bout_ccf only accumulate valid-sample pairs
    out = np.zeros(len(arr), dtype=float)
    out[valid] = resid / sd
    return DetrendedSeries(values=out, valid_mask=valid)


def random_bout_shift(
    length: int, min_shift_target: int, rng: np.random.Generator
) -> int:
    """Draw a within-bout circular shift offset excluding near-zero lags.

    Parameters
    ----------
    length : int
        Number of bins in the bout.
    min_shift_target : int
        Desired minimum circular shift in bins (e.g., 30 s / 5 s = 6 bins).
    rng : np.random.Generator
        NumPy random generator for reproducibility.

    Returns
    -------
    int
        Integer shift in `[min_shift, length - min_shift]` (clamped for short bouts).
    """
    min_shift = max(1, min(min_shift_target, length // 4))
    hi_shift = length - min_shift
    if hi_shift >= min_shift:
        return int(rng.integers(min_shift, hi_shift + 1))
    return int(rng.integers(1, length))


def pooled_bout_ccf(
    prepared_bouts: list[AlignedBout],
    lags: np.ndarray,
    *,
    min_bout_pairs: int = 10,
    min_total_pairs: int = 20,
) -> CCFResult:
    """Compute pooled normalized CCF `r(lag) = corr(EEG(t), Cardiac(t + lag))` across bouts.

    Sign convention: `lag > 0` compares EEG at time `t` with Cardiac at future time `t + lag`
    (so a peak at `lag > 0` means EEG changes *lead* cardiac changes).

    Parameters
    ----------
    prepared_bouts : list[AlignedBout]
        List of detrended/z-scored N2 bouts for one recording.
    lags : np.ndarray
        1D integer array of lag offsets in bins (negative = cardiac leads, positive = EEG leads).
    min_bout_pairs : int, optional
        Minimum overlapping valid pairs required for a single bout to contribute at a lag.
    min_total_pairs : int, optional
        Minimum total overlapping valid pairs across all bouts to report a correlation.

    Returns
    -------
    CCFResult
        Pooled Pearson correlation at each lag and median contributing pair count.
    """
    # Step 1: Accumulate numerator (sum of x*y) and denominators (sum of x^2, y^2) across all bouts
    num = np.zeros(len(lags), dtype=float)
    ss_x = np.zeros(len(lags), dtype=float)
    ss_y = np.zeros(len(lags), dtype=float)
    n_pairs = np.zeros(len(lags), dtype=int)

    # Step 2: Slide each bout by every lag and sum over jointly valid (non-NaN) timepoints
    for bout in prepared_bouts:
        n_len = len(bout.eeg_values)
        for li, lag in enumerate(lags):
            if lag >= 0:
                if lag >= n_len:
                    continue
                # Positive lag: align EEG[0 : N-lag] with future Cardiac[lag : N]
                xa = bout.eeg_values[: n_len - lag]
                ma = bout.eeg_valid[: n_len - lag]
                yb = bout.cardiac_values[lag:]
                mb = bout.cardiac_valid[lag:]
            else:
                if -lag >= n_len:
                    continue
                # Negative lag: align EEG[-lag : N] with earlier Cardiac[0 : N+lag]
                xa = bout.eeg_values[-lag:]
                ma = bout.eeg_valid[-lag:]
                yb = bout.cardiac_values[: n_len + lag]
                mb = bout.cardiac_valid[: n_len + lag]

            # Only include timepoints where both EEG and cardiac values are finite
            joint = ma & mb
            cnt = int(np.sum(joint))
            if cnt < min_bout_pairs:
                continue
            xv = xa[joint]
            yv = yb[joint]
            # Accumulate cross-product and sum-of-squares across bouts for pooled Pearson r
            num[li] += float(np.dot(xv, yv))
            ss_x[li] += float(np.dot(xv, xv))
            ss_y[li] += float(np.dot(yv, yv))
            n_pairs[li] += cnt

    # Step 3: Normalize pooled cross-products into Pearson correlation r(lag) in [-1, +1]
    denom = np.sqrt(ss_x * ss_y)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where((denom > 1e-12) & (n_pairs >= min_total_pairs), num / denom, np.nan)
    med_pairs = int(np.median(n_pairs)) if np.any(n_pairs > 0) else 0
    return CCFResult(correlations=r, median_pairs=med_pairs)
