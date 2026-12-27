"""Shared N2 bout extraction, detrending, circular-shift surrogate, and CCF utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from initial_edf_parsing.core.paths import COUPLING_DATASET_DIR


@dataclass(frozen=True)
class DetrendedSeries:
    """Detrended and z-scored 1D series with finite-sample mask."""

    values: np.ndarray
    valid_mask: np.ndarray


@dataclass(frozen=True)
class AlignedBout:
    """Detrended EEG and cardiac arrays for one contiguous N2 bout."""

    eeg_values: np.ndarray
    eeg_valid: np.ndarray
    cardiac_values: np.ndarray
    cardiac_valid: np.ndarray


@dataclass(frozen=True)
class CCFResult:
    """Pooled cross-correlation curve and median contributing sample pairs."""

    correlations: np.ndarray
    median_pairs: int


def label_n2_bouts(df: pd.DataFrame, stage_code: int = 2) -> pd.DataFrame:
    """Sorts by `(recording_id, t_start_s)`, assigns contiguous `bout_id`, and keeps `stage_code`."""
    sorted_df = df.sort_values(["recording_id", "t_start_s"]).reset_index(drop=True)
    is_stage = sorted_df["stage_code"] == stage_code
    bout_change = is_stage.ne(is_stage.shift(1)) | sorted_df["recording_id"].ne(
        sorted_df["recording_id"].shift(1)
    )
    sorted_df["bout_id"] = bout_change.cumsum()
    return sorted_df.loc[is_stage].copy()


def load_n2_bouts(
    bin_sec: int,
    min_bout_sec: int,
    *,
    usecols: Sequence[str] | None = None,
    stage_code: int = 2,
) -> pd.DataFrame:
    """Loads `timeseries_{bin_sec}s.csv`, assigns N2 `bout_id`, and filters bouts >= `min_bout_sec`."""
    ts_path = COUPLING_DATASET_DIR / f"timeseries_{bin_sec}s.csv"
    df = pd.read_csv(ts_path, usecols=list(usecols) if usecols is not None else None)
    n2 = label_n2_bouts(df, stage_code=stage_code)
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
    """Detrends (`linear` or `moving_avg`) and z-scores finite entries; zero-fills NaNs + valid mask."""
    valid = np.isfinite(arr)
    if method == "linear":
        if int(np.sum(valid)) < min_valid:
            return None
        t_idx = np.flatnonzero(valid).astype(float)
        vals = arr[valid].astype(float)
        slope, intercept = np.polyfit(t_idx, vals, 1)
        resid = vals - (slope * t_idx + intercept)
    elif method == "moving_avg":
        if ma_bins is None:
            raise ValueError("ma_bins must be provided when method='moving_avg'.")
        if int(np.sum(valid)) < max(min_valid, ma_bins // 2):
            return None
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

    sd = float(np.std(resid))
    if sd <= 1e-9:
        return None
    out = np.zeros(len(arr), dtype=float)
    out[valid] = resid / sd
    return DetrendedSeries(values=out, valid_mask=valid)


def random_bout_shift(
    length: int, min_shift_target: int, rng: np.random.Generator
) -> int:
    """Draws a within-bout circular shift offset excluding near-zero lags."""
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
    """Computes pooled normalized CCF r(lag) = corr(EEG(t), Cardiac(t + lag)) across bouts."""
    num = np.zeros(len(lags), dtype=float)
    ss_x = np.zeros(len(lags), dtype=float)
    ss_y = np.zeros(len(lags), dtype=float)
    n_pairs = np.zeros(len(lags), dtype=int)

    for bout in prepared_bouts:
        n_len = len(bout.eeg_values)
        for li, lag in enumerate(lags):
            if lag >= 0:
                if lag >= n_len:
                    continue
                xa = bout.eeg_values[: n_len - lag]
                ma = bout.eeg_valid[: n_len - lag]
                yb = bout.cardiac_values[lag:]
                mb = bout.cardiac_valid[lag:]
            else:
                if -lag >= n_len:
                    continue
                xa = bout.eeg_values[-lag:]
                ma = bout.eeg_valid[-lag:]
                yb = bout.cardiac_values[: n_len + lag]
                mb = bout.cardiac_valid[: n_len + lag]

            joint = ma & mb
            cnt = int(np.sum(joint))
            if cnt < min_bout_pairs:
                continue
            xv = xa[joint]
            yv = yb[joint]
            num[li] += float(np.dot(xv, yv))
            ss_x[li] += float(np.dot(xv, xv))
            ss_y[li] += float(np.dot(yv, yv))
            n_pairs[li] += cnt

    denom = np.sqrt(ss_x * ss_y)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where((denom > 1e-12) & (n_pairs >= min_total_pairs), num / denom, np.nan)
    med_pairs = int(np.median(n_pairs)) if np.any(n_pairs > 0) else 0
    return CCFResult(correlations=r, median_pairs=med_pairs)
