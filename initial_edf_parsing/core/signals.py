"""Shared signal-processing, gap-interpolation, EDF-polarity, and circular-statistics utilities.

Inputs:
    1D/2D NumPy signal arrays (EEG in uV or resampled time series in Hz), boolean masks,
    EDF file paths, and event-phase arrays in radians.
Outputs:
    NamedTuples (`RunSpan`, `GapFillResult`, `CircularSummary`), filtered/interpolated arrays,
    EDF channel polarity sets, and Rayleigh phase-locking statistics dictionaries.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple, Sequence

import numpy as np
import pyedflib
from scipy.signal import butter, hilbert, sosfiltfilt


class RunSpan(NamedTuple):
    """Half-open [start, end) sample-index span of a contiguous True run.

    Attributes:
        start: Inclusive start index (int).
        end: Exclusive end index (int), so duration in samples is `end - start`.
    """

    start: int
    end: int


class GapFillResult(NamedTuple):
    """1D signal after short-gap linear interpolation and its updated validity mask.

    Attributes:
        filled: 1D `float64` array of shape `(n_samples,)` with all NaNs linearly interpolated.
        valid_mask: 1D `bool` array of shape `(n_samples,)`, True where data was originally finite
            or bridged across a short interior gap `<= max_gap_samples`.
    """

    filled: np.ndarray
    valid_mask: np.ndarray


class CircularSummary(NamedTuple):
    """Circular phase-locking summary for an array of phases in radians.

    Attributes:
        pref_deg: Mean resultant angle in degrees (-180 to +180).
        mvl: Mean vector length (0 = uniform around circle, 1 = identical phases).
        upstate_pct: Percentage of phases with `cos(phase) >= 0` (within +/-90 deg of 0 rad).
    """

    pref_deg: float
    mvl: float
    upstate_pct: float


def contiguous_runs(mask: np.ndarray, min_len: int = 1) -> list[RunSpan]:
    """Finds all contiguous True intervals in a 1D boolean mask with length >= `min_len`.

    Args:
        mask: 1D boolean array of shape `(n_samples,)`.
        min_len: Minimum run length in samples to keep.

    Returns:
        List of `RunSpan(start, end)` half-open intervals `[start, end)`.
    """
    # Step 1: Ensure we have a 1D boolean array; return empty list if there are no samples
    arr = np.asarray(mask, dtype=bool)
    if arr.size == 0:
        return []
    # Step 2: Detect rising (+1 = False->True) and falling (-1 = True->False) edges
    # Pad with False at both ends so a run starting at index 0 or ending at N-1 still creates a +1/-1 edge
    edges = np.diff(np.concatenate(([False], arr, [False])).astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    # Step 3: Keep only runs whose sample count (end - start) is at least min_len
    return [RunSpan(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= min_len]


def rolling_nanmean(arr: np.ndarray, win: int = 5) -> np.ndarray:
    """Computes a centered moving average over a 1D array while ignoring NaNs.

    Args:
        arr: 1D numeric array of shape `(n_points,)`.
        win: Window width in samples (centered around each index).

    Returns:
        1D `float64` array of shape `(n_points,)`; entries whose window has only NaNs remain NaN.
    """
    # Step 1: Allocate float64 output filled with NaN (missing) values
    arr_f = np.asarray(arr, dtype=np.float64)
    half = win // 2
    out = np.full_like(arr_f, np.nan, dtype=np.float64)
    # Step 2: Slide centered window [idx - half, idx + half] and average only finite values
    for idx in range(len(arr_f)):
        chunk = arr_f[max(0, idx - half) : min(len(arr_f), idx + half + 1)]
        if np.any(np.isfinite(chunk)):
            out[idx] = float(np.nanmean(chunk))
    return out


def interpolate_short_gaps(
    arr_2d: np.ndarray, valid_mask: np.ndarray, max_gap: int = 2
) -> np.ndarray:
    """Linearly interpolates short interior invalid gaps along axis 0 of a 2D array (e.g. spectrogram epochs).

    Args:
        arr_2d: 2D array of shape `(n_epochs, n_features)` (e.g. PSD power per 30 s epoch).
        valid_mask: 1D boolean array of shape `(n_epochs,)`, True for valid rows.
        max_gap: Maximum gap length (in rows/epochs) to fill; longer gaps remain untouched (NaN).

    Returns:
        Copy of `arr_2d` with interior invalid runs of length `<= max_gap` linearly interpolated.
    """
    # Step 1: Copy input array so we do not mutate the caller's matrix
    out = arr_2d.copy()
    n = len(valid_mask)
    # Step 2: Find every contiguous run of invalid rows (~valid_mask = True means missing/artifact)
    # Only fill interior gaps (s > 0 and e < n) so we never extrapolate past recording boundaries
    for s, e in contiguous_runs(~np.asarray(valid_mask, dtype=bool), min_len=1):
        if s > 0 and e < n and (e - s) <= max_gap:
            # Step 3: Blend linearly between the last clean row before the gap and first clean row after
            left = out[s - 1]
            right = out[e]
            gap = e - s
            for k in range(gap):
                # alpha goes from 1/(gap+1) to gap/(gap+1) across the missing rows
                alpha = (k + 1) / (gap + 1)
                out[s + k] = (1.0 - alpha) * left + alpha * right
    return out


def interpolate_short_nan_gaps_1d(
    arr: np.ndarray,
    max_gap_samples: int,
) -> GapFillResult:
    """Linearly interpolates NaNs in a 1D series and marks only short gaps (`<= max_gap_samples`) as valid.

    Args:
        arr: 1D numeric array of shape `(n_samples,)`, possibly containing NaNs.
        max_gap_samples: Maximum interior NaN-run length (in samples) considered trustworthy after filling.

    Returns:
        `GapFillResult(filled, valid_mask)` where `filled` has all NaNs interpolated for safe
        filtering and `valid_mask` is False inside long gaps (> `max_gap_samples`) and edges.
    """
    # Step 1: Identify finite (non-NaN) samples; if none exist, return zeros and all-False mask
    x = np.asarray(arr, dtype=np.float64)
    n = len(x)
    finite = np.isfinite(x)
    if not np.any(finite):
        return GapFillResult(np.zeros(n, dtype=np.float64), np.zeros(n, dtype=bool))

    # Step 2: Build validity mask — keep originally finite samples plus short interior gaps (<= max_gap_samples)
    valid = finite.copy()
    for span in contiguous_runs(~finite, min_len=1):
        if span.start > 0 and span.end < n and (span.end - span.start) <= max_gap_samples:
            valid[span.start : span.end] = True

    # Step 3: Linearly interpolate every NaN across the whole array so zero-phase filters do not fail
    idx = np.arange(n)
    filled = np.interp(idx, idx[finite], x[finite])
    return GapFillResult(filled, valid)


def bandpass_sos(
    signal: np.ndarray,
    fs: float,
    band: tuple[float, float],
    order: int = 4,
) -> np.ndarray:
    """Applies a zero-phase Butterworth bandpass filter using second-order sections (SOS).

    Args:
        signal: 1D signal array of shape `(n_samples,)`.
        fs: Sampling rate in Hz.
        band: `(low_hz, high_hz)` cutoff frequencies in Hz.
        order: Butterworth filter order (default: 4).

    Returns:
        Filtered 1D array of shape `(n_samples,)` with zero phase distortion (`sosfiltfilt`).
    """
    sos = butter(order, band, btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal)


def hilbert_envelope(
    signal: np.ndarray,
    fs: float,
    band: tuple[float, float],
    order: int = 4,
) -> np.ndarray:
    """Computes the instantaneous amplitude envelope of a bandpass-filtered signal via Hilbert transform.

    Args:
        signal: 1D signal array of shape `(n_samples,)`.
        fs: Sampling rate in Hz.
        band: `(low_hz, high_hz)` passband in Hz.
        order: Butterworth filter order (default: 4).

    Returns:
        1D non-negative amplitude envelope `|analytic_signal|` of shape `(n_samples,)`.
    """
    return np.abs(hilbert(bandpass_sos(signal, fs, band, order=order)))


def get_edf_inverted_channels(
    edf_path: Path | str, channels: Sequence[str]
) -> set[str]:
    """Checks EDF signal headers to detect channels stored with inverted (negative-up) polarity.

    Args:
        edf_path: Path to the `.edf` recording file.
        channels: Channel names to inspect.

    Returns:
        Set of channel names where `physical_max < physical_min` in the EDF header.
    """
    inverted: set[str] = set()
    with pyedflib.EdfReader(str(edf_path)) as edf:
        labels = edf.getSignalLabels()
        for ch in channels:
            if ch in labels:
                h = edf.getSignalHeader(labels.index(ch))
                # EDF convention: physical_max < physical_min indicates inverted voltage polarity
                if float(h["physical_max"]) < float(h["physical_min"]):
                    inverted.add(ch)
    return inverted


def is_edf_inverted(edf_path: Path | str, channel: str) -> bool:
    """Returns True when the EDF header stores negative-up polarity for `channel`."""
    return channel in get_edf_inverted_channels(edf_path, [channel])


def rayleigh_stats(phases: np.ndarray) -> dict:
    """Computes circular uniformity statistics (Rayleigh test) for an array of phases in radians.

    Args:
        phases: 1D array of phase angles in radians (NaNs ignored).

    Returns:
        Dict with keys `'n'` (sample count), `'plv'` (phase-locking value / mean vector length),
        `'z'` (Rayleigh test statistic `n * plv^2`), `'p'` (approximate p-value `exp(-z)`),
        and `'pref_deg'` (preferred phase angle in degrees).
    """
    # Step 1: Drop NaN/infinite phase angles
    ph = np.asarray(phases, dtype=np.float64)
    ph = ph[np.isfinite(ph)]
    n = len(ph)
    if n == 0:
        return {"n": 0, "plv": np.nan, "z": np.nan, "p": np.nan, "pref_deg": np.nan}
    # Step 2: Average unit vectors exp(i * phase) on the complex plane to get mean vector length (PLV)
    z_vec = np.mean(np.exp(1j * ph))
    plv = float(np.abs(z_vec))
    # Step 3: Compute Rayleigh Z = n * PLV^2 and approximate p-value = exp(-Z)
    z_stat = float(n * (plv**2))
    return {
        "n": int(n),
        "plv": plv,
        "z": z_stat,
        "p": float(np.exp(-z_stat)),
        "pref_deg": float(np.degrees(np.angle(z_vec))),
    }


def circular_summary(phases_rad: np.ndarray) -> CircularSummary:
    """Computes preferred angle, mean vector length, and up-state percentage for radian phases.

    Args:
        phases_rad: 1D array of phase angles in radians (NaNs ignored).

    Returns:
        `CircularSummary(pref_deg, mvl, upstate_pct)`.
    """
    # Step 1: Keep only finite radian phases
    ph = phases_rad[np.isfinite(phases_rad)]
    if ph.size == 0:
        return CircularSummary(np.nan, np.nan, np.nan)
    # Step 2: Average unit vectors exp(i * phase) to find preferred direction and concentration (MVL)
    z = np.mean(np.exp(1j * ph))
    # Step 3: Return rounded angle (deg), MVL (0..1), and % of phases on the positive-cosine half ([-90, +90] deg)
    return CircularSummary(
        pref_deg=round(float(np.degrees(np.angle(z))), 2),
        mvl=round(float(np.abs(z)), 4),
        upstate_pct=round(float(np.mean(np.cos(ph) >= 0.0) * 100.0), 2),
    )
