"""Shared signal-processing, gap-interpolation, EDF-polarity, and circular-statistics utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pyedflib
from scipy.signal import butter, hilbert, sosfiltfilt


def contiguous_runs(mask: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    """Returns half-open (start, end) runs where boolean `mask` is True with length >= `min_len`."""
    arr = np.asarray(mask, dtype=bool)
    if arr.size == 0:
        return []
    edges = np.diff(np.concatenate(([False], arr, [False])).astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= min_len]


def rolling_nanmean(arr: np.ndarray, win: int = 5) -> np.ndarray:
    """Centered rolling mean ignoring NaN values."""
    arr_f = np.asarray(arr, dtype=np.float64)
    half = win // 2
    out = np.full_like(arr_f, np.nan, dtype=np.float64)
    for idx in range(len(arr_f)):
        chunk = arr_f[max(0, idx - half) : min(len(arr_f), idx + half + 1)]
        if np.any(np.isfinite(chunk)):
            out[idx] = float(np.nanmean(chunk))
    return out


def interpolate_short_gaps(
    arr_2d: np.ndarray, valid_mask: np.ndarray, max_gap: int = 2
) -> np.ndarray:
    """Linearly interpolates interior invalid runs of length <= `max_gap` along axis 0."""
    out = arr_2d.copy()
    n = len(valid_mask)
    for s, e in contiguous_runs(~np.asarray(valid_mask, dtype=bool), min_len=1):
        if s > 0 and e < n and (e - s) <= max_gap:
            left = out[s - 1]
            right = out[e]
            gap = e - s
            for k in range(gap):
                alpha = (k + 1) / (gap + 1)
                out[s + k] = (1.0 - alpha) * left + alpha * right
    return out


def interpolate_short_nan_gaps_1d(
    arr: np.ndarray,
    max_gap_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly fills NaN gaps up to `max_gap_samples`; returns `(filled, valid_mask)`."""
    x = np.asarray(arr, dtype=np.float64)
    n = len(x)
    finite = np.isfinite(x)
    if not np.any(finite):
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=bool)

    valid = finite.copy()
    for s, e in contiguous_runs(~finite, min_len=1):
        if s > 0 and e < n and (e - s) <= max_gap_samples:
            valid[s:e] = True

    idx = np.arange(n)
    filled = np.interp(idx, idx[finite], x[finite])
    return filled, valid


def bandpass_sos(
    signal: np.ndarray,
    fs: float,
    band: tuple[float, float],
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth SOS bandpass filter."""
    sos = butter(order, band, btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal)


def hilbert_envelope(
    signal: np.ndarray,
    fs: float,
    band: tuple[float, float],
    order: int = 4,
) -> np.ndarray:
    """Instantaneous amplitude envelope (|analytic signal|) in `band`."""
    return np.abs(hilbert(bandpass_sos(signal, fs, band, order=order)))


def get_edf_inverted_channels(
    edf_path: Path | str, channels: Sequence[str]
) -> set[str]:
    """Returns subset of `channels` whose EDF header stores negative-up polarity."""
    inverted: set[str] = set()
    with pyedflib.EdfReader(str(edf_path)) as edf:
        labels = edf.getSignalLabels()
        for ch in channels:
            if ch in labels:
                h = edf.getSignalHeader(labels.index(ch))
                if float(h["physical_max"]) < float(h["physical_min"]):
                    inverted.add(ch)
    return inverted


def is_edf_inverted(edf_path: Path | str, channel: str) -> bool:
    """Returns True when the EDF header stores negative-up polarity for `channel`."""
    return channel in get_edf_inverted_channels(edf_path, [channel])


def rayleigh_stats(phases: np.ndarray) -> dict:
    """Computes circular mean angle, PLV, Rayleigh Z, and p-value."""
    ph = np.asarray(phases, dtype=np.float64)
    ph = ph[np.isfinite(ph)]
    n = len(ph)
    if n == 0:
        return {"n": 0, "plv": np.nan, "z": np.nan, "p": np.nan, "pref_deg": np.nan}
    z_vec = np.mean(np.exp(1j * ph))
    plv = float(np.abs(z_vec))
    z_stat = float(n * (plv**2))
    return {
        "n": int(n),
        "plv": plv,
        "z": z_stat,
        "p": float(np.exp(-z_stat)),
        "pref_deg": float(np.degrees(np.angle(z_vec))),
    }


def circular_summary(phases_rad: np.ndarray) -> tuple[float, float, float]:
    """Returns `(pref_deg, mvl, upstate_pct)` for an array of phases in radians."""
    ph = phases_rad[np.isfinite(phases_rad)]
    if ph.size == 0:
        return np.nan, np.nan, np.nan
    z = np.mean(np.exp(1j * ph))
    return (
        round(float(np.degrees(np.angle(z))), 2),
        round(float(np.abs(z)), 4),
        round(float(np.mean(np.cos(ph) >= 0.0) * 100.0), 2),
    )
