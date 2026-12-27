"""YASA spindle detection and slow-wave phase / ndPAC coupling matching.

Inputs
------
- 1D preprocessed EEG signal array (uV, typically 256 Hz, positive-up polarity).
- Sample-aligned hypnogram (integer stage codes) and boolean artifact mask.
- Pre-detected YASA slow-wave table (`df_sw` with `Start`, `End`, `NegPeak`, `ndPAC`).
- Precomputed Hilbert sigma envelope (`sp_env`) and 0.3–1.5 Hz slow-wave phase (`sw_phase`).

Outputs
-------
- `ndpac_tier`: categorical coupling strength label ("No SW", "None", "Weak", "Moderate", "Strong").
- `detect_yasa_spindles_with_sw_coupling`: DataFrame of clean spindles with matched SW phase & ndPAC.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import yasa

from initial_edf_parsing.core.constants import STAGE_NAMES

# Standard 11–16 Hz sigma band used by YASA to detect sleep spindles
SPINDLE_BAND = (11.0, 16.0)


def ndpac_tier(val: float, has_sw: bool) -> str:
    """Classify normalized direct phase-amplitude coupling (ndPAC) into a readable tier.

    Parameters
    ----------
    val : float
        ndPAC coupling strength (dimensionless, >= 0.0) from YASA `sw_detect(..., coupling=True)`.
    has_sw : bool
        True if the spindle overlapped a detected slow wave.

    Returns
    -------
    str
        One of `"No SW"`, `"Strong"` (>= 0.40), `"Moderate"` (>= 0.25), `"Weak"` (> 0), or `"None"`.
    """
    if not has_sw:
        return "No SW"
    if val >= 0.40:
        return "Strong"
    if val >= 0.25:
        return "Moderate"
    if val > 0.0:
        return "Weak"
    return "None"


def detect_yasa_spindles_with_sw_coupling(
    signal: np.ndarray,
    fs: int,
    channel: str,
    hyp: np.ndarray,
    art_mask: np.ndarray,
    stages: tuple[int, ...],
    freq_broad: tuple[int, int],
    sp_env: np.ndarray,
    sw_phase: np.ndarray,
    df_sw: pd.DataFrame,
) -> pd.DataFrame:
    """Detect clean YASA spindles and match each to its overlapping slow wave, phase, and ndPAC.

    Parameters
    ----------
    signal : np.ndarray
        1D EEG trace in uV (shape `(n_samples,)`, float64, positive-up polarity).
    fs : int
        Sampling rate in Hz (e.g., 256).
    channel : str
        EEG channel label (e.g., `"C3"`).
    hyp : np.ndarray
        1D sample-aligned integer sleep-stage hypnogram (shape `(n_samples,)`).
    art_mask : np.ndarray
        1D boolean array where True marks artifact samples to exclude (shape `(n_samples,)`).
    stages : tuple[int, ...]
        Sleep stage codes to include in YASA detection (e.g., `(2, 3, 4)` for NREM).
    freq_broad : tuple[int, int]
        Broadband denominator range in Hz for YASA relative sigma power (e.g., `(4, 30)`).
    sp_env : np.ndarray
        1D Hilbert amplitude envelope of the 11–16 Hz sigma band in uV (shape `(n_samples,)`).
    sw_phase : np.ndarray
        1D Hilbert instantaneous phase of the 0.3–1.5 Hz slow-wave trace in radians `[-pi, pi]`.
    df_sw : pd.DataFrame
        Slow-wave summary table from YASA with columns `Start`, `End`, `NegPeak` (s), and `ndPAC`.

    Returns
    -------
    pd.DataFrame
        One row per artifact-free spindle with columns:
        `Start`, `End`, `Duration`, `Peak` (s), `Frequency` (Hz), `Stage` (int),
        `SleepStage` (str), `SWPhase` (rad), `coupled_sw_idx` (int, -1 if none), `ndPAC` (float).
    """
    cols = [
        "Start", "End", "Duration", "Peak", "Frequency", "Stage",
        "SleepStage", "SWPhase", "coupled_sw_idx", "ndPAC",
    ]

    # Mask artifact samples as stage -1 so YASA skips them during threshold estimation
    clean_hyp = np.asarray(hyp, dtype=np.int16).copy()
    clean_hyp[art_mask] = -1

    # Run YASA spindle detection; suppress benign divide-by-zero warnings on flat segments
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="invalid value encountered in divide",
            category=RuntimeWarning,
        )
        sp = yasa.spindles_detect(
            signal,
            sf=fs,
            ch_names=[channel],
            hypno=clean_hyp,
            include=stages,
            freq_sp=SPINDLE_BAND,
            freq_broad=freq_broad,
        )

    if sp is None:
        return pd.DataFrame(columns=cols)
    df_sp = sp.summary()
    if df_sp is None or df_sp.empty:
        return pd.DataFrame(columns=cols)

    # Extract NumPy arrays of slow-wave boundaries once for fast vectorized interval lookup
    n_samples = len(art_mask)
    sw_starts = df_sw["Start"].to_numpy(float) if not df_sw.empty else np.empty(0)
    sw_ends = df_sw["End"].to_numpy(float) if not df_sw.empty else np.empty(0)
    sw_negs = df_sw["NegPeak"].to_numpy(float) if not df_sw.empty else np.empty(0)
    sw_ndpac = df_sw["ndPAC"].to_numpy(float) if not df_sw.empty else np.empty(0)

    rows = []
    for _, r in df_sp.iterrows():
        s_s = float(r["Start"])
        e_s = float(r["End"])
        i0 = max(0, int(round(s_s * fs)))
        i1 = min(n_samples, int(round(e_s * fs)))
        # Reject any spindle that touches an artifact sample or has an empty span
        if i1 <= i0 or np.any(art_mask[i0:i1]):
            continue

        # Pin the spindle peak to the maximum of the continuous 11–16 Hz Hilbert envelope
        # and sample the slow-wave phase (rad) at that exact peak sample
        peak_idx = i0 + int(np.argmax(sp_env[i0:i1]))
        peak_s = peak_idx / float(fs)
        phase_rad = float(sw_phase[peak_idx])

        # Match to a slow wave whose [Start, End] window contains this spindle's peak;
        # if multiple slow waves overlap, choose the one with the closest NegPeak
        sw_idx = -1
        ndpac = 0.0
        if len(sw_starts):
            hits = np.flatnonzero((sw_starts <= peak_s) & (sw_ends >= peak_s))
            if len(hits):
                best = hits[int(np.argmin(np.abs(sw_negs[hits] - peak_s)))]
                sw_idx = int(best)
                ndpac = float(sw_ndpac[sw_idx])

        stg = int(r["Stage"]) if "Stage" in r and np.isfinite(r["Stage"]) else -1
        rows.append(
            {
                "Start": s_s,
                "End": e_s,
                "Duration": e_s - s_s,
                "Peak": peak_s,
                "Frequency": float(r["Frequency"]),
                "Stage": stg,
                "SleepStage": STAGE_NAMES.get(stg, str(stg)),
                "SWPhase": phase_rad,
                "coupled_sw_idx": sw_idx,
                "ndPAC": ndpac,
            }
        )

    return pd.DataFrame(rows, columns=cols)
