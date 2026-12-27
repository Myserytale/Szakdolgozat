"""YASA spindle detection and slow-wave phase / ndPAC coupling matching."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import yasa

from initial_edf_parsing.core.constants import STAGE_NAMES

SPINDLE_BAND = (11.0, 16.0)


def ndpac_tier(val: float, has_sw: bool) -> str:
    """Classifies ndPAC coupling strength into categorical tiers."""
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
    """Runs YASA `spindles_detect` across the full recording and matches overlapping SWs."""
    cols = [
        "Start", "End", "Duration", "Peak", "Frequency", "Stage",
        "SleepStage", "SWPhase", "coupled_sw_idx", "ndPAC",
    ]
    clean_hyp = np.asarray(hyp, dtype=np.int16).copy()
    clean_hyp[art_mask] = -1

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
        if i1 <= i0 or np.any(art_mask[i0:i1]):
            continue

        peak_idx = i0 + int(np.argmax(sp_env[i0:i1]))
        peak_s = peak_idx / float(fs)
        phase_rad = float(sw_phase[peak_idx])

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
