"""Shared CSV dataset loaders for ECG beat tables, hypnograms, spindles, and slow waves.

Inputs:
    Derived CSV files in `outputs/ecg_morphology_csv/`, `outputs/ecg_csv/`,
    `outputs/spindles_csv/`, and `outputs/slow_waves_csv/`.
Outputs:
    Pandas DataFrames or 1D NumPy hypnogram arrays filtered to [Lights-Off, Lights-On].
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from initial_edf_parsing.core.paths import ECG_HYP_CSV, ECG_MORPHOLOGY_CSV_DIR


def discover_ecg_beat_stems(beats_dir: Path = ECG_MORPHOLOGY_CSV_DIR) -> list[str]:
    """Lists all recording stems (e.g. 'BB0008_SP2') that have an exported ECG beat CSV.

    Args:
        beats_dir: Directory containing per-recording `<stem>.csv` beat tables.

    Returns:
        Sorted list of recording stem strings without `.csv` extension.
    """
    return sorted(p.stem for p in beats_dir.glob("*.csv"))


def load_ecg_beats_df(
    stem: str,
    usecols: list[str] | tuple[str, ...] | None = None,
    beats_dir: Path = ECG_MORPHOLOGY_CSV_DIR,
) -> pd.DataFrame:
    """Loads per-beat ECG morphology features for one recording from CSV.

    Args:
        stem: Recording stem (e.g. 'BB0008_SP2').
        usecols: Optional subset of column names to read (speeds up large CSV reads).
        beats_dir: Directory containing `<stem>.csv` beat tables.

    Returns:
        DataFrame with one row per detected heartbeat (times in seconds, amplitudes in mV, intervals in ms).
    """
    csv_path = beats_dir / f"{stem}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Beat CSV not found: {csv_path}. Run export_ecg_morphology_csv.py first."
        )
    return pd.read_csv(csv_path, usecols=list(usecols) if usecols is not None else None)


def load_hypnogram_from_ecg_csv(ecg_df: pd.DataFrame, stem: str) -> np.ndarray:
    """Reconstructs a 1 Hz Lights-Off -> Lights-On sleep-stage array from the run-length-encoded ECG CSV.

    Args:
        ecg_df: Preloaded summary DataFrame containing columns `subject`, `sp`, `hypno`, `length`.
        stem: Recording stem in '<SUBJECT>_SP<N>' format (e.g. 'BB0008_SP2').

    Returns:
        1D `int16` NumPy array of sleep-stage codes sampled at 1 Hz (1 value per second).
    """
    # Step 1: Parse recording stem 'BB0008_SP2' into subject='BB0008' and night number sp=2
    subj, sp_str = stem.split("_SP")
    sub = ecg_df[(ecg_df["subject"] == subj) & (ecg_df["sp"] == int(sp_str))]
    if sub.empty:
        raise ValueError(f"No hypnogram rows for {stem} in {ECG_HYP_CSV}")
    # Step 2: Expand each contiguous stage bout by repeating `hypno` for `length` seconds (1 Hz output)
    return np.repeat(
        sub["hypno"].to_numpy(dtype=np.int16),
        sub["length"].to_numpy(dtype=int),
    )


def filter_events_to_window(
    df: pd.DataFrame, start_col: str, end_col: str, off_s: float, on_s: float
) -> pd.DataFrame:
    """Filters an event table to [off_s, on_s] and adds relative time columns from Lights-Off.

    Args:
        df: Event DataFrame with start and end time columns in seconds from EDF start.
        start_col: Name of the event onset column (seconds).
        end_col: Name of the event offset column (seconds).
        off_s: Lights-Off time in seconds from EDF recording start.
        on_s: Lights-On time in seconds from EDF recording start.

    Returns:
        Filtered copy of `df` with added `mid_rel_s` (seconds since Lights-Off)
        and `t_hour` (hours since Lights-Off) float64 columns.
    """
    # Step 1: Handle empty event tables cleanly by returning empty relative-time columns
    if df.empty:
        out = df.copy()
        out["mid_rel_s"] = np.array([], dtype=float)
        out["t_hour"] = np.array([], dtype=float)
        return out
    # Step 2: Compute each event's midpoint in seconds from EDF start and keep events inside [off_s, on_s]
    mid_raw = 0.5 * (df[start_col].to_numpy(float) + df[end_col].to_numpy(float))
    mask = (mid_raw >= off_s) & (mid_raw <= on_s)
    sub = df.loc[mask].copy()
    # Step 3: Express midpoint relative to Lights-Off in both seconds and hours
    sub["mid_rel_s"] = mid_raw[mask] - off_s
    sub["t_hour"] = sub["mid_rel_s"] / 3600.0
    return sub


# Backward-compatible private alias used by `ecg/ecg.py`
_filter_events_to_window = filter_events_to_window


def load_spindle_df(csv_path: Path, off_s: float, on_s: float) -> pd.DataFrame:
    """Loads a YASA spindle CSV (`start_s`, `end_s`) and filters events to [off_s, on_s]."""
    return filter_events_to_window(
        pd.read_csv(csv_path), "start_s", "end_s", off_s, on_s
    )


def load_slow_wave_df(csv_path: Path, off_s: float, on_s: float) -> pd.DataFrame:
    """Loads a YASA slow-wave CSV (`Start`, `End`) and filters events to [off_s, on_s]."""
    return filter_events_to_window(pd.read_csv(csv_path), "Start", "End", off_s, on_s)
