"""Shared CSV dataset loaders for ECG beats, hypnograms, spindles, and slow waves."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from initial_edf_parsing.core.paths import ECG_HYP_CSV, ECG_MORPHOLOGY_CSV_DIR


def discover_ecg_beat_stems(beats_dir: Path = ECG_MORPHOLOGY_CSV_DIR) -> list[str]:
    """Returns sorted recording stems available in `outputs/ecg_morphology_csv/`."""
    return sorted(p.stem for p in beats_dir.glob("*.csv"))


def load_ecg_beats_df(
    stem: str,
    usecols: list[str] | tuple[str, ...] | None = None,
    beats_dir: Path = ECG_MORPHOLOGY_CSV_DIR,
) -> pd.DataFrame:
    """Loads per-beat ECG morphology features for `stem` from `outputs/ecg_morphology_csv/`."""
    csv_path = beats_dir / f"{stem}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Beat CSV not found: {csv_path}. Run export_ecg_morphology_csv.py first."
        )
    return pd.read_csv(csv_path, usecols=list(usecols) if usecols is not None else None)


def load_hypnogram_from_ecg_csv(ecg_df: pd.DataFrame, stem: str) -> np.ndarray:
    """Reconstructs the 1 Hz Lights-Off -> Lights-On hypnogram from the preloaded ECG DataFrame."""
    subj, sp_str = stem.split("_SP")
    sub = ecg_df[(ecg_df["subject"] == subj) & (ecg_df["sp"] == int(sp_str))]
    if sub.empty:
        raise ValueError(f"No hypnogram rows for {stem} in {ECG_HYP_CSV}")
    return np.repeat(
        sub["hypno"].to_numpy(dtype=np.int16),
        sub["length"].to_numpy(dtype=int),
    )


def filter_events_to_window(
    df: pd.DataFrame, start_col: str, end_col: str, off_s: float, on_s: float
) -> pd.DataFrame:
    """Filters event DataFrame to [off_s, on_s] and adds relative midpoint columns."""
    if df.empty:
        out = df.copy()
        out["mid_rel_s"] = np.array([], dtype=float)
        out["t_hour"] = np.array([], dtype=float)
        return out
    mid_raw = 0.5 * (df[start_col].to_numpy(float) + df[end_col].to_numpy(float))
    mask = (mid_raw >= off_s) & (mid_raw <= on_s)
    sub = df.loc[mask].copy()
    sub["mid_rel_s"] = mid_raw[mask] - off_s
    sub["t_hour"] = sub["mid_rel_s"] / 3600.0
    return sub


_filter_events_to_window = filter_events_to_window


def load_spindle_df(csv_path: Path, off_s: float, on_s: float) -> pd.DataFrame:
    """Loads a spindle CSV and filters events to the [off_s, on_s] sleep window."""
    return filter_events_to_window(
        pd.read_csv(csv_path), "start_s", "end_s", off_s, on_s
    )


def load_slow_wave_df(csv_path: Path, off_s: float, on_s: float) -> pd.DataFrame:
    """Loads a YASA slow-wave event CSV and filters events to the [off_s, on_s] sleep window."""
    return filter_events_to_window(pd.read_csv(csv_path), "Start", "End", off_s, on_s)
