"""
Export Beat-by-Beat Delineated ECG Fiducial Points (P-QRS-T) to CSV
===================================================================
Detects R-peaks and delineates P/Q/R/S/T onsets, peaks, and offsets using
NeuroKit2 (`ecg_delineate`, default `method="dwt"`) on polarity-oriented
0.5-40 Hz cleaned ECG, annotated with per-beat sleep stage from `.hypart`.

Directory structure:
  outputs/ecg_beats_csv/
    └── BB0008_SP2.csv ... BB0009_SP8.csv

Timestamps are in absolute seconds from EDF recording start (matching
`outputs/spindles_csv/` and `outputs/slow_waves_csv/`). Amplitudes are in mV
sampled from the polarity-oriented cleaned ECG (`ecg_clean * polarity`).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import warnings

import neurokit2 as nk
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from initial_edf_parsing.core.reading_working import (
    ECG_CHANNEL,
    HYPART_DIR,
    PROJECT_ROOT as CORE_ROOT,
    STAGE_NAMES,
    edf_files,
    load_ecg,
    load_hypart,
)

ECG_BEATS_CSV_DIR = CORE_ROOT / "outputs" / "ecg_beats_csv"

# Ordered mapping of NeuroKit2 delineation keys -> CSV column prefix
WAVE_KEY_MAP: tuple[tuple[str, str], ...] = (
    ("ECG_P_Onsets", "P_onset"),
    ("ECG_P_Peaks", "P_peak"),
    ("ECG_P_Offsets", "P_offset"),
    ("ECG_Q_Peaks", "Q_peak"),
    ("ECG_R_Onsets", "R_onset"),
    ("ECG_R_Offsets", "R_offset"),
    ("ECG_S_Peaks", "S_peak"),
    ("ECG_T_Onsets", "T_onset"),
    ("ECG_T_Peaks", "T_peak"),
    ("ECG_T_Offsets", "T_offset"),
)

BASE_CSV_COLUMNS: list[str] = [
    "sleep_stage",
    "stage_code",
    "R_peak_s",
    "R_peak_mV",
    "rr_ms",
    *[col for _, prefix in WAVE_KEY_MAP for col in (f"{prefix}_s", f"{prefix}_mV")],
]


def _extract_wave_time_and_amp(
    indices_raw,
    ecg_oriented: np.ndarray,
    fs: float,
    n_beats: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Converts a NeuroKit2 fiducial sample-index list into (time_s, amp_mV) arrays."""
    t_arr = np.full(n_beats, np.nan, dtype=np.float64)
    a_arr = np.full(n_beats, np.nan, dtype=np.float64)
    if indices_raw is None:
        return t_arr, a_arr

    raw = np.asarray(indices_raw, dtype=np.float64).ravel()
    m = min(len(raw), n_beats)
    if m == 0:
        return t_arr, a_arr

    n_samples = len(ecg_oriented)
    sub = raw[:m]
    valid = np.isfinite(sub)
    if not np.any(valid):
        return t_arr, a_arr

    valid_idx = np.flatnonzero(valid)
    sample_idx = np.rint(sub[valid_idx]).astype(np.int64)
    in_bounds = (sample_idx >= 0) & (sample_idx < n_samples)
    valid_idx = valid_idx[in_bounds]
    sample_idx = sample_idx[in_bounds]

    t_arr[valid_idx] = sample_idx / fs
    a_arr[valid_idx] = ecg_oriented[sample_idx]
    return t_arr, a_arr


def delineate_ecg_beats(
    ecg_clean: np.ndarray,
    polarity: float,
    rpeaks: np.ndarray,
    fs: int,
    hypnogram: np.ndarray,
    method: str = "dwt",
    check: bool = False,
) -> pd.DataFrame:
    """Delineates P-QRS-T fiducial points for every detected heartbeat."""
    rpeaks_arr = np.asarray(rpeaks, dtype=np.int64).ravel()
    n_beats = len(rpeaks_arr)
    if n_beats == 0:
        return pd.DataFrame(columns=BASE_CSV_COLUMNS)

    fs_f = float(fs)
    ecg_oriented = np.asarray(ecg_clean, dtype=np.float64) * float(polarity)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        _, waves = nk.ecg_delineate(
            ecg_oriented,
            rpeaks_arr,
            sampling_rate=fs,
            method=method,
            check=check,
        )

    hyp_idx = np.clip(rpeaks_arr, 0, len(hypnogram) - 1)
    stage_codes = hypnogram[hyp_idx].astype(np.int16)
    stage_labels = [STAGE_NAMES.get(int(c), str(int(c))) for c in stage_codes]

    rr_ms = np.full(n_beats, np.nan, dtype=np.float64)
    if n_beats >= 2:
        rr_ms[1:] = np.diff(rpeaks_arr) / fs_f * 1000.0

    data: dict[str, object] = {
        "sleep_stage": stage_labels,
        "stage_code": stage_codes,
        "R_peak_s": np.round(rpeaks_arr / fs_f, 6),
        "R_peak_mV": np.round(ecg_oriented[rpeaks_arr], 6),
        "rr_ms": np.round(rr_ms, 3),
    }

    for nk_key, prefix in WAVE_KEY_MAP:
        t_s, a_mv = _extract_wave_time_and_amp(
            waves.get(nk_key), ecg_oriented, fs_f, n_beats
        )
        data[f"{prefix}_s"] = np.round(t_s, 6)
        data[f"{prefix}_mV"] = np.round(a_mv, 6)

    return pd.DataFrame(data, columns=BASE_CSV_COLUMNS)


def export_ecg_beats_for_recording(
    edf_name: str,
    channel: str = ECG_CHANNEL,
    method: str = "dwt",
    check: bool = False,
    overwrite: bool = True,
    quiet: bool = False,
) -> Path:
    """Runs ECG delineation on one EDF recording and saves its beat-level CSV."""
    stem = Path(edf_name).stem
    ECG_BEATS_CSV_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = ECG_BEATS_CSV_DIR / f"{stem}.csv"
    if not overwrite and out_csv.exists():
        return out_csv

    ecg_d = load_ecg(edf_name, channel=channel)
    hypnogram, _, _ = load_hypart(HYPART_DIR / f"{stem}.hypart")

    df = delineate_ecg_beats(
        ecg_clean=ecg_d["ecg_clean"],
        polarity=ecg_d["polarity"],
        rpeaks=ecg_d["rpeaks"],
        fs=ecg_d["fs"],
        hypnogram=hypnogram,
        method=method,
        check=check,
    )
    df.to_csv(out_csv, index=False)
    if not quiet:
        print(
            f"Saved {len(df):6d} delineated ECG beats ({method}) from {edf_name} "
            f"-> {out_csv.relative_to(CORE_ROOT)}"
        )
    return out_csv


def _export_one_worker(task: tuple) -> tuple[str, Path, int]:
    edf_name, channel, method, check, overwrite = task
    out_csv = export_ecg_beats_for_recording(
        edf_name,
        channel=channel,
        method=method,
        check=check,
        overwrite=overwrite,
        quiet=True,
    )
    with open(out_csv, "r", encoding="utf-8") as f:
        n_beats = max(0, sum(1 for _ in f) - 1)
    return edf_name, out_csv, n_beats


def export_all_recordings(
    files: list[str] | None = None,
    channel: str = ECG_CHANNEL,
    method: str = "dwt",
    check: bool = False,
    overwrite: bool = True,
    workers: int | None = None,
) -> None:
    """Exports beat-level delineated ECG CSVs across all (or selected) EDF recordings."""
    if files:
        target_names = [f if f.endswith(".edf") else f"{f}.edf" for f in files]
    else:
        target_names = [p.name for p in edf_files]

    n_workers = (
        min(7, os.cpu_count() or 1) if workers is None else max(1, int(workers))
    )
    if n_workers <= 1 or len(target_names) <= 1:
        for edf_name in target_names:
            export_ecg_beats_for_recording(
                edf_name,
                channel=channel,
                method=method,
                check=check,
                overwrite=overwrite,
            )
        return

    tasks = [
        (edf_name, channel, method, check, overwrite) for edf_name in target_names
    ]
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for edf_name, out_csv, n_beats in pool.map(_export_one_worker, tasks):
            print(
                f"Saved {n_beats:6d} delineated ECG beats ({method}) from {edf_name} "
                f"-> {out_csv.relative_to(CORE_ROOT)}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export beat-by-beat P-QRS-T delineated ECG CSVs for all EDF recordings."
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=None,
        help="Optional subset of EDF filenames or stems (default: all EDFs in Guildford/).",
    )
    parser.add_argument(
        "--channel",
        default=ECG_CHANNEL,
        help=f"ECG channel label in the EDF files (default: '{ECG_CHANNEL}').",
    )
    parser.add_argument(
        "--method",
        default="dwt",
        choices=("dwt", "cwt", "peak", "prominence"),
        help="NeuroKit2 ecg_delineate method (default: dwt).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Pass check=True to NeuroKit2 ecg_delineate (replaces >3 SD outliers with NaN).",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Skip CSV files that already exist on disk.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(7, os.cpu_count() or 1),
        help="Parallel worker processes across EDFs (default: min(7, CPU count); 1 = sequential).",
    )
    args = parser.parse_args()

    export_all_recordings(
        files=args.files,
        channel=args.channel,
        method=args.method,
        check=args.check,
        overwrite=not args.no_overwrite,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
