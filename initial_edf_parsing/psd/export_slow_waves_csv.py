"""
Export YASA-Detected Slow Waves (0.3–1.5 Hz) to CSV
===================================================
Detects individual NREM slow waves (N2–N4) using `yasa.sw_detect()` on
artifact-masked EEG and saves per-recording event tables to:
  outputs/slow_waves_csv/<recording_stem>.csv
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import yasa

from initial_edf_parsing.core.constants import (
    DEFAULT_NREM_STAGES as DEFAULT_STAGES,
    STAGE_NAMES,
)
from initial_edf_parsing.core.paths import PROJECT_ROOT, SLOW_WAVES_CSV_DIR
from initial_edf_parsing.core.reading_working import (
    edf_files,
    load_recording,
)
BASE_CSV_COLUMNS = [
    "Start",
    "NegPeak",
    "MidCrossing",
    "PosPeak",
    "End",
    "Duration",
    "ValNegPeak",
    "ValPosPeak",
    "PTP",
    "Slope",
    "Frequency",
    "Stage",
    "SleepStage",
    "Channel",
]


def detect_yasa_slow_waves(
    signal: np.ndarray,
    fs: int,
    hypnogram: np.ndarray,
    artefacts: np.ndarray,
    art_idx: int,
    channel: str = "C3",
    stage_code: int | tuple[int, ...] = DEFAULT_STAGES,
    freq_sw: tuple[float, float] = (0.3, 1.5),
    coupling: bool = False,
) -> pd.DataFrame:
    """Detects clean NREM slow waves using YASA `sw_detect` on artifact-masked epochs."""
    include = (stage_code,) if isinstance(stage_code, int) else tuple(stage_code)
    clean_hypno = np.asarray(hypnogram, dtype=np.int16).copy()
    clean_hypno[artefacts[:, art_idx] != 0] = -1

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="invalid value encountered in divide",
            category=RuntimeWarning,
        )
        sw = yasa.sw_detect(
            np.asarray(signal, dtype=np.float64),
            sf=fs,
            ch_names=[channel],
            hypno=clean_hypno,
            include=include,
            freq_sw=freq_sw,
            coupling=coupling,
        )

    if sw is None:
        return pd.DataFrame(columns=BASE_CSV_COLUMNS)

    df = sw.summary()
    if df is None or df.empty:
        return pd.DataFrame(columns=BASE_CSV_COLUMNS)

    # Keep only events whose full [Start, End] span is artifact-free
    clean_idx = []
    n_samples = len(artefacts)
    for idx, row in df.iterrows():
        s = max(0, int(round(float(row["Start"]) * fs)))
        e = min(n_samples, int(round(float(row["End"]) * fs)))
        if e > s and np.all(artefacts[s:e, art_idx] == 0):
            clean_idx.append(idx)

    df = df.loc[clean_idx].copy()
    if df.empty:
        return pd.DataFrame(columns=BASE_CSV_COLUMNS)

    if "Stage" in df.columns:
        df["Stage"] = df["Stage"].astype(int)
        df["SleepStage"] = df["Stage"].map(STAGE_NAMES).fillna(df["Stage"].astype(str))
    else:
        df["Stage"] = -1
        df["SleepStage"] = "Unknown"

    if "Channel" not in df.columns:
        df["Channel"] = channel

    extra_cols = [c for c in df.columns if c not in BASE_CSV_COLUMNS and c != "IdxChannel"]
    cols = [c for c in BASE_CSV_COLUMNS if c in df.columns] + extra_cols
    return df[cols].reset_index(drop=True)


def export_slow_waves_for_recording(
    edf_name: str,
    channel: str = "C3",
    stages: tuple[int, ...] = DEFAULT_STAGES,
    freq_sw: tuple[float, float] = (0.3, 1.5),
    coupling: bool = False,
    overwrite: bool = True,
    quiet: bool = False,
) -> Path:
    """Runs YASA slow-wave detection on one recording and saves its event CSV."""
    stem = Path(edf_name).stem
    SLOW_WAVES_CSV_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = SLOW_WAVES_CSV_DIR / f"{stem}.csv"
    if not overwrite and out_csv.exists():
        return out_csv

    signal, fs, hypnogram, artefacts, art_idx = load_recording(edf_name, channel)
    df = detect_yasa_slow_waves(
        signal,
        fs,
        hypnogram,
        artefacts,
        art_idx,
        channel=channel,
        stage_code=stages,
        freq_sw=freq_sw,
        coupling=coupling,
    )
    df.to_csv(out_csv, index=False)
    if not quiet:
        print(
            f"Saved {len(df):4d} YASA slow waves from {edf_name} ({channel}) "
            f"-> {out_csv.relative_to(PROJECT_ROOT)}"
        )
    return out_csv


@dataclass
class SlowWaveExportTask:
    edf_name: str
    channel: str
    stages: tuple[int, ...]
    freq_sw: tuple[float, float]
    coupling: bool
    overwrite: bool


@dataclass
class SlowWaveExportResult:
    edf_name: str
    out_csv: Path
    n_events: int


def _export_one_worker(task: SlowWaveExportTask) -> SlowWaveExportResult:
    out_csv = export_slow_waves_for_recording(
        task.edf_name,
        channel=task.channel,
        stages=task.stages,
        freq_sw=task.freq_sw,
        coupling=task.coupling,
        overwrite=task.overwrite,
        quiet=True,
    )
    n_events = len(pd.read_csv(out_csv)) if out_csv.exists() else 0
    return SlowWaveExportResult(
        edf_name=task.edf_name,
        out_csv=out_csv,
        n_events=n_events,
    )


def export_all_recordings(
    channel: str = "C3",
    stages: tuple[int, ...] = DEFAULT_STAGES,
    freq_sw: tuple[float, float] = (0.3, 1.5),
    coupling: bool = False,
    overwrite: bool = True,
    workers: int | None = None,
) -> None:
    """Exports YASA slow-wave event CSVs across all recordings in DATA_DIR."""
    tasks = [
        SlowWaveExportTask(
            edf_name=edf_path.name,
            channel=channel,
            stages=stages,
            freq_sw=freq_sw,
            coupling=coupling,
            overwrite=overwrite,
        )
        for edf_path in edf_files
    ]
    n_workers = min(6, os.cpu_count() or 1) if workers is None else max(1, int(workers))
    if n_workers <= 1 or len(tasks) <= 1:
        results = [_export_one_worker(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_export_one_worker, tasks))

    for res in results:
        print(
            f"Saved {res.n_events:4d} YASA slow waves from {res.edf_name} ({channel}) "
            f"-> {res.out_csv.relative_to(PROJECT_ROOT)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export YASA slow-wave event CSVs (N2–N4) for all EDF recordings."
    )
    parser.add_argument(
        "--channel", default="C3", help="EEG channel name (default: C3)."
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        type=int,
        default=list(DEFAULT_STAGES),
        help="Sleep stage codes to include (default: 2 3 4 for N2–N4).",
    )
    parser.add_argument(
        "--freq-sw",
        nargs=2,
        type=float,
        default=[0.3, 1.5],
        metavar=("FMIN", "FMAX"),
        help="Slow-wave bandpass range in Hz (default: 0.3 1.5).",
    )
    parser.add_argument(
        "--coupling",
        action="store_true",
        help="Also compute YASA slow-wave–sigma phase-amplitude coupling columns.",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Skip CSV files that already exist on disk.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(6, os.cpu_count() or 1),
        help="Parallel worker processes across EDFs (default: min(6, CPU count); 1 = sequential).",
    )
    args = parser.parse_args()

    export_all_recordings(
        channel=args.channel,
        stages=tuple(args.stages),
        freq_sw=(float(args.freq_sw[0]), float(args.freq_sw[1])),
        coupling=args.coupling,
        overwrite=not args.no_overwrite,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
