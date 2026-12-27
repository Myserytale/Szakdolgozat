"""
Export detected YASA sleep spindles (11–16 Hz) to CSV files
===========================================================
Batch-processes EDF recordings in `DATA_DIR` (256 Hz EEG in µV + hypnogram +
per-channel artifact masks), runs YASA spindle detection, optionally computes
12-channel spatial coincidence (`n_channels`), and writes one CSV per recording.

Inputs:
    - EDF recordings + `_hypart.txt` hypnogram/artifact annotations via
      `load_multichannel_recording` / `load_recording`.

Outputs:
    outputs/spindles_csv/yasa/<recording_stem>.csv
    Columns: start_s, end_s, length_s, sleep_stage, amplitude_uV, frequency_Hz, n_channels
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import os
from pathlib import Path

from initial_edf_parsing.core.reading_working import (
    EEG_CHANNELS,
    edf_files,
    load_multichannel_recording,
    load_recording,
)
from initial_edf_parsing.spindles.spindles import (
    SPINDLES_CSV_DIR,
    annotate_multichannel_coincidence,
    detect_yasa_spindles,
    detect_yasa_spindles_multichannel,
    filter_spindles_min_coincidence,
    get_spindle_csv_path,
    save_spindles_csv,
)


def _csv_has_n_channels(csv_path: Path) -> bool:
    """Check whether an existing CSV file already includes the `n_channels` column."""
    if not csv_path.exists():
        return False
    # Read only the first row (CSV header) without loading the whole file.
    with open(csv_path, "r", newline="") as f:
        header = next(csv.reader(f), [])
    return "n_channels" in header


def export_spindles_for_recording(
    edf_name: str,
    channel: str = "C3",
    stages: tuple[int, ...] = (2, 3, 4),
    freq_sp: tuple[float, float] = (11, 16),
    multichannel: bool = True,
    min_channels: int = 1,
    overwrite: bool = True,
    quiet: bool = False,
) -> Path:
    """Run YASA spindle detection on one recording and save its CSV file.

    When `multichannel=True` (default), detects across all 12 scalp EEG channels
    (`EEG_CHANNELS`) to populate `n_channels` (1..12) for each spindle on `channel`.

    Parameters
    ----------
    edf_name : str
        EDF filename (e.g., `"BB0008_SP2.edf"`).
    channel : str
        Primary EEG channel whose spindles are exported (default `"C3"`).
    stages : tuple[int, ...]
        Sleep stage integer codes to include (default `(2, 3, 4)` for N2-N4).
    freq_sp : tuple[float, float]
        Spindle passband in Hz (default `(11, 16)`).
    multichannel : bool
        If True, detect across all scalp channels to compute `n_channels`.
    min_channels : int
        Minimum simultaneous active channels required to keep a spindle (default 1).
    overwrite : bool
        If False, skip recordings whose CSV already exists (with `n_channels` if needed).
    quiet : bool
        Suppress per-file stdout logging (used by parallel worker processes).

    Returns
    -------
    Path
        Path to the written (or skipped) CSV file.
    """
    # Step 1: Check whether an up-to-date CSV already exists when overwrite=False.
    out_csv = get_spindle_csv_path(edf_name)
    # Skip work if the target CSV already exists and meets the schema requirement.
    if (
        not overwrite
        and out_csv.exists()
        and (not multichannel or _csv_has_n_channels(out_csv))
    ):
        return out_csv

    # Step 2: Load EEG + hypnogram + artifacts and detect YASA spindles (12-ch or 1-ch).
    if multichannel:
        # Ensure the primary channel is included alongside the standard 12-channel montage.
        ch_list = list(EEG_CHANNELS)
        if channel not in ch_list:
            ch_list.append(channel)
        signals, fs, hypnogram, artefacts, art_idx_map = load_multichannel_recording(
            edf_name, channels=ch_list
        )
        n_samples = len(hypnogram)
        # Detect YASA spindles independently on each channel using its own artifact column.
        yasa_by_ch = detect_yasa_spindles_multichannel(
            signals,
            fs,
            hypnogram,
            artefacts,
            art_idx_map,
            stage_code=stages,
            freq_sp=freq_sp,
        )
        # Count how many channels are simultaneously active during each primary-channel spindle.
        spindles = annotate_multichannel_coincidence(
            yasa_by_ch[channel], yasa_by_ch, n_samples
        )
        if min_channels > 1:
            spindles = filter_spindles_min_coincidence(
                spindles, min_channels=min_channels
            )
    else:
        # Single-channel fast path: skip loading the other 11 channels.
        signal, fs, hypnogram, artefacts, art_idx = load_recording(edf_name, channel)
        spindles = detect_yasa_spindles(
            signal,
            fs,
            hypnogram,
            artefacts,
            art_idx,
            stage_code=stages,
            freq_sp=freq_sp,
        )

    # Step 3: Save the detected spindles (with `n_channels` column) to CSV and log a summary.
    save_spindles_csv(out_csv, spindles, fs, hypnogram)
    rel_path = out_csv.relative_to(SPINDLES_CSV_DIR.parent)
    if not quiet:
        if multichannel:
            n_ge5 = sum(1 for sp in spindles if sp.get("n_channels", 1) >= 5)
            print(
                f"Saved {len(spindles):4d} YASA spindles ({n_ge5:3d} in >=5 ch) "
                f"from {edf_name} ({channel}) -> {rel_path}"
            )
        else:
            print(
                f"Saved {len(spindles):4d} YASA spindles from {edf_name} ({channel}) -> {rel_path}"
            )
    return out_csv


@dataclass
class SpindleExportTask:
    """Parameters for a single-EDF export job (picklable for `ProcessPoolExecutor`)."""

    edf_name: str
    channel: str
    stages: tuple[int, ...]
    freq_sp: tuple[float, float]
    multichannel: bool
    min_channels: int
    overwrite: bool


@dataclass
class SpindleExportResult:
    """Summary counts returned by `_export_one_edf_worker` after CSV creation."""

    edf_name: str
    out_csv: Path
    n_total: int
    n_ge5: int | None


def _export_one_edf_worker(task: SpindleExportTask) -> SpindleExportResult:
    """Picklable worker wrapper for parallel EDF CSV export."""
    out_csv = export_spindles_for_recording(
        task.edf_name,
        channel=task.channel,
        stages=task.stages,
        freq_sp=task.freq_sp,
        multichannel=task.multichannel,
        min_channels=task.min_channels,
        overwrite=task.overwrite,
        quiet=True,
    )
    # Re-read the written CSV to report exact exported row counts (handles skipped files too).
    with open(out_csv, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    n_total = len(rows)
    n_ge5 = (
        sum(1 for r in rows if int(r.get("n_channels") or 1) >= 5)
        if task.multichannel
        else None
    )
    return SpindleExportResult(
        edf_name=task.edf_name,
        out_csv=out_csv,
        n_total=n_total,
        n_ge5=n_ge5,
    )


def export_all_recordings(
    channel: str = "C3",
    stages: tuple[int, ...] = (2, 3, 4),
    freq_sp: tuple[float, float] = (11, 16),
    multichannel: bool = True,
    min_channels: int = 1,
    overwrite: bool = True,
    workers: int | None = None,
) -> None:
    """Export YASA spindle CSVs across all EDF recordings in `DATA_DIR`.

    Uses `ProcessPoolExecutor` when `workers > 1` and multiple EDFs are present.
    """
    # Step 1: Build one picklable export task per EDF file in `DATA_DIR`.
    tasks = [
        SpindleExportTask(
            edf_name=edf_path.name,
            channel=channel,
            stages=stages,
            freq_sp=freq_sp,
            multichannel=multichannel,
            min_channels=min_channels,
            overwrite=overwrite,
        )
        for edf_path in edf_files
    ]
    # Step 2: Run export sequentially or in parallel across worker processes.
    # Cap default worker pool at 6 processes to avoid excessive RAM usage across EDFs.
    n_workers = min(6, os.cpu_count() or 1) if workers is None else max(1, int(workers))
    if n_workers <= 1 or len(tasks) <= 1:
        results = [_export_one_edf_worker(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_export_one_edf_worker, tasks))

    # Step 3: Print a one-line summary for each exported recording.
    for res in results:
        rel_path = res.out_csv.relative_to(SPINDLES_CSV_DIR.parent)
        if res.n_ge5 is not None:
            print(
                f"Saved {res.n_total:4d} YASA spindles ({res.n_ge5:3d} in >=5 ch) "
                f"from {res.edf_name} ({channel}) -> {rel_path}"
            )
        else:
            print(
                f"Saved {res.n_total:4d} YASA spindles from {res.edf_name} ({channel}) -> {rel_path}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export YASA sleep spindles (11-16 Hz) to CSV files."
    )
    parser.add_argument(
        "--channel", default="C3", help="EEG channel name (default: C3)."
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        type=int,
        default=[2, 3, 4],
        help="Sleep stage codes to include (default: 2 3 4 for N2-N4).",
    )
    parser.add_argument(
        "--freq-sp",
        nargs=2,
        type=float,
        default=[11.0, 16.0],
        metavar=("FMIN", "FMAX"),
        help="YASA spindle passband in Hz (default: 11 16).",
    )
    parser.add_argument(
        "--min-channels",
        type=int,
        default=1,
        help="Only export spindles simultaneously present in at least this many EEG channels (default: 1).",
    )
    parser.add_argument(
        "--single-channel",
        action="store_true",
        help="Skip 12-channel coincidence calculation and only run on --channel.",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Skip CSV files that already exist on disk (unless missing n_channels).",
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
        freq_sp=(float(args.freq_sp[0]), float(args.freq_sp[1])),
        multichannel=not args.single_channel,
        min_channels=args.min_channels,
        overwrite=not args.no_overwrite,
        workers=args.workers,
    )
