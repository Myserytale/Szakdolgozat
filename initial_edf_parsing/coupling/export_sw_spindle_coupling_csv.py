"""
Export Viewer-Aligned Spindle–Slow-Wave Coupling (ndPAC & Phase) CSVs
=====================================================================
Uses the exact detection, polarity correction, Hilbert-envelope spindle peak,
slow-wave phase, `[Start, End]` overlap matching, YASA `coupling=True` `ndPAC`,
and `_ndpac_tier` classification from:
  `initial_edf_parsing/viewers/sw_coupling_viewer.py`

Outputs
-------
- Combined event-level table (all 12 scalp EEG channels × all 14 recordings):
    `outputs/coupling_dataset/spindle_sw_ndpac_coupling.csv`
- Per-recording event-level tables:
    `outputs/coupling_dataset/per_recording/spindle_sw_ndpac_coupling/<recording_id>.csv`
- Concise per-recording × channel summary report:
    `outputs/reports/sw_spindle_ndpac_coupling_summary.csv`
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import argparse
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.signal import hilbert

from initial_edf_parsing.core.constants import (
    DEFAULT_NREM_STAGES as DEFAULT_STAGES,
    EEG_CHANNELS,
    REF_CUTOFF_HZ,
)
from initial_edf_parsing.core.paths import (
    COUPLING_DATASET_DIR,
    COUPLING_PER_RECORDING_DIR,
    DATA_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
)
from initial_edf_parsing.core.reading_working import (
    edf_files,
    load_multichannel_recording,
)
from initial_edf_parsing.core.signals import (
    bandpass_sos as _bandpass,
    circular_summary as _circ_stats,
    hilbert_envelope as _hilbert_envelope,
    is_edf_inverted as _is_edf_inverted,
)
from initial_edf_parsing.coupling.ndpac import (
    SPINDLE_BAND,
    detect_yasa_spindles_with_sw_coupling as _detect_yasa_spindles_df,
    ndpac_tier as _ndpac_tier,
)
from initial_edf_parsing.psd.export_slow_waves_csv import detect_yasa_slow_waves

PER_REC_NDPAC_DIR = COUPLING_PER_RECORDING_DIR / "spindle_sw_ndpac_coupling"
COMBINED_NDPAC_CSV = COUPLING_DATASET_DIR / "spindle_sw_ndpac_coupling.csv"
SUMMARY_REPORT_CSV = REPORTS_DIR / "sw_spindle_ndpac_coupling_summary.csv"

DEFAULT_BROAD: tuple[int, int] = (4, 30)

EVENT_COLUMNS: list[str] = [
    "subject_id",
    "recording_id",
    "channel",
    "spindle_idx",
    "yasa_broad_hz",
    "start_s",
    "peak_s",
    "end_s",
    "duration_s",
    "freq_hz",
    "spindle_type",
    "sleep_stage",
    "stage_code",
    "has_overlapping_sw",
    "coupled_sw_idx",
    "sw_id",
    "sw_phase_rad",
    "sw_phase_deg",
    "sw_phase_quadrant",
    "sw_state",
    "ndPAC",
    "ndpac_tier",
    "sw_start_s",
    "sw_neg_peak_s",
    "sw_pos_peak_s",
    "sw_end_s",
    "sw_ptp_uv",
    "sw_freq_hz",
    "sw_slope_uv_s",
    "peak_rel_sw_neg_s",
    "peak_rel_sw_pos_s",
]


def _phase_quadrant(deg: float) -> str:
    """Map slow-wave Hilbert phase in degrees [-180, +180] to 4 physiological quadrants."""
    if -45.0 <= deg <= 45.0:
        return "Up (-45..+45)"
    if 45.0 < deg <= 135.0:
        return "Fall (+45..+135)"
    if -135.0 <= deg < -45.0:
        return "Rise (-135..-45)"
    return "Down (+-135..180)"


def extract_viewer_coupling_for_recording(
    edf_name: str,
    channels: list[str] | None = None,
    stages: tuple[int, ...] = DEFAULT_STAGES,
    freq_broad: tuple[int, int] = DEFAULT_BROAD,
    overwrite: bool = True,
    quiet: bool = False,
) -> dict[str, object]:
    """Extract viewer-exact spindle–SW coupling (with ndPAC) for one EDF recording.

    Parameters
    ----------
    edf_name : str
        Filename of the EDF recording in `Guildford/` (e.g., `"BB0008_SP2.edf"`).
    channels : list[str] | None, optional
        Scalp EEG channels to process (default: all 12 `EEG_CHANNELS`).
    stages : tuple[int, ...], optional
        NREM sleep stage codes to include (default: `(2, 3, 4)`).
    freq_broad : tuple[int, int], optional
        Broadband frequency range (Hz) for YASA relative sigma power (default: `(4, 30)`).
    overwrite : bool, optional
        If False and the per-recording CSV exists, skip processing.
    quiet : bool, optional
        If True, suppress per-recording progress output.

    Returns
    -------
    dict[str, object]
        Summary dictionary with `recording_id`, `skipped`, and event/tier counts.
    """
    recording_id = Path(edf_name).stem
    subject_id = recording_id.split("_")[0]
    ch_list = list(channels) if channels is not None else list(EEG_CHANNELS)
    broad_label = f"{freq_broad[0]}-{freq_broad[1]}"

    PER_REC_NDPAC_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = PER_REC_NDPAC_DIR / f"{recording_id}.csv"
    if not overwrite and out_csv.exists():
        return {"recording_id": recording_id, "skipped": True}

    # Step 1: Load all requested scalp EEG channels, hypnogram, and artifact matrix for this EDF
    signals, fs, hyp, artefacts, art_idx_map = load_multichannel_recording(
        edf_name, channels=ch_list
    )

    all_rows: list[dict[str, object]] = []
    edf_path = DATA_DIR / edf_name

    # Step 2: Detect slow waves (with ndPAC) and spindles per channel, then match overlap
    for ch in ch_list:
        sig = np.asarray(signals[ch], dtype=np.float64)
        # Flip negative-up EDF channels so slow-wave troughs are negative and up-states positive
        if _is_edf_inverted(edf_path, ch):
            sig = -sig
        art_idx = art_idx_map[ch]
        art_mask = artefacts[:, art_idx] != 0

        # Run YASA slow-wave detection with coupling=True to compute per-SW ndPAC
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df_sw = detect_yasa_slow_waves(
                sig,
                fs,
                hyp,
                artefacts,
                art_idx,
                channel=ch,
                stage_code=stages,
                coupling=True,
            )
        if not df_sw.empty:
            df_sw = df_sw.copy()
            df_sw["ndPAC"] = pd.to_numeric(df_sw["ndPAC"], errors="coerce").fillna(0.0)
            df_sw = df_sw.reset_index(drop=True)

        # Compute instantaneous 0.3–1.5 Hz slow-wave phase (rad) and 11–16 Hz sigma envelope (uV)
        sw_trace = _bandpass(sig, fs, (0.3, 1.5))
        sw_phase = np.angle(hilbert(sw_trace))
        sp_env = _hilbert_envelope(sig, fs, SPINDLE_BAND)

        # Detect spindles and match each spindle's envelope peak to any overlapping slow wave
        df_sp = _detect_yasa_spindles_df(
            sig, fs, ch, hyp, art_mask, stages, freq_broad, sp_env, sw_phase, df_sw
        )
        if df_sp.empty:
            continue

        # Step 3: Sort chronologically by envelope peak and format one row per clean spindle
        df_sp = df_sp.sort_values("Peak", kind="stable").reset_index(drop=True)

        for sp_i, r in df_sp.iterrows():
            pk_s = float(r["Peak"])
            ph_rad = float(r["SWPhase"])
            ph_deg = float(np.degrees(ph_rad))
            freq_hz = float(r["Frequency"])
            c_sw_idx = int(r["coupled_sw_idx"])
            has_sw = c_sw_idx >= 0
            ndpac = float(r["ndPAC"])
            tier = _ndpac_tier(ndpac, has_sw)

            if has_sw:
                sw_r = df_sw.iloc[c_sw_idx]
                sw_id = f"{recording_id}_{ch}_SW{c_sw_idx + 1:04d}"
                sw_start = round(float(sw_r["Start"]), 6)
                sw_neg = round(float(sw_r["NegPeak"]), 6)
                sw_pos = round(float(sw_r["PosPeak"]), 6)
                sw_end = round(float(sw_r["End"]), 6)
                sw_ptp = round(float(sw_r["PTP"]), 3)
                sw_freq = round(float(sw_r["Frequency"]), 4)
                sw_slope = round(float(sw_r["Slope"]), 3)
                rel_neg = round(pk_s - float(sw_r["NegPeak"]), 5)
                rel_pos = round(pk_s - float(sw_r["PosPeak"]), 5)
            else:
                sw_id = ""
                sw_start = sw_neg = sw_pos = sw_end = np.nan
                sw_ptp = sw_freq = sw_slope = rel_neg = rel_pos = np.nan

            all_rows.append(
                {
                    "subject_id": subject_id,
                    "recording_id": recording_id,
                    "channel": ch,
                    "spindle_idx": int(sp_i),
                    "yasa_broad_hz": broad_label,
                    "start_s": round(float(r["Start"]), 6),
                    "peak_s": round(pk_s, 6),
                    "end_s": round(float(r["End"]), 6),
                    "duration_s": round(float(r["Duration"]), 4),
                    "freq_hz": round(freq_hz, 3),
                    "spindle_type": "Fast" if freq_hz >= REF_CUTOFF_HZ else "Slow",
                    "sleep_stage": str(r["SleepStage"]),
                    "stage_code": int(r["Stage"]),
                    "has_overlapping_sw": has_sw,
                    "coupled_sw_idx": c_sw_idx,
                    "sw_id": sw_id,
                    "sw_phase_rad": round(ph_rad, 5),
                    "sw_phase_deg": round(ph_deg, 2),
                    "sw_phase_quadrant": _phase_quadrant(ph_deg),
                    "sw_state": "upstate" if np.cos(ph_rad) >= 0.0 else "downstate",
                    "ndPAC": round(ndpac, 5),
                    "ndpac_tier": tier,
                    "sw_start_s": sw_start,
                    "sw_neg_peak_s": sw_neg,
                    "sw_pos_peak_s": sw_pos,
                    "sw_end_s": sw_end,
                    "sw_ptp_uv": sw_ptp,
                    "sw_freq_hz": sw_freq,
                    "sw_slope_uv_s": sw_slope,
                    "peak_rel_sw_neg_s": rel_neg,
                    "peak_rel_sw_pos_s": rel_pos,
                }
            )

    df_out = pd.DataFrame(all_rows, columns=EVENT_COLUMNS)
    df_out.to_csv(out_csv, index=False)

    n_total = len(df_out)
    n_cpl = int(df_out["has_overlapping_sw"].sum()) if n_total else 0
    n_strong = int((df_out["ndpac_tier"] == "Strong").sum()) if n_total else 0
    n_mod = int((df_out["ndpac_tier"] == "Moderate").sum()) if n_total else 0
    if not quiet:
        print(
            f"{recording_id:10s} | spindles={n_total:5d} | coupled={n_cpl:4d} "
            f"(Strong={n_strong:3d}, Mod={n_mod:3d}) -> {out_csv.relative_to(PROJECT_ROOT)}"
        )
    return {
        "recording_id": recording_id,
        "skipped": False,
        "spindles": n_total,
        "coupled": n_cpl,
        "strong": n_strong,
        "moderate": n_mod,
    }


def _worker(task: tuple) -> dict[str, object]:
    """ProcessPoolExecutor worker unpacking `(edf_name, channels, stages, freq_broad, overwrite)`."""
    edf_name, channels, stages, freq_broad, overwrite = task
    return extract_viewer_coupling_for_recording(
        edf_name,
        channels=channels,
        stages=stages,
        freq_broad=freq_broad,
        overwrite=overwrite,
        quiet=True,
    )


def combine_and_summarize(recording_ids: list[str] | None = None) -> None:
    """Combine per-recording ndPAC coupling CSVs and write a per-(recording, channel) summary CSV.

    Parameters
    ----------
    recording_ids : list[str] | None, optional
        Specific recording stems to combine; if None, combines all CSVs in `PER_REC_NDPAC_DIR`.
    """
    if recording_ids is not None:
        csv_paths = [
            PER_REC_NDPAC_DIR / f"{rid}.csv"
            for rid in recording_ids
            if (PER_REC_NDPAC_DIR / f"{rid}.csv").exists()
        ]
    else:
        csv_paths = sorted(PER_REC_NDPAC_DIR.glob("*.csv"))

    if not csv_paths:
        return

    COUPLING_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)

    # Step 1: Read and concatenate all per-recording event tables
    dfs = [pd.read_csv(p) for p in csv_paths]
    combined = pd.concat(dfs, ignore_index=True)
    combined.to_csv(COMBINED_NDPAC_CSV, index=False)
    print(
        f"Combined ndPAC coupling: {len(combined):,d} rows -> "
        f"{COMBINED_NDPAC_CSV.relative_to(PROJECT_ROOT)}"
    )

    # Step 2: Summarize coupled %, ndPAC tiers, and circular SW phase stats per (recording, channel)
    summary_rows: list[dict[str, object]] = []
    for (rec_id, ch), grp in combined.groupby(["recording_id", "channel"], sort=True):
        sub_id = str(grp["subject_id"].iloc[0])
        cpl = grp[grp["has_overlapping_sw"]]
        n_tot = len(grp)
        n_cpl = len(cpl)
        tiers = grp["ndpac_tier"].value_counts()

        fast_cpl = cpl[cpl["spindle_type"] == "Fast"]
        slow_cpl = cpl[cpl["spindle_type"] == "Slow"]
        f_deg, f_mvl, f_up = _circ_stats(fast_cpl["sw_phase_rad"].to_numpy(float))
        s_deg, s_mvl, s_up = _circ_stats(slow_cpl["sw_phase_rad"].to_numpy(float))

        summary_rows.append(
            {
                "subject_id": sub_id,
                "recording_id": rec_id,
                "channel": ch,
                "n_spindles": n_tot,
                "n_coupled": n_cpl,
                "coupled_pct": round(100.0 * n_cpl / n_tot, 2) if n_tot else 0.0,
                "n_strong": int(tiers.get("Strong", 0)),
                "n_moderate": int(tiers.get("Moderate", 0)),
                "n_weak": int(tiers.get("Weak", 0)),
                "n_none": int(tiers.get("None", 0)),
                "n_no_sw": int(tiers.get("No SW", 0)),
                "ndpac_coupled_median": round(float(cpl["ndPAC"].median()), 4)
                if n_cpl
                else np.nan,
                "ndpac_coupled_mean": round(float(cpl["ndPAC"].mean()), 4)
                if n_cpl
                else np.nan,
                "fast_coupled_n": len(fast_cpl),
                "fast_pref_phase_deg": f_deg,
                "fast_mvl": f_mvl,
                "fast_upstate_pct": f_up,
                "slow_coupled_n": len(slow_cpl),
                "slow_pref_phase_deg": s_deg,
                "slow_mvl": s_mvl,
                "slow_upstate_pct": s_up,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_REPORT_CSV, index=False)
    print(
        f"Saved summary report:    {len(summary_df):,d} rows -> "
        f"{SUMMARY_REPORT_CSV.relative_to(PROJECT_ROOT)}"
    )


def export_all(
    files: list[str] | None = None,
    channels: list[str] | None = None,
    stages: tuple[int, ...] = DEFAULT_STAGES,
    freq_broad: tuple[int, int] = DEFAULT_BROAD,
    overwrite: bool = True,
    workers: int | None = None,
) -> None:
    """Exports viewer-aligned spindle–SW coupling CSVs across recordings."""
    if files:
        by_stem = {p.stem: p.name for p in edf_files}
        target_names = [by_stem.get(Path(f).stem, f) for f in files]
    else:
        target_names = [p.name for p in sorted(edf_files)]

    tasks = [(fn, channels, stages, freq_broad, overwrite) for fn in target_names]
    n_workers = min(workers if workers is not None else (os.cpu_count() or 1), 4, max(len(tasks), 1))
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            summaries = list(pool.map(_worker, tasks))
    else:
        summaries = [_worker(t) for t in tasks]

    for s in summaries:
        if s.get("skipped"):
            print(f"{s['recording_id']:10s} | skipped (exists)")
        else:
            print(
                f"{s['recording_id']:10s} | spindles={s['spindles']:5d} | "
                f"coupled={s['coupled']:4d} (Strong={s['strong']:3d}, Mod={s['moderate']:3d})"
            )

    rec_ids = [Path(fn).stem for fn in target_names] if files else None
    combine_and_summarize(recording_ids=rec_ids)


def main() -> None:
    """CLI entrypoint for exporting viewer-aligned spindle–SW ndPAC coupling CSVs."""
    parser = argparse.ArgumentParser(
        description=(
            "Export sw_coupling_viewer-aligned spindle-slow-wave coupling CSVs "
            "(ndPAC, tiers, Hilbert-envelope spindle peak, and SW phase)."
        )
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=None,
        help="Optional subset of EDF filenames/stems.",
    )
    parser.add_argument(
        "--channels",
        nargs="+",
        default=None,
        help="EEG channels (default: all 12 scalp EEG).",
    )
    parser.add_argument(
        "--broad",
        nargs=2,
        type=int,
        default=[4, 30],
        metavar=("LOW", "HIGH"),
        help="YASA freq_broad band in Hz (default: 4 30, matching sw_coupling_viewer.py).",
    )
    parser.add_argument(
        "--no-overwrite", action="store_true", help="Skip existing per-recording CSVs."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Parallel worker processes (default: min(4, CPU count)).",
    )
    args = parser.parse_args()

    export_all(
        files=args.files,
        channels=args.channels,
        freq_broad=(int(args.broad[0]), int(args.broad[1])),
        overwrite=not args.no_overwrite,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
