"""Compute artifact-free N2 spindle/HRV coupling by stable segment or fixed window.

Splits each recording's Stage N2 sleep into either contiguous N2 bouts
(default) or non-overlapping fixed windows (``--window-sec >= 300``), runs
NeuroKit2 ECG HRV extraction on each interval, counts YASA fast (>=13 Hz) and
slow (<13 Hz) spindles per clean EEG minute, and computes within-recording
Spearman correlations across 4 spindle-HRV pairings.

Inputs:
  - Raw EDFs (``edf_files`` or ``--edf``) with ECG and EEG channels.
  - ``SPINDLES_CSV_DIR / "yasa/<stem>.csv"``: YASA spindle detections.
  - ``DEFAULT_ECG_ANALYSIS_CONFIG``: NeuroKit2 ECG pipeline JSON config.

Outputs:
  - ``ECG_CSV_DIR / "<output_stem>.csv"``: Per-interval features & quality flags.
  - ``REPORTS_DIR / "<output_stem>_by_night.csv"``: Within-recording Spearman rho.
  - ``REPORTS_DIR / "<output_stem>_by_subject.csv"``: Descriptive subject medians.
  - ``ECG_FIG_DIR / "<output_stem>.png"``: 2x2 episode-trajectory plot.
"""

import argparse
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pyedflib
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import analysis.ecg_analysis_json_splitting as ecg_pipeline
from initial_edf_parsing.core.constants import ECG_CHANNEL, SUBJECT_COLORS
from initial_edf_parsing.core.paths import (
    DATA_DIR,
    DEFAULT_ECG_ANALYSIS_CONFIG as DEFAULT_CONFIG,
    ECG_CSV_DIR,
    ECG_FIG_DIR,
    REPORTS_DIR,
    SPINDLES_CSV_DIR as SPINDLE_DIR,
)
from initial_edf_parsing.core.reading_working import (
    contiguous_runs,
    edf_files,
    load_recording,
    read_edf,
)
# Four (EEG spindle density, ECG HRV metric, display label) pairs evaluated per night
PAIRINGS = (
    ("fast_density_per_min", "log10_hf_power", "Fast spindle density vs. log10 HF-HRV"),
    ("slow_density_per_min", "log10_hf_power", "Slow spindle density vs. log10 HF-HRV"),
    ("fast_density_per_min", "rmssd_ms", "Fast spindle density vs. RMSSD"),
    ("slow_density_per_min", "rmssd_ms", "Slow spindle density vs. RMSSD"),
)


def _respiration_label(edf_path: Path) -> str:
    """Return a likely respiration channel label, or an empty string if none exists."""
    pattern = re.compile(r"resp|airflow|nasal|thorax|abdomen", re.IGNORECASE)
    with pyedflib.EdfReader(str(edf_path)) as edf:
        return next((label for label in edf.getSignalLabels() if pattern.search(label)), "")


def _load_n2_spindles(stem: str) -> pd.DataFrame:
    """Load YASA spindle detections for ``stem`` filtered to Stage N2 with midpoint time.

    Args:
        stem: Recording stem (e.g., ``"BB0008_SP2"``).

    Returns:
        DataFrame with ``mid_s`` (spindle midpoint in seconds) and ``frequency_Hz``.
    """
    path = SPINDLE_DIR / "yasa" / f"{stem}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing YASA spindle detections for {stem}: {path}")

    spindles = pd.read_csv(path)
    required = {"start_s", "end_s", "frequency_Hz", "sleep_stage"}
    missing = required.difference(spindles.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    spindles = spindles.loc[
        spindles["sleep_stage"].astype(str).str.upper().eq("N2")
    ].copy()
    spindles["mid_s"] = (
        pd.to_numeric(spindles["start_s"], errors="coerce")
        + pd.to_numeric(spindles["end_s"], errors="coerce")
    ) / 2.0
    spindles["frequency_Hz"] = pd.to_numeric(
        spindles["frequency_Hz"], errors="coerce"
    )
    return spindles.dropna(subset=["mid_s", "frequency_Hz"])


def _summarize_by_night(
    intervals: pd.DataFrame, recordings: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute within-recording Spearman correlations and participant-level medians.

    Args:
        intervals: Per-interval feature DataFrame from ``analyze_recording()``.
        recordings: Ordered list of recording stems to summarize.

    Returns:
        ``(by_night, by_subject)`` DataFrames.
    """
    # Step 1: Filter to usable intervals and log-transform >=300 s positive HF power
    usable = intervals.loc[intervals["usable_segment"].eq(1)].copy()
    hf_power = pd.to_numeric(usable["hf_power"], errors="coerce")
    usable["log10_hf_power"] = np.nan
    # Only log-transform strictly positive HF power from >=300 s frequency-eligible intervals
    positive_hf = hf_power.gt(0) & usable["frequency_hrv_eligible"]
    usable.loc[positive_hf, "log10_hf_power"] = np.log10(
        hf_power.loc[positive_hf]
    )

    # Step 2: Compute within-recording Spearman rho for each of the 4 spindle-HRV pairings
    night_rows = []
    for recording in recordings:
        subject, recording_part = recording.split("_SP", maxsplit=1)
        recording_number = int(recording_part)
        all_intervals = intervals.loc[intervals["recording"].eq(recording)]
        group = usable.loc[usable["recording"].eq(recording)]
        for x_col, y_col, label in PAIRINGS:
            paired = group[[x_col, y_col]].replace([np.inf, -np.inf], np.nan).dropna()
            # Require >=3 intervals and non-constant x/y to compute a valid Spearman rho
            rho = (
                float(spearmanr(paired[x_col], paired[y_col]).statistic)
                if len(paired) >= 3
                and paired[x_col].nunique() > 1
                and paired[y_col].nunique() > 1
                else np.nan
            )
            night_rows.append(
                {
                    "subject": subject,
                    "recording": recording,
                    "recording_number": recording_number,
                    "candidate_intervals": len(all_intervals),
                    "usable_intervals": int(
                        all_intervals["usable_segment"].eq(1).sum()
                    ),
                    "n_intervals": len(paired),
                    "eeg_feature": x_col,
                    "ecg_feature": y_col,
                    "comparison": label,
                    "spearman_rho": rho,
                }
            )

    # Step 3: Aggregate per-night correlations into descriptive participant medians/ranges
    by_night = pd.DataFrame(night_rows)
    by_subject = (
        by_night.groupby(["subject", "eeg_feature", "ecg_feature", "comparison"])
        .agg(
            recordings_with_estimate=("spearman_rho", "count"),
            median_recording_rho=("spearman_rho", "median"),
            min_recording_rho=("spearman_rho", "min"),
            max_recording_rho=("spearman_rho", "max"),
        )
        .reset_index()
    )
    return by_night, by_subject


def _plot_night_correlations(
    by_night: pd.DataFrame,
    path: Path,
    window_sec: int | None,
    max_eeg_artifact_frac: float,
) -> None:
    """Render and save the 2x2 episode-by-episode Spearman rho trajectory plot.

    Args:
        by_night: Per-recording Spearman summary DataFrame from ``_summarize_by_night``.
        path: Output PNG path.
        window_sec: Fixed window duration in seconds, or ``None`` for full N2 bouts.
        max_eeg_artifact_frac: Maximum tolerated EEG artifact fraction per interval.
    """
    # Step 1: Plot each participant's episode-by-episode Spearman rho curve (size proportional to n)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), sharex=True, sharey=True)
    xticks = sorted(by_night["recording_number"].unique())
    for ax, (_, _, label) in zip(axes.flat, PAIRINGS):
        sub = by_night.loc[by_night["comparison"].eq(label)].copy()
        # Highlight SP5 (mid-protocol forced-desynchrony episode)
        ax.axvspan(4.75, 5.25, color="#e2e8f0", alpha=0.40, zorder=0)
        for subject, group in sub.groupby("subject"):
            group = group.sort_values("recording_number")
            color = SUBJECT_COLORS.get(subject, "#555555")
            x_vals = group["recording_number"].to_numpy(dtype=float)
            y_vals = group["spearman_rho"].to_numpy(dtype=float)
            n_vals = group["n_intervals"].to_numpy(dtype=float)
            valid_rho = y_vals[np.isfinite(y_vals)]
            med_rho = float(np.median(valid_rho)) if len(valid_rho) else float("nan")
            valid_n = n_vals[np.isfinite(y_vals)]
            n_min = int(valid_n.min()) if len(valid_n) else 0
            n_max = int(valid_n.max()) if len(valid_n) else 0
            lbl = (
                f"{subject} (med ρ={med_rho:+.2f}, n={n_min}–{n_max})"
                if len(valid_rho)
                else subject
            )
            ax.plot(
                x_vals,
                y_vals,
                linestyle="-",
                linewidth=1.9,
                alpha=0.88,
                color=color,
                label=lbl,
                zorder=3,
            )
            # Scale scatter marker area proportionally to the number of intervals n
            sizes = np.clip(26.0 + 2.2 * n_vals, 30.0, 115.0)
            ax.scatter(
                x_vals,
                y_vals,
                s=sizes,
                color=color,
                edgecolors="white",
                linewidths=0.7,
                zorder=4,
            )

        ax.axhline(0, color="#666666", linestyle=":", linewidth=1)
        ax.set_ylim(-1.08, 1.12)
        ax.set_title(label, fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Within-recording Spearman ρ")
        ax.set_xlabel("Recording number")
        ax.set_xticks(xticks)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="best", fontsize=8.0, framealpha=0.92)

    # Step 2: Add title, layout adjustments, and save 2x2 figure
    pct = int(round(max_eeg_artifact_frac * 100))
    if window_sec is None:
        title_top = f"Within-Recording Stable N2 Bout Spindle–HRV Associations (≤{pct}% EEG Artifact)"
    else:
        title_top = f"Within-Recording {window_sec // 60}-Minute N2 Window Spindle–HRV Associations (≤{pct}% EEG Artifact)"
    fig.suptitle(
        f"{title_top}\nDescriptive Spearman ρ (marker size ∝ interval count n; range in legend); no population-level inference",
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def analyze_recording(
    edf_path: Path,
    window_sec: int | None,
    eeg_channel: str,
    max_eeg_artifact_frac: float = 0.20,
) -> list[dict]:
    """Extract N2 intervals, run ECG HRV analysis, and compute spindle densities for one EDF.

    Args:
        edf_path: Path to the EDF recording.
        window_sec: Fixed window duration in seconds (``>= 300``), or ``None`` to
            analyze each contiguous N2 bout as a single interval.
        eeg_channel: EEG channel label for artifact masking (e.g., ``"C3"``).
        max_eeg_artifact_frac: Maximum tolerated EEG artifact fraction per interval
            (``0.0`` splits bouts at every artifact sample).

    Returns:
        List of per-interval metric dictionaries.
    """
    # Step 1: Load EEG, ECG, hypnogram, artifact mask, and YASA N2 spindles and verify alignment
    stem = edf_path.stem
    subject, recording_part = stem.split("_SP", maxsplit=1)
    recording_number = int(recording_part)

    eeg, eeg_fs, hypnogram, artefacts, art_idx = load_recording(
        edf_path.name, eeg_channel
    )
    ecg_data = read_edf(edf_path, channels=[ECG_CHANNEL])
    ecg = np.asarray(ecg_data["signals"][ECG_CHANNEL], dtype=np.float64)
    ecg_fs = float(ecg_data["fs"][ECG_CHANNEL])

    if ecg_fs != eeg_fs:
        raise ValueError(
            f"{stem}: ECG and {eeg_channel} have different sampling rates "
            f"({ecg_fs:g} vs {eeg_fs:g} Hz); time-resample explicitly before analysis."
        )
    if len(ecg) != len(eeg) or len(hypnogram) != len(eeg):
        raise ValueError(
            f"{stem}: ECG, EEG, and hypnogram lengths differ "
            f"({len(ecg)}, {len(eeg)}, {len(hypnogram)})."
        )

    spindles = _load_n2_spindles(stem)
    spindle_mid = spindles["mid_s"].to_numpy(dtype=float)
    spindle_freq = spindles["frequency_Hz"].to_numpy(dtype=float)
    respiration_channel = _respiration_label(edf_path)
    is_n2 = hypnogram == 2
    clean_eeg = artefacts[:, art_idx] == 0
    # When strict zero-artifact splitting is requested, split N2 bouts at every artifact sample
    base_mask = (is_n2 & clean_eeg) if max_eeg_artifact_frac == 0.0 else is_n2

    # Step 2: Split contiguous N2 runs (full bouts or fixed >=300 s windows)
    rows = []
    interval_idx = 0
    for run_start, run_end in contiguous_runs(base_mask):
        if window_sec is None:
            bounds = [(run_start, run_end)]
        else:
            window_samples = int(round(window_sec * eeg_fs))
            bounds = [
                (start, start + window_samples)
                for start in range(
                    run_start, run_end - window_samples + 1, window_samples
                )
            ]

        # Step 3: Check EEG artifact fraction, count fast/slow spindles, and run ECG HRV pipeline
        for start, end in bounds:
            start_s, end_s = start / eeg_fs, end / eeg_fs
            duration_s = (end - start) / eeg_fs
            clean_eeg_s = float(np.sum(clean_eeg[start:end])) / eeg_fs
            eeg_artifact_fraction = (
                1.0 - (clean_eeg_s / duration_s) if duration_s > 0 else 1.0
            )
            eeg_usable = (clean_eeg_s >= 30.0) and (
                eeg_artifact_fraction <= max_eeg_artifact_frac
            )
            # Normalize spindle counts by clean EEG minutes (not raw duration) to avoid artifact bias
            clean_eeg_min = clean_eeg_s / 60.0

            # Standard 5-minute (300 s) minimum required for reliable LF/HF frequency-domain HRV
            frequency_hrv_eligible = duration_s >= 300.0
            in_window = (spindle_mid >= start_s) & (spindle_mid < end_s)
            n_fast = int(np.sum(in_window & (spindle_freq >= 13.0)))
            n_slow = int(np.sum(in_window & (spindle_freq < 13.0)))

            ecg_metrics = ecg_pipeline.analyze_ecg_segment(
                ecg_seg=ecg[start:end],
                fs=ecg_fs,
                period_idx=0,
                hyp_value=2,
                start_sec=int(round(start_s)),
                length_sec=int(round(duration_s)),
            )
            if not frequency_hrv_eligible:
                ecg_metrics["lf_power"] = np.nan
                ecg_metrics["hf_power"] = np.nan
                ecg_metrics["lf_hf_ratio"] = np.nan
            ecg_usable = int(ecg_metrics["usable_segment"])
            ecg_metrics.update(
                {
                    "subject": subject,
                    "recording_number": recording_number,
                    "recording": stem,
                    "interval_index": interval_idx,
                    "interval_type": "fixed_window" if window_sec else "full_n2_segment",
                    "interval_start_s": start_s,
                    "interval_end_s": end_s,
                    "interval_duration_s": duration_s,
                    "clean_eeg_duration_s": clean_eeg_s,
                    "eeg_artifact_fraction": eeg_artifact_fraction,
                    "ecg_usable_segment": ecg_usable,
                    "eeg_usable_segment": int(eeg_usable),
                    "usable_segment": int(bool(ecg_usable) and eeg_usable),
                    "frequency_hrv_eligible": frequency_hrv_eligible,
                    "eeg_channel": eeg_channel,
                    "detector": "yasa",
                    "total_spindle_count": n_fast + n_slow,
                    "fast_spindle_count": n_fast,
                    "slow_spindle_count": n_slow,
                    "total_spindle_density_per_min": (n_fast + n_slow) / clean_eeg_min
                    if clean_eeg_min > 0
                    else np.nan,
                    "fast_density_per_min": n_fast / clean_eeg_min
                    if clean_eeg_min > 0
                    else np.nan,
                    "slow_density_per_min": n_slow / clean_eeg_min
                    if clean_eeg_min > 0
                    else np.nan,
                    "log10_hf_power": float(np.log10(ecg_metrics["hf_power"]))
                    if np.isfinite(ecg_metrics["hf_power"])
                    and ecg_metrics["hf_power"] > 0
                    else np.nan,
                    "respiration_channel": respiration_channel,
                    "respiration_available": bool(respiration_channel),
                }
            )
            rows.append(ecg_metrics)
            interval_idx += 1

    return rows


def main() -> None:
    """Parse CLI arguments, run N2 spindle-HRV coupling analysis, and save CSVs + plot."""
    # Step 1: Parse and validate CLI arguments (--window-sec >= 300, artifact frac in [0, 1))
    parser = argparse.ArgumentParser(
        description=(
            "Align spindle density and ECG-derived HRV over complete, stable "
            "artifact-free N2 segments."
        )
    )
    parser.add_argument(
        "--window-sec",
        type=int,
        help="Optional fixed windows (minimum 300 s); default uses each full N2 segment.",
    )
    parser.add_argument(
        "--max-eeg-artifact-frac",
        type=float,
        default=0.20,
        help="Maximum tolerated EEG artifact fraction per N2 interval (default: 0.20; use 0.0 for strict zero-artifact splitting).",
    )
    parser.add_argument("--eeg-channel", default="C3")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--edf", nargs="*", help="Optional EDF filenames to analyze.")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Re-render the correlation plot directly from an existing *_by_night.csv report.",
    )
    args = parser.parse_args()

    if args.window_sec is not None and args.window_sec < 300:
        parser.error("--window-sec must be at least 300 for short-term frequency HRV.")
    if not (0.0 <= args.max_eeg_artifact_frac < 1.0):
        parser.error("--max-eeg-artifact-frac must satisfy 0.0 <= frac < 1.0.")

    output_stem = (
        f"n2_window_coupling_{args.window_sec}s"
        if args.window_sec is not None
        else "n2_segment_coupling"
    )
    csv_path = ECG_CSV_DIR / f"{output_stem}.csv"
    by_night_path = REPORTS_DIR / f"{output_stem}_by_night.csv"
    by_subject_path = REPORTS_DIR / f"{output_stem}_by_subject.csv"
    plot_path = ECG_FIG_DIR / f"{output_stem}.png"

    # Step 2: Handle --plot-only fast path or load NeuroKit2 ECG pipeline config
    if args.plot_only:
        if not by_night_path.is_file():
            parser.error(f"Missing report for --plot-only: {by_night_path}")
        by_night = pd.read_csv(by_night_path)
        _plot_night_correlations(
            by_night,
            plot_path,
            window_sec=args.window_sec,
            max_eeg_artifact_frac=args.max_eeg_artifact_frac,
        )
        print(f"Plot: {plot_path}")
        return

    if not args.config.is_file():
        parser.error(f"ECG analysis configuration not found: {args.config}")

    ecg_pipeline.apply_config(ecg_pipeline.load_config(str(args.config)))
    selected_edfs = (
        [DATA_DIR / name for name in args.edf]
        if args.edf
        else list(edf_files)
    )
    missing_edfs = [path for path in selected_edfs if not path.is_file()]
    if missing_edfs:
        parser.error(f"EDF file(s) not found: {', '.join(map(str, missing_edfs))}")

    # Step 3: Analyze all selected EDFs, summarize by night/subject, and save CSVs + plot
    rows = []
    for edf_path in selected_edfs:
        print(f"Analyzing {edf_path.name}...")
        rows.extend(
            analyze_recording(
                edf_path=edf_path,
                window_sec=args.window_sec,
                eeg_channel=args.eeg_channel,
                max_eeg_artifact_frac=args.max_eeg_artifact_frac,
            )
        )

    if not rows:
        raise RuntimeError(
            "No artifact-free N2 segments/windows were found. Check stage/artifact "
            "annotations and the selected channel."
        )

    intervals = pd.DataFrame(rows)

    by_night, by_subject = _summarize_by_night(
        intervals, [edf_path.stem for edf_path in selected_edfs]
    )
    for path in (csv_path, by_night_path, by_subject_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    intervals.to_csv(csv_path, index=False)
    by_night.to_csv(by_night_path, index=False)
    by_subject.to_csv(by_subject_path, index=False)
    _plot_night_correlations(
        by_night,
        plot_path,
        window_sec=args.window_sec,
        max_eeg_artifact_frac=args.max_eeg_artifact_frac,
    )

    usable = intervals["usable_segment"].eq(1)
    print(
        f"Created {len(intervals)} N2 intervals; "
        f"{int(usable.sum())} passed ECG quality filters."
    )
    print(f"Interval features: {csv_path}")
    print(f"Within-recording correlations: {by_night_path}")
    print(f"Participant summaries (descriptive): {by_subject_path}")
    print(f"Plot: {plot_path}")
    if intervals["respiration_available"].any():
        print(
            "Respiration channel(s) were found, but are not yet included as "
            "covariates in this analysis."
        )
    else:
        print("No respiration channel was found; HF-HRV remains respiration-sensitive.")


if __name__ == "__main__":
    main()
