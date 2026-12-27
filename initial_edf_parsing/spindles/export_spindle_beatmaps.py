"""
Export per-recording frontal, central, and parietal YASA (11–16 Hz) spindle rasters.

For each EDF recording, this script:
1. Loads 5 scalp EEG channels (`Fp1`, `F3`, `C3`, `C4`, `P3`) in µV at `fs` Hz (256 Hz)
   along with the hypnogram and per-channel artifact masks.
2. Detects YASA spindles in clean N2–N4 sleep (`STAGES = (2, 3, 4)`) and restricts
   events to the Lights-Off -> Lights-On sleep window.
3. Saves a compressed `.npz` event cache (`outputs/.../spindle_beatmap_events/<stem>.npz`)
   containing `time_h` (hours from Lights-Off), `frequency_hz`, and `amplitude_uv`.
4. Renders a 5-row raster + frequency-histogram figure (`<stem>.png`) showing slow
   (<13 Hz) vs. fast (>=13 Hz) spindle distributions across the night.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

# Use non-interactive Agg backend so PNG rendering works headlessly in worker processes.
matplotlib.use("Agg")

from initial_edf_parsing.core.paths import (
    DATA_DIR,
    PROJECT_ROOT,
    SPINDLE_BEATMAPS_FIG_DIR as OUTPUT_DIR,
    SPINDLE_BEATMAP_EVENTS_DIR as EVENT_CACHE_DIR,
)
from initial_edf_parsing.core.reading_working import (
    edf_files,
    get_sleep_window_sec,
    load_multichannel_recording,
)
from initial_edf_parsing.core.spindle_beatmap import (
    FAST_COLOR,
    SLOW_COLOR,
    compute_shared_hist_xmax,
    plot_spindle_raster,
)
from initial_edf_parsing.spindles.spindles import detect_yasa_spindles_multichannel

# 5-channel anterior-to-posterior montage (frontal -> central -> parietal).
CHANNELS = ("Fp1", "F3", "C3", "C4", "P3")
CHANNEL_TITLES = {
    "Fp1": "Frontal Fp1−A2",
    "F3": "Frontal F3−A2",
    "C3": "Central C3−A2",
    "C4": "Central C4−A1",
    "P3": "Parietal P3−A2",
}
STAGES = (2, 3, 4)  # NREM N2, N3, N4
FREQ_SP = (11, 16)  # Spindle passband in Hz
F_MIN, F_MAX = 10.75, 16.25  # Y-axis frequency limits for raster & histogram bins
HIST_BIN_HZ = 0.25  # Histogram bin width in Hz


@dataclass
class BeatmapExportResult:
    """Summary returned by `_process_edf_worker` for one exported recording."""

    edf_name: str
    out_path: Path
    counts_summary: str


def _collect_recording(edf_path: Path) -> dict:
    """Load 5 EEG channels, detect YASA spindles, and crop to the sleep window.

    Returns
    -------
    dict
        Keys: `stem` (str), `sleep_duration_h` (float hours), and `events`
        mapping each channel to `{"time_h", "frequency_hz", "amplitude_uv"}` 1D
        float arrays (all cropped to `[0, sleep_duration_h]` with finite values).
    """
    # Step 1: Load 5 EEG channels + hypnogram/artifacts and clamp Lights-Off/On bounds.
    stem = edf_path.stem
    signals, fs, hypnogram, artefacts, art_idx_map = load_multichannel_recording(
        edf_path.name, channels=CHANNELS
    )
    # Clamp Lights-Off / Lights-On bounds to [0, recording_duration_s].
    lights_off_s, lights_on_s = get_sleep_window_sec(stem)
    duration_s = len(hypnogram) / fs
    lights_off_s = max(0.0, lights_off_s)
    lights_on_s = min(duration_s, lights_on_s)
    if lights_on_s <= lights_off_s:
        raise ValueError(f"{stem}: invalid Lights-Off/Lights-On interval.")

    # Step 2: Detect YASA spindles independently on each of the 5 channels.
    spindles_by_channel = detect_yasa_spindles_multichannel(
        signals,
        fs,
        hypnogram,
        artefacts,
        art_idx_map,
        stage_code=STAGES,
        freq_sp=FREQ_SP,
    )
    sleep_duration_h = (lights_on_s - lights_off_s) / 3600.0
    channel_events: dict[str, dict[str, np.ndarray]] = {}

    # Step 3: Convert spindle midpoints to hours since Lights-Off and crop to the sleep window.
    for channel in CHANNELS:
        detections = spindles_by_channel[channel]
        # Convert spindle midpoint from sample index -> seconds -> hours since Lights-Off.
        midpoints_h = np.asarray(
            [
                (0.5 * (sp["start"] + sp["end"]) / fs - lights_off_s) / 3600.0
                for sp in detections
            ],
            dtype=float,
        )
        freqs = np.asarray([sp["freq"] for sp in detections], dtype=float)
        amplitudes = np.asarray([sp["peak_amp"] for sp in detections], dtype=float)
        # Keep only events whose midpoint falls inside the sleep window with finite metrics.
        keep = (
            (midpoints_h >= 0.0)
            & (midpoints_h <= sleep_duration_h)
            & np.isfinite(freqs)
            & np.isfinite(amplitudes)
        )
        channel_events[channel] = {
            "time_h": midpoints_h[keep],
            "frequency_hz": freqs[keep],
            "amplitude_uv": amplitudes[keep],
        }

    return {
        "stem": stem,
        "sleep_duration_h": sleep_duration_h,
        "events": channel_events,
    }


def _render_recording(recording: dict) -> Path:
    """Render the 5-channel spindle time-frequency raster + marginal histogram PNG."""
    # Step 1: Set up the 5x2 GridSpec figure and shared histogram x-axis limit.
    stem = recording["stem"]
    sleep_duration_h = recording["sleep_duration_h"]

    # 5 rows x 2 columns: wide raster on the left, narrow frequency histogram on the right.
    fig = plt.figure(figsize=(15.2, 9.2), constrained_layout=True)
    gs = fig.add_gridspec(
        len(CHANNELS),
        2,
        width_ratios=[11.0, 1.5],
        wspace=0.04,
        hspace=0.28,
    )

    # Use a common histogram x-axis max across all 5 channels so counts are directly comparable.
    hist_xmax = compute_shared_hist_xmax(
        [recording["events"][ch]["frequency_hz"] for ch in CHANNELS],
        f_min=F_MIN,
        f_max=F_MAX,
        hist_bin_hz=HIST_BIN_HZ,
    )

    # Step 2: Plot each channel's time-frequency spindle raster and side frequency histogram.
    main_axes: list[plt.Axes] = []
    hist_axes: list[plt.Axes] = []
    for row_idx, channel in enumerate(CHANNELS):
        # Share X across all rasters (aligned time axis) and Y between each raster & its histogram.
        share_x = main_axes[0] if main_axes else None
        ax = fig.add_subplot(gs[row_idx, 0], sharex=share_x)
        hist_ax = fig.add_subplot(gs[row_idx, 1], sharey=ax)
        main_axes.append(ax)
        hist_axes.append(hist_ax)

        events = recording["events"][channel]
        stats = plot_spindle_raster(
            ax,
            events["time_h"],
            events["frequency_hz"],
            t_max_h=sleep_duration_h,
            f_min=F_MIN,
            f_max=F_MAX,
            marker_size=11.0,
            alpha=0.68,
            hist_ax=hist_ax,
            hist_bin_hz=HIST_BIN_HZ,
            hist_xmax=hist_xmax,
            show_ref_label=(row_idx == 0),
        )
        ax.set_ylabel(f"{CHANNEL_TITLES[channel]}\nFreq (Hz)", fontsize=9.0)
        ax.set_title(
            f"{CHANNEL_TITLES[channel]} — {stats['total']} spindles "
            f"(slow <13 Hz: {stats['slow']} [{stats['slow_pct']:.1f}%] · "
            f"fast ≥13 Hz: {stats['fast']} [{stats['fast_pct']:.1f}%])",
            fontsize=9.8,
            fontweight="bold",
            loc="left",
        )
        # Hide inner X tick labels on upper rows to reduce clutter.
        if row_idx < len(CHANNELS) - 1:
            ax.tick_params(axis="x", labelbottom=False)
            hist_ax.tick_params(axis="x", labelbottom=False)
        else:
            hist_ax.set_xlabel("Count", fontsize=8.8)
            hist_ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
        if row_idx == 0:
            hist_ax.set_title("Freq dist.", fontsize=9.2, fontweight="bold")

    main_axes[-1].set_xlabel("Time from Lights-Off (hours)", fontsize=10.0)
    main_axes[-1].xaxis.set_major_locator(MaxNLocator(nbins=10))

    # Step 3: Add slow/fast legend, figure title, and save the PNG to disk.
    # Build a manual legend showing the slow (<13 Hz) vs. fast (>=13 Hz) color encoding.
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=SLOW_COLOR,
            markersize=6.5,
            label="Slow (<13 Hz)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=FAST_COLOR,
            markersize=6.5,
            label="Fast (≥13 Hz)",
        ),
    ]
    main_axes[0].legend(
        handles=legend_handles,
        loc="upper right",
        ncol=2,
        fontsize=8.2,
        framealpha=0.92,
        borderpad=0.3,
    )

    fig.suptitle(
        f"{stem} — Frontal, Central & Parietal YASA (11–16 Hz) Spindle Event Rasters (clean N2–N4)",
        fontsize=13,
        fontweight="bold",
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{stem}.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def _save_event_cache(recording: dict) -> Path:
    """Save flattened per-channel spindle arrays to a compressed `.npz` cache file."""
    payload = {"sleep_duration_h": np.asarray(recording["sleep_duration_h"])}
    for channel in CHANNELS:
        for field in ("time_h", "frequency_hz", "amplitude_uv"):
            payload[f"{channel}_{field}"] = recording["events"][channel][field]

    EVENT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = EVENT_CACHE_DIR / f"{recording['stem']}.npz"
    np.savez_compressed(cache_path, **payload)
    return cache_path


def _process_edf_worker(edf_path: Path) -> BeatmapExportResult:
    """Picklable worker wrapper to collect, cache, and render one EDF raster."""
    recording = _collect_recording(edf_path)
    _save_event_cache(recording)
    out_path = _render_recording(recording)
    counts = ", ".join(
        f"{channel}={len(recording['events'][channel]['time_h'])}"
        for channel in CHANNELS
    )
    return BeatmapExportResult(
        edf_name=edf_path.name,
        out_path=out_path,
        counts_summary=counts,
    )


def main() -> None:
    """CLI entry point: parse arguments and export beatmap rasters across EDFs."""
    # Step 1: Parse CLI arguments and validate that all requested EDF paths exist.
    parser = argparse.ArgumentParser(
        description="Export full scalp YASA (11–16 Hz) spindle event rasters for EDF recordings."
    )
    parser.add_argument(
        "--edf",
        nargs="+",
        help="Optional EDF filenames to export (default: all available recordings).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(6, os.cpu_count() or 1),
        help="Parallel worker processes across EDFs (default: min(6, CPU count); 1 = sequential).",
    )
    args = parser.parse_args()
    selected_edfs = (
        [DATA_DIR / name for name in args.edf] if args.edf else list(edf_files)
    )
    missing_edfs = [path for path in selected_edfs if not path.is_file()]
    if missing_edfs:
        parser.error(f"EDF file(s) not found: {', '.join(map(str, missing_edfs))}")

    # Step 2: Export rasters sequentially or across parallel worker processes.
    n_workers = max(1, int(args.workers))
    if n_workers <= 1 or len(selected_edfs) <= 1:
        results = [_process_edf_worker(edf_path) for edf_path in selected_edfs]
    else:
        print(
            f"Exporting {len(selected_edfs)} YASA (11–16 Hz) spindle rasters "
            f"across {n_workers} workers..."
        )
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_process_edf_worker, selected_edfs))

    # Step 3: Print output file paths and per-channel spindle counts.
    for res in results:
        print(f"Saved {res.out_path.relative_to(PROJECT_ROOT)} ({res.counts_summary})")


if __name__ == "__main__":
    main()
