"""Interactively browse full-recording scalp YASA (11–16 Hz) spindle event rasters."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import Button
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from initial_edf_parsing.core.spindle_beatmap import (
    FAST_COLOR,
    SLOW_COLOR,
    compute_shared_hist_xmax,
    plot_spindle_raster,
)

CHANNELS = ("Fp1", "F3", "C3", "C4", "P3")
CHANNEL_TITLES = {
    "Fp1": "Frontal Fp1−A2",
    "F3": "Frontal F3−A2",
    "C3": "Central C3−A2",
    "C4": "Central C4−A1",
    "P3": "Parietal P3−A2",
}
EVENT_CACHE_DIR = PROJECT_ROOT / "outputs" / "spindle_beatmap_events"
F_MIN, F_MAX = 10.75, 16.25
HIST_BIN_HZ = 0.25


def _load_event_cache(cache_path: Path) -> dict:
    with np.load(cache_path) as data:
        expected = {"sleep_duration_h"}
        for channel in CHANNELS:
            expected.update(
                f"{channel}_{field}" for field in ("time_h", "frequency_hz")
            )
        missing = expected.difference(data.files)
        if missing:
            raise ValueError(f"{cache_path} is missing beatmap fields: {sorted(missing)}")
        return {
            "stem": cache_path.stem,
            "sleep_duration_h": float(data["sleep_duration_h"]),
            "events": {
                channel: {
                    "time_h": data[f"{channel}_time_h"].copy(),
                    "frequency_hz": data[f"{channel}_frequency_hz"].copy(),
                }
                for channel in CHANNELS
            },
        }


def _load_all_caches() -> list[dict]:
    cache_paths = sorted(EVENT_CACHE_DIR.glob("*.npz"))
    if not cache_paths:
        raise FileNotFoundError(
            f"No spindle event caches found in {EVENT_CACHE_DIR}. "
            "Run `python -m initial_edf_parsing.spindles.export_spindle_beatmaps` first."
        )
    return [_load_event_cache(path) for path in cache_paths]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Browse full-recording scalp YASA (11–16 Hz) spindle event rasters."
    )
    parser.add_argument(
        "--recording",
        help="Initial recording stem (default: first cached recording).",
    )
    args = parser.parse_args()

    recordings = _load_all_caches()
    stems = [recording["stem"] for recording in recordings]
    if args.recording and args.recording not in stems:
        parser.error(
            f"Recording {args.recording!r} has no beatmap event cache. "
            f"Available: {', '.join(stems)}"
        )

    recording_idx = stems.index(args.recording) if args.recording else 0

    fig = plt.figure(figsize=(14.5, 11.5))
    gs = fig.add_gridspec(
        len(CHANNELS),
        2,
        width_ratios=[11.0, 1.5],
        left=0.11,
        right=0.96,
        top=0.92,
        bottom=0.15,
        wspace=0.04,
        hspace=0.32,
    )
    main_axes: list[plt.Axes] = []
    hist_axes: list[plt.Axes] = []
    for row_idx in range(len(CHANNELS)):
        share_x = main_axes[0] if main_axes else None
        ax = fig.add_subplot(gs[row_idx, 0], sharex=share_x)
        hist_ax = fig.add_subplot(gs[row_idx, 1], sharey=ax)
        main_axes.append(ax)
        hist_axes.append(hist_ax)

    buttons = {
        "prev_recording": Button(
            plt.axes([0.38, 0.04, 0.14, 0.045]), "◀ Recording", color="#e2e8f0"
        ),
        "next_recording": Button(
            plt.axes([0.54, 0.04, 0.14, 0.045]), "Recording ▶", color="#e2e8f0"
        ),
    }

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

    def render() -> None:
        recording = recordings[recording_idx]
        duration_h = recording["sleep_duration_h"]
        hist_xmax = compute_shared_hist_xmax(
            [recording["events"][ch]["frequency_hz"] for ch in CHANNELS],
            f_min=F_MIN,
            f_max=F_MAX,
            hist_bin_hz=HIST_BIN_HZ,
        )

        for row_idx, (ax, hist_ax, channel) in enumerate(
            zip(main_axes, hist_axes, CHANNELS)
        ):
            events = recording["events"][channel]
            ax.clear()
            hist_ax.clear()
            stats = plot_spindle_raster(
                ax,
                events["time_h"],
                events["frequency_hz"],
                t_max_h=duration_h,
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
                fontsize=9.6,
                fontweight="bold",
                loc="left",
            )
            if row_idx < len(CHANNELS) - 1:
                ax.tick_params(axis="x", labelbottom=False)
                hist_ax.tick_params(axis="x", labelbottom=False)
            else:
                hist_ax.set_xlabel("Count", fontsize=8.8)
                hist_ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
            if row_idx == 0:
                hist_ax.set_title("Freq dist.", fontsize=9.2, fontweight="bold")
                ax.legend(
                    handles=legend_handles,
                    loc="upper right",
                    ncol=2,
                    fontsize=8.2,
                    framealpha=0.92,
                )

        main_axes[-1].set_xlabel(
            "Hours after Lights-Off (full recording through Lights-On)"
        )
        fig.suptitle(
            f"[{recording_idx + 1}/{len(recordings)}] {recording['stem']} — "
            f"Full-recording YASA (11–16 Hz) spindle event rasters (0–{duration_h:.2f} h)",
            fontsize=13,
            fontweight="bold",
        )
        fig.canvas.draw_idle()

    def step_recording(delta: int) -> None:
        nonlocal recording_idx
        recording_idx = (recording_idx + delta) % len(recordings)
        render()

    buttons["prev_recording"].on_clicked(lambda _event: step_recording(-1))
    buttons["next_recording"].on_clicked(lambda _event: step_recording(1))

    def on_key(event) -> None:
        if event.key in ("[", "up", "left"):
            step_recording(-1)
        elif event.key in ("]", "down", "right"):
            step_recording(1)

    fig.canvas.mpl_connect("key_press_event", on_key)
    render()
    print(
        f"Loaded {len(recordings)} full-recording spindle rasters. "
        "Up/Down or Left/Right (or [ / ]) switches recordings."
    )
    plt.show()


if __name__ == "__main__":
    main()
