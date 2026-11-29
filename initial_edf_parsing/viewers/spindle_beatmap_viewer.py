"""Interactively browse full-recording scalp spindle beatmaps."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.widgets import Button
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = PROJECT_ROOT / "initial_edf_parsing" / "core"
sys.path.insert(0, str(CORE_DIR))

from spindle_beatmap import build_spindle_beat_map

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


def _load_event_cache(cache_path: Path) -> dict:
    with np.load(cache_path) as data:
        expected = {"sleep_duration_h"}
        for channel in CHANNELS:
            expected.update(
                f"{channel}_{field}"
                for field in ("time_h", "frequency_hz", "amplitude_uv")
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
                    "amplitude_uv": data[f"{channel}_amplitude_uv"].copy(),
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
        description="Browse full-recording scalp spindle beatmaps."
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

    amplitude_arrays = [
        recording["events"][channel]["amplitude_uv"]
        for recording in recordings
        for channel in CHANNELS
        if len(recording["events"][channel]["amplitude_uv"])
    ]
    amplitudes = (
        np.concatenate(amplitude_arrays)
        if amplitude_arrays
        else np.array([], dtype=float)
    )
    vmax = float(np.percentile(amplitudes, 98)) if len(amplitudes) else 1.0
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0
    norm = Normalize(vmin=0.0, vmax=vmax)

    recording_idx = stems.index(args.recording) if args.recording else 0

    fig, axes = plt.subplots(
        len(CHANNELS), 1, figsize=(14, 12), sharex=True, sharey=True
    )
    fig.subplots_adjust(left=0.14, right=0.90, top=0.93, bottom=0.18, hspace=0.27)
    mappable = plt.cm.ScalarMappable(norm=norm, cmap="inferno")
    colorbar = fig.colorbar(
        mappable, ax=axes, location="right", shrink=0.95, pad=0.02
    )
    colorbar.set_label("Peak spindle amplitude (µV; shared scale)")

    buttons = {
        "prev_recording": Button(
            plt.axes([0.38, 0.045, 0.14, 0.045]), "◀ Recording", color="#e2e8f0"
        ),
        "next_recording": Button(
            plt.axes([0.54, 0.045, 0.14, 0.045]), "Recording ▶", color="#e2e8f0"
        ),
    }

    def render() -> None:
        recording = recordings[recording_idx]
        duration_h = recording["sleep_duration_h"]

        for ax, channel in zip(axes, CHANNELS):
            events = recording["events"][channel]
            n_events = len(events["time_h"])
            beat_map = build_spindle_beat_map(
                events["time_h"],
                events["frequency_hz"],
                events["amplitude_uv"],
                t_max_h=duration_h,
                f_min=F_MIN,
                f_max=F_MAX,
                n_x=2400,
                n_y=220,
                sigma_y_hz=0.16,
            )

            ax.clear()
            ax.imshow(
                beat_map,
                origin="lower",
                aspect="auto",
                extent=[0.0, duration_h, F_MIN, F_MAX],
                cmap="inferno",
                norm=norm,
                interpolation="bilinear",
            )
            ax.axhline(13.0, color="white", linestyle="--", linewidth=1.0, alpha=0.8)
            ax.set_ylabel(f"{CHANNEL_TITLES[channel]}\nFrequency (Hz)")
            ax.set_yticks(np.arange(11, 16.1, 1))
            ax.set_title(f"{CHANNEL_TITLES[channel]} — {n_events} spindles")
            ax.grid(axis="y", color="white", linestyle=":", linewidth=0.6, alpha=0.25)
            ax.set_xlim(0.0, duration_h)

        axes[-1].set_xlabel(
            "Hours after Lights-Off (full recording through Lights-On)"
        )
        fig.suptitle(
            f"{recording['stem']} — Full-recording spindle beatmaps "
            f"(0–{duration_h:.2f} h)",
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
        if event.key in ("[", "up"):
            step_recording(-1)
        elif event.key in ("]", "down"):
            step_recording(1)

    fig.canvas.mpl_connect("key_press_event", on_key)
    render()
    print(
        f"Loaded {len(recordings)} full-recording beatmaps. "
        "Up/Down (or [ / ]) switches recordings."
    )
    plt.show()


if __name__ == "__main__":
    main()
