"""Export per-recording frontal, central, and parietal spindle beat maps."""

from datetime import datetime
from pathlib import Path
import argparse
import sys

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = PROJECT_ROOT / "initial_edf_parsing" / "core"
SPINDLE_DIR = PROJECT_ROOT / "initial_edf_parsing" / "spindles"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(CORE_DIR))
sys.path.insert(0, str(SPINDLE_DIR))

from plot_caption import savefig_with_caption
from reading_working import DATA_DIR, edf_files, load_multichannel_recording
from spindle_beatmap import build_spindle_beat_map
from spindles import detect_yasa_spindles_multichannel

CHANNELS = ("Fp1", "F3", "C3", "C4", "P3")
CHANNEL_TITLES = {
    "Fp1": "Frontal Fp1−A2",
    "F3": "Frontal F3−A2",
    "C3": "Central C3−A2",
    "C4": "Central C4−A1",
    "P3": "Parietal P3−A2",
}
STAGES = (2, 3, 4)
F_MIN, F_MAX = 10.75, 16.25
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "figures" / "spindle_beatmaps"
EVENT_CACHE_DIR = PROJECT_ROOT / "outputs" / "spindle_beatmap_events"
BED_WAKE_PATH = DATA_DIR / "Bed-Wake_times_25MAY2010_final.csv"
CAPTION = (
    "Figure Legend — Frontal, Central, and Parietal Sleep-Spindle Beat Maps",
    (
        "Data & Method: YASA detections from Fp1−A2, F3−A2, C3−A2, C4−A1, and P3−A2 during clean N2–N4, shown from Lights-Off to Lights-On for each recording. Each event is rendered at its midpoint as an amplitude-weighted 2D Gaussian glow (vertical sigma 0.16 Hz; visible support about ±0.56 Hz). All maps use a shared amplitude scale.",
        "Interpretation: Rows compare frontal, central, and parietal frequency distributions by channel and time. The dashed 13-Hz line is a conventional reference cutoff, not evidence that slow and fast spindles form distinct bands on any single channel. Dense overlapping events form a ribbon; this represents event density and amplitude-weighted overlap, not a continuous oscillation.",
    ),
)


def _parse_datetime(date_str: str, time_str: str) -> datetime:
    text = f"{date_str.strip()} {time_str.strip()}"
    for fmt in ("%d-%b-%y %H:%M:%S", "%d-%b-%y %H:%M"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            pass
    raise ValueError(f"Unrecognized date/time format: {text!r}")


def _sleep_window_seconds(stem: str) -> tuple[float, float]:
    subject, recording = stem.split("_SP", maxsplit=1)
    for line in BED_WAKE_PATH.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split(";")
        if (
            len(parts) >= 8
            and parts[0].strip() == subject
            and parts[1].strip() == recording
        ):
            start = _parse_datetime(parts[2], parts[3])
            lights_off = _parse_datetime(parts[4], parts[5])
            lights_on = _parse_datetime(parts[6], parts[7])
            return (
                (lights_off - start).total_seconds(),
                (lights_on - start).total_seconds(),
            )
    raise ValueError(f"{stem} not found in {BED_WAKE_PATH}")


def _collect_recording(edf_path: Path) -> dict:
    stem = edf_path.stem
    signals, fs, hypnogram, artefacts, art_idx_map = load_multichannel_recording(
        edf_path.name, channels=CHANNELS
    )
    lights_off_s, lights_on_s = _sleep_window_seconds(stem)
    duration_s = len(hypnogram) / fs
    lights_off_s = max(0.0, lights_off_s)
    lights_on_s = min(duration_s, lights_on_s)
    if lights_on_s <= lights_off_s:
        raise ValueError(f"{stem}: invalid Lights-Off/Lights-On interval.")

    spindles_by_channel = detect_yasa_spindles_multichannel(
        signals,
        fs,
        hypnogram,
        artefacts,
        art_idx_map,
        stage_code=STAGES,
    )
    sleep_duration_h = (lights_on_s - lights_off_s) / 3600.0
    channel_events: dict[str, dict[str, np.ndarray]] = {}
    all_amplitudes = []

    for channel in CHANNELS:
        detections = spindles_by_channel[channel]
        midpoints_h = np.asarray(
            [
                (0.5 * (sp["start"] + sp["end"]) / fs - lights_off_s) / 3600.0
                for sp in detections
            ],
            dtype=float,
        )
        freqs = np.asarray([sp["freq"] for sp in detections], dtype=float)
        amplitudes = np.asarray([sp["peak_amp"] for sp in detections], dtype=float)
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
        all_amplitudes.extend(amplitudes[keep].tolist())

    return {
        "stem": stem,
        "sleep_duration_h": sleep_duration_h,
        "events": channel_events,
        "amplitudes": all_amplitudes,
    }


def _render_recording(recording: dict, vmax: float) -> Path:
    stem = recording["stem"]
    sleep_duration_h = recording["sleep_duration_h"]
    fig, axes = plt.subplots(
        len(CHANNELS),
        1,
        figsize=(15, 8.5),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    image = None

    for ax, channel in zip(axes, CHANNELS):
        events = recording["events"][channel]
        beat_map = build_spindle_beat_map(
            events["time_h"],
            events["frequency_hz"],
            events["amplitude_uv"],
            t_max_h=sleep_duration_h,
            f_min=F_MIN,
            f_max=F_MAX,
            n_x=2400,
            n_y=220,
            sigma_y_hz=0.16,
        )
        image = ax.imshow(
            beat_map,
            origin="lower",
            aspect="auto",
            extent=[0.0, sleep_duration_h, F_MIN, F_MAX],
            cmap="inferno",
            vmin=0.0,
            vmax=vmax,
            interpolation="bilinear",
        )
        ax.axhline(13.0, color="white", linestyle="--", linewidth=1.0, alpha=0.8)
        ax.text(
            0.995,
            13.04,
            "13 Hz reference",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="bottom",
            color="white",
            fontsize=8,
            bbox={"facecolor": "#222222", "alpha": 0.55, "edgecolor": "none"},
        )
        ax.set_ylabel(f"{CHANNEL_TITLES[channel]}\nFrequency (Hz)")
        ax.set_yticks(np.arange(11, 16.1, 1))
        ax.set_title(f"{CHANNEL_TITLES[channel]} — {len(events['time_h'])} spindles")
        ax.grid(axis="y", color="white", linestyle=":", linewidth=0.6, alpha=0.25)

    axes[-1].set_xlabel("Time from Lights-Off (hours)")
    axes[-1].xaxis.set_major_locator(MaxNLocator(nbins=10))
    fig.suptitle(
        f"{stem} — Frontal, Central & Parietal YASA Spindle Beat Maps (clean N2–N4)",
        fontsize=13,
        fontweight="bold",
    )
    if image is None:
        raise RuntimeError(f"No channel maps were rendered for {stem}.")
    colorbar = fig.colorbar(image, ax=axes, location="right", shrink=0.94, pad=0.02)
    colorbar.set_label("Peak spindle amplitude (µV; shared scale)")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{stem}.png"
    savefig_with_caption(fig, out_path, *CAPTION, dpi=160)
    plt.close(fig)
    return out_path


def _save_event_cache(recording: dict) -> Path:
    payload = {"sleep_duration_h": np.asarray(recording["sleep_duration_h"])}
    for channel in CHANNELS:
        for field in ("time_h", "frequency_hz", "amplitude_uv"):
            payload[f"{channel}_{field}"] = recording["events"][channel][field]

    EVENT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = EVENT_CACHE_DIR / f"{recording['stem']}.npz"
    np.savez_compressed(cache_path, **payload)
    return cache_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export full scalp spindle beat maps for all EDF recordings."
    )
    parser.add_argument(
        "--edf",
        nargs="+",
        help="Optional EDF filenames to export (default: all available recordings).",
    )
    args = parser.parse_args()
    selected_edfs = (
        [DATA_DIR / name for name in args.edf]
        if args.edf
        else list(edf_files)
    )
    missing_edfs = [path for path in selected_edfs if not path.is_file()]
    if missing_edfs:
        parser.error(f"EDF file(s) not found: {', '.join(map(str, missing_edfs))}")

    recordings = []
    all_amplitudes = []
    for edf_path in selected_edfs:
        print(f"Detecting channel-specific spindles: {edf_path.name}")
        recording = _collect_recording(edf_path)
        all_amplitudes.extend(recording["amplitudes"])
        recordings.append(recording)

    vmax = float(np.percentile(all_amplitudes, 98)) if all_amplitudes else 1.0
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0

    for recording in recordings:
        _save_event_cache(recording)
        out_path = _render_recording(recording, vmax)
        counts = ", ".join(
            f"{channel}={len(recording['events'][channel]['time_h'])}"
            for channel in CHANNELS
        )
        print(f"Saved {out_path.relative_to(PROJECT_ROOT)} ({counts})")


if __name__ == "__main__":
    main()
