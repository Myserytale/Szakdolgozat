"""
Export Per-Epoch Slow-Wave Band Power (0.75-4 Hz) to CSV
==========================================================
Computes 30-second epoch Welch PSDs across each recording's Lights-Off -> Lights-On
sleep window on channel C3 (interpolating short <=2 epoch artifact gaps and leaving
extended artifact blocks as NaN) and saves 0.75-4 Hz integrated power (uV^2) to:
  outputs/slow_waves_csv/<recording_stem>.csv
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
import numpy as np
from scipy.signal import welch

_CORE_DIR = Path(__file__).resolve().parents[1] / "core"
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from reading_working import DATA_DIR, PROJECT_ROOT, edf_files, load_recording

SLOW_WAVES_CSV_DIR = PROJECT_ROOT / "outputs" / "slow_waves_csv"
BED_WAKE_CSV = DATA_DIR / "Bed-Wake_times_25MAY2010_final.csv"
EPOCH_SEC = 30
WELCH_SEC = 4
MAX_INTERP_GAP_EPOCHS = 2
CSV_COLUMNS = ["epoch", "t_rel_s", "t_hour", "sleep_stage", "slow_wave_uV2"]


def _parse_dt(date_str: str, time_str: str) -> datetime:
    text = f"{date_str.strip()} {time_str.strip()}"
    for fmt in ("%d-%b-%y %H:%M:%S", "%d-%b-%y %H:%M"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            pass
    raise ValueError(f"Unrecognized date/time format: {text!r}")


def get_sleep_window_sec(bed_wake_csv: Path, stem: str) -> tuple[float, float]:
    """Returns (lights_off_sec, lights_on_sec) relative to EDF start."""
    subj, night = stem.split("_SP")
    for line in bed_wake_csv.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split(";")
        if len(parts) >= 8 and parts[0].strip() == subj and parts[1].strip() == night:
            t0 = _parse_dt(parts[2], parts[3])
            toff = _parse_dt(parts[4], parts[5])
            ton = _parse_dt(parts[6], parts[7])
            return (toff - t0).total_seconds(), (ton - t0).total_seconds()
    raise ValueError(f"{stem} not found in {bed_wake_csv}")


def interpolate_short_gaps(
    arr_2d: np.ndarray, valid_mask: np.ndarray, max_gap: int = 2
) -> np.ndarray:
    """Linearly interpolates interior invalid runs of length <= `max_gap` along axis 0."""
    out = arr_2d.copy()
    n = len(valid_mask)
    diff = np.diff(np.concatenate(([0], (~valid_mask).astype(np.int8), [0])))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]

    for s, e in zip(starts, ends):
        if s > 0 and e < n and (e - s) <= max_gap:
            left = out[s - 1]
            right = out[e]
            gap = e - s
            for k in range(gap):
                alpha = (k + 1) / (gap + 1)
                out[s + k] = (1.0 - alpha) * left + alpha * right
    return out


def export_slow_waves_for_recording(edf_name: str, channel: str = "C3") -> Path:
    """Computes and saves per-epoch 0.75-4 Hz slow-wave power CSV for one recording."""
    signal, fs, hypnogram, artefacts, art_idx = load_recording(edf_name, channel)
    art_mask = artefacts[:, art_idx] != 0

    stem = Path(edf_name).stem
    off_s, on_s = get_sleep_window_sec(BED_WAKE_CSV, stem)
    first_sample = max(0, int(round(off_s * fs)))
    last_sample = min(len(signal), int(round(on_s * fs)))

    signal = signal[first_sample:last_sample]
    hypnogram = hypnogram[first_sample:last_sample]
    art_mask = art_mask[first_sample:last_sample]

    epoch_len = fs * EPOCH_SEC
    n_epochs = len(signal) // epoch_len
    nperseg = fs * WELCH_SEC
    step = nperseg // 2
    freqs = np.fft.rfftfreq(nperseg, 1.0 / fs)

    Sxx_spec = np.full((n_epochs, len(freqs)), np.nan, dtype=np.float64)
    hyp_epochs = hypnogram[: n_epochs * epoch_len : epoch_len]

    for ep in range(n_epochs):
        s = ep * epoch_len
        e = s + epoch_len
        sub_psds = []
        for sub_s in range(s, e - nperseg + 1, step):
            sub_e = sub_s + nperseg
            if np.any(art_mask[sub_s:sub_e]):
                continue
            _, p_sub = welch(
                signal[sub_s:sub_e],
                fs=fs,
                window="hann",
                nperseg=nperseg,
                noverlap=0,
                scaling="density",
            )
            sub_psds.append(p_sub)
        if sub_psds:
            Sxx_spec[ep] = np.mean(sub_psds, axis=0)

    valid_spec = ~np.isnan(Sxx_spec[:, 0])
    Sxx_interp = interpolate_short_gaps(Sxx_spec, valid_spec, max_gap=MAX_INTERP_GAP_EPOCHS)
    interp_valid = ~np.isnan(Sxx_interp[:, 0])

    slow_wave_mask = (freqs >= 0.75) & (freqs <= 4.0)
    slow_wave_power = np.full(n_epochs, np.nan, dtype=np.float64)
    slow_wave_power[interp_valid] = np.trapezoid(
        Sxx_interp[interp_valid][:, slow_wave_mask], freqs[slow_wave_mask], axis=1
    )

    SLOW_WAVES_CSV_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = SLOW_WAVES_CSV_DIR / f"{stem}.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        for ep in range(n_epochs):
            t_rel_s = ep * EPOCH_SEC
            val = slow_wave_power[ep]
            writer.writerow(
                [
                    ep,
                    t_rel_s,
                    f"{t_rel_s / 3600.0:.6f}",
                    int(hyp_epochs[ep]),
                    f"{val:.4f}" if np.isfinite(val) else "",
                ]
            )
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export per-epoch 0.75-4 Hz slow-wave power CSVs for all recordings."
    )
    parser.add_argument("--channel", default="C3", help="EEG channel name (default: C3).")
    args = parser.parse_args()

    for edf_path in edf_files:
        out_csv = export_slow_waves_for_recording(edf_path.name, channel=args.channel)
        print(f"Saved {out_csv.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
