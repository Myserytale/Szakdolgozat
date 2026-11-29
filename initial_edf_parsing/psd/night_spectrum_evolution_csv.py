"""
CSV-Backed Full-Night Sleep Spindle & Slow-Wave Evolution
=========================================================
Works purely from pre-extracted CSV files (no raw EDF reading required):
  - Guildford/Bed-Wake_times_25MAY2010_final.csv (Lights-Off / Lights-On windows)
  - outputs/ecg_csv/ecg_analysis_hypno_only_0b_kubios_like.csv (sleep-stage segments)
  - outputs/spindles_csv/yasa/*.csv (detected sleep spindles)
  - outputs/slow_waves_csv/*.csv (per-epoch 0.75-4 Hz slow-wave power)

Discovers all exported CSV recordings and lets you switch interactively across all
nights (Left/Right or [ / ] keys, or bottom buttons) or batch-export all PNGs with
`--export-all`.

Generates a 3-row figure per recording:
  1. Hypnogram (W, REM, N1, N2, N3, N4) over the Lights-Off -> Lights-On window.
  2. Slow Waves (0.75-4 Hz power, uV^2) vs. CSV YASA Spindle Rate (spindles/min).
  3. CSV Sleep Spindle Beat Map (11-16 Hz), rendering each spindle as an amplitude-colored Gaussian glow.
"""

import argparse
from datetime import datetime
from pathlib import Path
import sys
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import numpy as np
import pandas as pd

_CORE_DIR = str(Path(__file__).resolve().parents[1] / "core")
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

from plot_caption import NIGHT_EVOL_FIG_DIR, csv_evolution_caption, savefig_with_caption
from spindle_beatmap import build_spindle_beat_map

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BED_WAKE_CSV = PROJECT_ROOT / "Guildford" / "Bed-Wake_times_25MAY2010_final.csv"
ECG_HYP_CSV = (
    PROJECT_ROOT / "outputs" / "ecg_csv" / "ecg_analysis_hypno_only_0b_kubios_like.csv"
)
SPINDLES_CSV_DIR = PROJECT_ROOT / "outputs" / "spindles_csv"
SLOW_WAVES_CSV_DIR = PROJECT_ROOT / "outputs" / "slow_waves_csv"
OUT_FIG_PATH = NIGHT_EVOL_FIG_DIR / "night_spectrum_evolution_csv.png"
OUT_FIG_DIR = NIGHT_EVOL_FIG_DIR / "per_recording"

DEFAULT_RECORDING = "BB0008_SP3"


def _parse_dt(date_str: str, time_str: str) -> datetime:
    text = f"{date_str.strip()} {time_str.strip()}"
    for fmt in ("%d-%b-%y %H:%M:%S", "%d-%b-%y %H:%M"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            pass
    raise ValueError(f"Unrecognized date/time format: {text!r}")


def load_bed_wake_windows(csv_path: Path) -> dict[str, tuple[float, float]]:
    """Parses Lights-Off and Lights-On offsets (seconds from recording start) per recording."""
    windows: dict[str, tuple[float, float]] = {}
    for line in csv_path.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split(";")
        if len(parts) < 8:
            continue
        subj = parts[0].strip()
        night = parts[1].strip()
        t_start = _parse_dt(parts[2], parts[3])
        t_off = _parse_dt(parts[4], parts[5])
        t_on = _parse_dt(parts[6], parts[7])
        windows[f"{subj}_SP{night}"] = (
            (t_off - t_start).total_seconds(),
            (t_on - t_start).total_seconds(),
        )
    return windows


def discover_csv_recordings() -> list[str]:
    """Finds all recording stems available in both slow_waves_csv and spindles_csv/yasa."""
    sw_stems = {p.stem for p in SLOW_WAVES_CSV_DIR.glob("*.csv")}
    sp_stems = {p.stem for p in (SPINDLES_CSV_DIR / "yasa").glob("*.csv")}
    stems = sorted(sw_stems & sp_stems)
    if not stems:
        raise FileNotFoundError(
            f"No matching CSV recordings found in {SLOW_WAVES_CSV_DIR} and {SPINDLES_CSV_DIR / 'yasa'}."
        )
    return stems


def load_hypnogram_from_ecg_csv(ecg_df: pd.DataFrame, stem: str) -> np.ndarray:
    """Reconstructs the 1 Hz Lights-Off -> Lights-On hypnogram from the preloaded ECG DataFrame."""
    subj, sp_str = stem.split("_SP")
    sub = ecg_df[(ecg_df["subject"] == subj) & (ecg_df["sp"] == int(sp_str))]
    if sub.empty:
        raise ValueError(f"No hypnogram rows for {stem} in {ECG_HYP_CSV}")
    return np.repeat(
        sub["hypno"].to_numpy(dtype=np.int16), sub["length"].to_numpy(dtype=int)
    )


def load_spindle_df(csv_path: Path, off_s: float, on_s: float) -> pd.DataFrame:
    """Loads a spindle CSV and filters events to the [off_s, on_s] sleep window."""
    df = pd.read_csv(csv_path)
    mid_raw = 0.5 * (df["start_s"].to_numpy(float) + df["end_s"].to_numpy(float))
    mask = (mid_raw >= off_s) & (mid_raw <= on_s)
    sub = df.loc[mask].copy()
    sub["mid_rel_s"] = mid_raw[mask] - off_s
    sub["t_hour"] = sub["mid_rel_s"] / 3600.0
    return sub


def rolling_nanmean(arr: np.ndarray, win: int = 5) -> np.ndarray:
    """Centered rolling mean ignoring NaN values."""
    half = win // 2
    out = np.full_like(arr, np.nan, dtype=np.float64)
    for idx in range(len(arr)):
        chunk = arr[max(0, idx - half) : min(len(arr), idx + half + 1)]
        if np.any(np.isfinite(chunk)):
            out[idx] = np.nanmean(chunk)
    return out


def compute_rolling_spindle_rate(
    df: pd.DataFrame, n_epochs: int, epoch_sec: float = 30.0, smooth_win: int = 5
) -> np.ndarray:
    """Computes smoothed spindle rate (spindles/min) across 30s epochs."""
    counts = np.zeros(n_epochs, dtype=np.float64)
    if not df.empty:
        ep_idx = np.floor(df["mid_rel_s"].to_numpy(float) / epoch_sec).astype(int)
        ep_idx = ep_idx[(ep_idx >= 0) & (ep_idx < n_epochs)]
        np.add.at(counts, ep_idx, 1.0)
    rate_per_min = counts * (60.0 / epoch_sec)
    return rolling_nanmean(rate_per_min, win=smooth_win)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive CSV-backed sleep spindle & slow-wave evolution viewer."
    )
    parser.add_argument(
        "--recording",
        default=DEFAULT_RECORDING,
        help=f"Initial recording stem to display (default: {DEFAULT_RECORDING}).",
    )
    parser.add_argument(
        "--export-all",
        action="store_true",
        help="Export PNG figures for all discovered CSV recordings and exit.",
    )
    args = parser.parse_args()

    stems = discover_csv_recordings()
    windows = load_bed_wake_windows(BED_WAKE_CSV)
    ecg_df = pd.read_csv(ECG_HYP_CSV, usecols=["subject", "sp", "hypno", "length"])

    current_idx = stems.index(args.recording) if args.recording in stems else 0
    epoch_sec = 30

    # Reusable figure & 5 persistent axes (avoids twin/colorbar stacking across switches)
    fig = plt.figure(figsize=(14, 9.3))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.85, 1.35, 1.55], hspace=0.38)
    fig.subplots_adjust(left=0.07, right=0.92, top=0.94, bottom=0.105)

    ax_hyp = fig.add_subplot(gs[0])
    ax_sw = fig.add_subplot(gs[1], sharex=ax_hyp)
    ax_sp = ax_sw.twinx()
    ax_beat = fig.add_subplot(gs[2], sharex=ax_hyp)

    # Bottom interactive buttons
    btn_prev = Button(plt.axes([0.33, 0.012, 0.10, 0.034]), "◀ Prev Rec", color="#e2e8f0")
    btn_next = Button(plt.axes([0.44, 0.012, 0.10, 0.034]), "Next Rec ▶", color="#e2e8f0")
    btn_save = Button(plt.axes([0.55, 0.012, 0.10, 0.034]), "Save PNG", color="#fde68a")
    btn_axes = [btn_prev.ax, btn_next.ax, btn_save.ax]

    def render_recording(rec_idx: int) -> str:
        stem = stems[rec_idx]
        if stem not in windows:
            raise RuntimeError(f"{stem} missing from {BED_WAKE_CSV}")
        off_s, on_s = windows[stem]
        sleep_dur_h = (on_s - off_s) / 3600.0
        mid_hour = sleep_dur_h / 2.0

        df_sw = pd.read_csv(SLOW_WAVES_CSV_DIR / f"{stem}.csv")
        slow_wave_power = df_sw["slow_wave_uV2"].to_numpy(dtype=float)

        hyp_1hz = load_hypnogram_from_ecg_csv(ecg_df, stem)
        n_epochs = min(len(hyp_1hz) // epoch_sec, len(slow_wave_power))
        t_hours = np.arange(n_epochs) * epoch_sec / 3600.0
        hyp_epochs = hyp_1hz[: n_epochs * epoch_sec : epoch_sec]
        slow_wave_power = slow_wave_power[:n_epochs]

        yasa_target = load_spindle_df(
            SPINDLES_CSV_DIR / "yasa" / f"{stem}.csv", off_s, on_s
        )
        slow_wave_smooth = rolling_nanmean(slow_wave_power, win=5)
        yasa_rate = compute_rolling_spindle_rate(
            yasa_target, n_epochs, epoch_sec=epoch_sec, smooth_win=5
        )

        t_vals = yasa_target["t_hour"].to_numpy(float)
        f_vals = yasa_target["frequency_Hz"].to_numpy(float)
        amp_vals = yasa_target["amplitude_uV"].to_numpy(float)
        beat_map = build_spindle_beat_map(t_vals, f_vals, amp_vals, t_max_h=sleep_dur_h)
        vmax_amp = float(np.percentile(amp_vals, 98)) if len(amp_vals) else 1.0

        # Clear persistent axes before redrawing
        ax_hyp.cla()
        ax_sw.cla()
        ax_sp.cla()
        ax_sp.patch.set_visible(False)
        ax_sp.xaxis.set_visible(False)
        ax_sp.yaxis.set_label_position("right")
        ax_sp.yaxis.tick_right()
        ax_beat.cla()

        # Row 1: Hypnogram (Guildford codes: 5=Wake, 0=REM, 1=N1, 2=N2, 3=N3, 4=N4)
        stage_to_y = {5: 0.0, 0: 1.0, 1: 2.0, 2: 3.0, 3: 4.0, 4: 5.0}
        hyp_plot = np.full(len(hyp_epochs), np.nan, dtype=float)
        for code, y_val in stage_to_y.items():
            hyp_plot[hyp_epochs == code] = y_val
        ax_hyp.step(t_hours, hyp_plot, where="post", color="#222222", linewidth=1.2)
        ax_hyp.axvline(mid_hour, color="#555555", linestyle="--", linewidth=1.1, alpha=0.8)
        ax_hyp.set_yticks([0, 1, 2, 3, 4, 5])
        ax_hyp.set_yticklabels(["W", "REM", "N1", "N2", "N3", "N4"], fontsize=8.5)
        ax_hyp.set_ylim(-0.4, 5.4)
        ax_hyp.invert_yaxis()
        ax_hyp.set_xlim(0, sleep_dur_h)
        ax_hyp.set_ylabel("Stage")
        ax_hyp.set_title(
            f"[{rec_idx + 1}/{len(stems)}] {stem} (C3) — CSV-Backed Full-Night Spindle & Slow-Wave Evolution",
            fontsize=12,
            fontweight="bold",
        )
        ax_hyp.grid(True, linestyle="--", alpha=0.3)
        ax_hyp.tick_params(labelbottom=False)

        # Row 2: Slow Waves (0.75-4 Hz) vs. CSV Spindle Rate (spindles/min)
        l1 = ax_sw.plot(
            t_hours,
            slow_wave_smooth,
            color="#1f77b4",
            linewidth=1.6,
            label="Slow Waves (0.75–4 Hz, 2.5m avg)",
        )
        l2 = ax_sp.plot(
            t_hours,
            yasa_rate,
            color="#ff7f0e",
            linewidth=1.6,
            label="YASA Spindles (/min, 2.5m avg)",
        )
        ax_sw.axvline(mid_hour, color="#555555", linestyle="--", linewidth=1.1, alpha=0.8)
        ax_sw.set_ylabel(r"Slow Waves 0.75–4 Hz ($\mu V^2$)", color="#1f77b4")
        ax_sp.set_ylabel("Spindle Rate (spindles / min)", color="#ff7f0e")
        ax_sw.tick_params(axis="y", colors="#1f77b4")
        ax_sp.tick_params(axis="y", colors="#ff7f0e")
        ax_sw.tick_params(labelbottom=False)
        ax_sw.set_title(
            "Slow Waves (0.75–4 Hz) vs. CSV Sleep Spindle Rate (YASA, 2.5-min avg)",
            fontsize=10.5,
            fontweight="bold",
        )
        ax_sw.grid(True, linestyle="--", alpha=0.3)
        lines = l1 + l2
        labels = [ln.get_label() for ln in lines]
        ax_sw.legend(lines, labels, loc="upper right", fontsize=8.5, ncol=2)

        # Row 3: CSV Sleep Spindle Beat Map (11-16 Hz)
        im_beat = ax_beat.imshow(
            beat_map,
            origin="lower",
            aspect="auto",
            extent=[0.0, sleep_dur_h, 10.75, 16.25],
            cmap="inferno",
            vmin=0.0,
            vmax=vmax_amp,
            interpolation="bilinear",
        )
        ax_beat.axvline(mid_hour, color="white", linestyle="--", linewidth=1.1, alpha=0.75)
        ax_beat.grid(True, axis="y", color="white", linestyle=":", alpha=0.22)
        ax_beat.set_ylabel("Spindle Freq (Hz)")
        ax_beat.set_xlabel("Time from Lights-Off (hours)")
        ax_beat.tick_params(labelbottom=True)
        ax_beat.set_title(
            f"CSV Sleep Spindle Beat Map (11–16 Hz, n={len(yasa_target)} YASA spindles)",
            fontsize=10.5,
            fontweight="bold",
        )
        cax_beat = ax_beat.inset_axes([1.01, 0.0, 0.014, 1.0])
        cbar = fig.colorbar(im_beat, cax=cax_beat)
        cbar.set_label("Amplitude (µV)", fontsize=8.5)

        print(
            f"[{rec_idx + 1}/{len(stems)}] {stem}: sleep window={sleep_dur_h:.2f}h "
            f"({n_epochs} ep) | YASA CSV spindles={len(yasa_target)}"
        )
        fig.canvas.draw_idle()
        return stem

    def save_fig(out_path: Path, stem: str) -> None:
        for ax_b in btn_axes:
            ax_b.set_visible(False)
        fig.subplots_adjust(bottom=0.07)
        savefig_with_caption(fig, out_path, *csv_evolution_caption(stem), dpi=150)
        fig.subplots_adjust(bottom=0.105)
        for ax_b in btn_axes:
            ax_b.set_visible(True)
        fig.canvas.draw_idle()

    def step_recording(delta: int) -> None:
        nonlocal current_idx
        current_idx = (current_idx + delta) % len(stems)
        render_recording(current_idx)

    def save_current_png(_event=None) -> None:
        stem = stems[current_idx]
        per_rec_path = OUT_FIG_DIR / f"{stem}.png"
        save_fig(per_rec_path, stem)
        save_fig(OUT_FIG_PATH, stem)
        print(f"Saved {per_rec_path} and {OUT_FIG_PATH}")

    def on_key(event) -> None:
        if event.key in ("right", "d", "]"):
            step_recording(1)
        elif event.key in ("left", "a", "["):
            step_recording(-1)
        elif event.key in ("s", "S"):
            save_current_png()

    if args.export_all:
        for i in range(len(stems)):
            stem = render_recording(i)
            out_file = OUT_FIG_DIR / f"{stem}.png"
            save_fig(out_file, stem)
            if i == current_idx:
                save_fig(OUT_FIG_PATH, stem)
        print(f"Exported all {len(stems)} PNG figures to {OUT_FIG_DIR}")
        return

    btn_prev.on_clicked(lambda _: step_recording(-1))
    btn_next.on_clicked(lambda _: step_recording(1))
    btn_save.on_clicked(save_current_png)
    fig.canvas.mpl_connect("key_press_event", on_key)

    active_stem = render_recording(current_idx)
    save_fig(OUT_FIG_PATH, active_stem)
    print(
        f"Saved {OUT_FIG_PATH}. Controls: Left/Right (or [ / ]) to switch across {len(stems)} recordings, S to save."
    )
    plt.show()


if __name__ == "__main__":
    main()
