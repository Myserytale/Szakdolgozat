"""
CSV-Backed Full-Night Sleep Spindle & Slow-Wave Evolution
=========================================================
Works purely from pre-extracted CSV files (no raw EDF reading required):
  - Guildford/Bed-Wake_times_25MAY2010_final.csv (Lights-Off / Lights-On windows)
  - outputs/ecg_csv/ecg_analysis_hypno_only_0b_kubios_like.csv (sleep-stage segments)
  - outputs/spindles_csv/yasa/*.csv (detected YASA sleep spindles)
  - outputs/slow_waves_csv/*.csv (detected YASA slow waves)

Discovers all exported CSV recordings and lets you switch interactively across all
nights (Left/Right or [ / ] keys, or bottom buttons) or batch-export all PNGs with
`--export-all`.
"""

import argparse
from pathlib import Path
import sys
import matplotlib

if "--export-all" in sys.argv and "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from initial_edf_parsing.core.plot_caption import NIGHT_EVOL_FIG_DIR, csv_evolution_caption, savefig_with_caption
from initial_edf_parsing.core.reading_working import (
    BED_WAKE_CSV,
    load_bed_wake_windows,
    plot_hypnogram_step,
    rolling_nanmean,
)
from initial_edf_parsing.core.spindle_beatmap import plot_spindle_raster
from initial_edf_parsing.ecg.ecg import (
    ECG_HYP_CSV,
    SLOW_WAVES_CSV_DIR,
    SPINDLES_CSV_DIR,
    load_hypnogram_from_ecg_csv,
    load_slow_wave_df,
    load_spindle_df,
)

OUT_FIG_DIR = NIGHT_EVOL_FIG_DIR / "per_recording"
DEFAULT_RECORDING = "BB0008_SP3"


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

    # Persistent 2-column GridSpec keeps the marginal histogram separate so cla() never orphans insets
    fig = plt.figure(figsize=(14.4, 9.3))
    gs = fig.add_gridspec(
        3,
        2,
        width_ratios=[13.0, 1.05],
        height_ratios=[0.85, 1.35, 1.55],
        hspace=0.38,
        wspace=0.04,
    )
    fig.subplots_adjust(left=0.07, right=0.96, top=0.94, bottom=0.105)

    ax_hyp = fig.add_subplot(gs[0, 0])
    ax_sw = fig.add_subplot(gs[1, 0], sharex=ax_hyp)
    ax_sp = ax_sw.twinx()
    ax_beat = fig.add_subplot(gs[2, 0], sharex=ax_hyp)
    ax_beat_hist = fig.add_subplot(gs[2, 1], sharey=ax_beat)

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

        sw_target = load_slow_wave_df(
            SLOW_WAVES_CSV_DIR / f"{stem}.csv", off_s, on_s
        )
        hyp_1hz = load_hypnogram_from_ecg_csv(ecg_df, stem)
        n_epochs = len(hyp_1hz) // epoch_sec
        t_hours = np.arange(n_epochs) * epoch_sec / 3600.0
        hyp_epochs = hyp_1hz[: n_epochs * epoch_sec : epoch_sec]

        yasa_target = load_spindle_df(
            SPINDLES_CSV_DIR / "yasa" / f"{stem}.csv", off_s, on_s
        )
        slow_wave_smooth = compute_rolling_spindle_rate(
            sw_target, n_epochs, epoch_sec=epoch_sec, smooth_win=5
        )
        yasa_rate = compute_rolling_spindle_rate(
            yasa_target, n_epochs, epoch_sec=epoch_sec, smooth_win=5
        )

        t_vals = yasa_target["t_hour"].to_numpy(float)
        f_vals = yasa_target["frequency_Hz"].to_numpy(float)

        ax_hyp.cla()
        ax_sw.cla()
        ax_sp.cla()
        ax_sp.patch.set_visible(False)
        ax_sp.xaxis.set_visible(False)
        ax_sp.yaxis.set_label_position("right")
        ax_sp.yaxis.tick_right()
        ax_beat.cla()
        ax_beat_hist.cla()

        # Row 1: Hypnogram
        plot_hypnogram_step(ax_hyp, t_hours, hyp_epochs, xlim=(0.0, sleep_dur_h), mid_x=mid_hour)
        ax_hyp.set_title(
            f"[{rec_idx + 1}/{len(stems)}] {stem} (C3) — CSV-Backed Full-Night Spindle & Slow-Wave Evolution",
            fontsize=12,
            fontweight="bold",
        )
        ax_hyp.tick_params(labelbottom=False)

        # Row 2: YASA Slow Waves (/min) vs. YASA Spindles (/min)
        l1 = ax_sw.plot(
            t_hours,
            slow_wave_smooth,
            color="#1f77b4",
            linewidth=1.6,
            label=f"YASA Slow Waves (/min, n={len(sw_target)}, 2.5m avg)",
        )
        l2 = ax_sp.plot(
            t_hours,
            yasa_rate,
            color="#ff7f0e",
            linewidth=1.6,
            label=f"YASA Spindles (/min, n={len(yasa_target)}, 2.5m avg)",
        )
        ax_sw.axvline(mid_hour, color="#555555", linestyle="--", linewidth=1.1, alpha=0.8)
        ax_sw.set_ylabel("Slow-Wave Rate (events / min)", color="#1f77b4")
        ax_sp.set_ylabel("Spindle Rate (spindles / min)", color="#ff7f0e")
        ax_sw.tick_params(axis="y", colors="#1f77b4")
        ax_sp.tick_params(axis="y", colors="#ff7f0e")
        ax_sw.tick_params(labelbottom=False)
        ax_sw.set_title(
            "YASA Slow Waves (0.3–1.5 Hz) vs. YASA Sleep Spindles (11–16 Hz, 2.5-min avg)",
            fontsize=10.5,
            fontweight="bold",
        )
        ax_sw.grid(True, linestyle="--", alpha=0.3)
        lines = l1 + l2
        ax_sw.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=8.5, ncol=2)

        # Row 3: CSV Sleep Spindle Event Raster (11-16 Hz)
        sp_stats = plot_spindle_raster(
            ax_beat,
            t_vals,
            f_vals,
            t_max_h=sleep_dur_h,
            hist_ax=ax_beat_hist,
            show_ref_label=True,
        )
        ax_beat.axvline(mid_hour, color="#555555", linestyle="--", linewidth=1.1, alpha=0.8)
        ax_beat.set_ylabel("Spindle Freq (Hz)")
        ax_beat.set_xlabel("Time from Lights-Off (hours)")
        ax_beat.tick_params(labelbottom=True)
        ax_beat.set_title(
            f"CSV YASA (11–16 Hz) Sleep Spindle Event Raster — {sp_stats['total']} spindles "
            f"(slow <13 Hz: {sp_stats['slow']} [{sp_stats['slow_pct']:.1f}%] · "
            f"fast ≥13 Hz: {sp_stats['fast']} [{sp_stats['fast_pct']:.1f}%])",
            fontsize=10.5,
            fontweight="bold",
        )
        ax_beat_hist.set_xlabel("Count", fontsize=8.0)
        ax_beat_hist.tick_params(axis="x", labelsize=7.5)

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
        print(f"Saved {per_rec_path}")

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
            save_fig(OUT_FIG_DIR / f"{stem}.png", stem)
        print(f"Exported all {len(stems)} PNG figures to {OUT_FIG_DIR}")
        return

    btn_prev.on_clicked(lambda _: step_recording(-1))
    btn_next.on_clicked(lambda _: step_recording(1))
    btn_save.on_clicked(save_current_png)
    fig.canvas.mpl_connect("key_press_event", on_key)

    render_recording(current_idx)
    print(
        f"Controls: Left/Right (or [ / ]) to switch across {len(stems)} recordings, S to save to {OUT_FIG_DIR}."
    )
    plt.show()


if __name__ == "__main__":
    main()
