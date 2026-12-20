"""Export Panel A (6-min N2 ECG HR + C3 sigma burst trace) for every recording."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from initial_edf_parsing.core.reading_working import PROJECT_ROOT as CORE_ROOT
from initial_edf_parsing.coupling.peri_spindle_hr import (
    DEFAULT_CHANNEL,
    TOP_K_SIGMA_PEAKS,
    ZOOM_DURATION_S,
    select_zoom_n2_window,
)

COUPLING_DATASET_DIR = CORE_ROOT / "outputs" / "coupling_dataset"
OUTPUT_DIR = CORE_ROOT / "outputs" / "figures" / "coupling" / "per_recording"

if __name__ == "__main__":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt


def plot_n2_segment_panel_a(
    rec1: pd.DataFrame,
    rec_sp: pd.DataFrame,
    recording_id: str,
    zoom_start_s: int,
    output_path: Path,
    channel: str = DEFAULT_CHANNEL,
) -> Path:
    """Render the 2-row Panel A trace (ECG HR over C3 sigma + top 4 bursts) for one recording."""
    z0_s = int(zoom_start_s)
    z1_s = int(zoom_start_s + ZOOM_DURATION_S)
    dur_min = (z1_s - z0_s) / 60.0

    c_hr = "#334155"   # dark slate: 10 s smoothed ECG HR (bpm)
    c_sig = "#d95f02"  # orange: 10 s C3 sigma power (11-16 Hz, uV^2)

    z_df = rec1[(rec1["t_start_s"] >= z0_s) & (rec1["t_start_s"] < z1_s)].copy()
    t_min = (z_df["t_start_s"].to_numpy(dtype=float) - z0_s) / 60.0
    hr_raw = z_df["hr_bpm"].to_numpy(dtype=float)
    hr_10s = pd.Series(hr_raw).rolling(10, center=True, min_periods=1).mean().to_numpy(dtype=float)
    sig_10s = (
        z_df["sigma_power_uv2"].rolling(10, center=True, min_periods=1).median().to_numpy(dtype=float)
    )

    # Scale prominence to recording sigma amplitude so lower-amplitude BB0009 nights also get 4 clean bursts.
    sig_clean = np.nan_to_num(sig_10s, nan=float(np.nanmedian(sig_10s)))
    prom = max(1.0, 0.14 * float(np.nanpercentile(sig_clean, 95) - np.nanpercentile(sig_clean, 10)))
    cand_peaks, _ = find_peaks(sig_clean, distance=45, prominence=prom)
    if cand_peaks.size < TOP_K_SIGMA_PEAKS:
        cand_peaks, _ = find_peaks(sig_clean, distance=35)
    top_order = np.argsort(sig_clean[cand_peaks])[::-1][:TOP_K_SIGMA_PEAKS]
    top_peaks = np.sort(cand_peaks[top_order])

    fig, (ax_hr, ax_sig) = plt.subplots(
        2,
        1,
        figsize=(12.2, 4.4),
        sharex=True,
        gridspec_kw={"height_ratios": [0.80, 1.00], "hspace": 0.14},
    )

    for ax in (ax_hr, ax_sig):
        for p_idx in top_peaks:
            ax.axvline(
                t_min[p_idx],
                color=c_sig,
                linestyle="--",
                linewidth=1.3,
                alpha=0.72,
                zorder=2,
            )
        ax.grid(alpha=0.22)

    # Row 1: 1 s raw (thin grey) + 10 s smoothed ECG HR (bold dark slate) + segment mean.
    ax_hr.plot(t_min, hr_raw, color="0.80", linewidth=0.75, zorder=1)
    ax_hr.plot(t_min, hr_10s, color=c_hr, linewidth=2.3, zorder=3)
    ax_hr.scatter(
        t_min[top_peaks],
        hr_10s[top_peaks],
        color=c_hr,
        edgecolors="white",
        linewidths=0.9,
        s=50,
        zorder=5,
    )
    ax_hr.axhline(float(np.nanmean(hr_raw)), color="0.58", linestyle=":", linewidth=0.9, zorder=2)
    z_hr_lo = float(np.nanpercentile(hr_raw, 1)) - 1.5
    z_hr_hi = float(np.nanpercentile(hr_raw, 99)) + 2.8
    ax_hr.set_ylim(z_hr_lo, z_hr_hi)
    ax_hr.set_ylabel("ECG HR\n(bpm)", color=c_hr, fontweight="bold")
    ax_hr.spines[["top", "right"]].set_visible(False)
    plt.setp(ax_hr.get_xticklabels(), visible=False)
    ax_hr.text(
        0.012,
        0.92,
        "10 s smoothed ECG HR (thin grey = 1 s raw)",
        transform=ax_hr.transAxes,
        fontsize=8.3,
        fontweight="bold",
        color=c_hr,
        va="top",
        ha="left",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.85},
    )
    ax_hr.set_title(
        f"Example {dur_min:.0f}-min N2 segment: heart rate rises and falls with sigma bursts "
        f"({recording_id}, {z0_s / 3600.0:.2f}–{z1_s / 3600.0:.2f} h)",
        loc="left",
        fontsize=10.6,
        fontweight="bold",
        color="0.12",
        pad=8,
    )

    # Row 2: C3 11-16 Hz sigma power (uV^2) + discrete C3 spindle ticks along the top.
    z_spindles = rec_sp[(rec_sp["peak_s"] >= z0_s) & (rec_sp["peak_s"] < z1_s)]
    z_sp_min = (z_spindles["peak_s"].to_numpy(dtype=float) - z0_s) / 60.0

    ax_sig.fill_between(t_min, 0.0, sig_10s, color=c_sig, alpha=0.15, zorder=2)
    ax_sig.plot(t_min, sig_10s, color=c_sig, linewidth=2.2, zorder=3)
    ax_sig.scatter(
        t_min[top_peaks],
        sig_10s[top_peaks],
        color=c_sig,
        edgecolors="white",
        linewidths=0.9,
        s=50,
        zorder=5,
    )
    sig_hi = float(np.nanmax(sig_10s)) * 1.35
    ax_sig.set_ylim(0.0, sig_hi)
    ax_sig.vlines(
        z_sp_min,
        sig_hi * 0.90,
        sig_hi * 0.97,
        color="#0f172a",
        linewidth=1.35,
        alpha=0.80,
        zorder=4,
    )
    ax_sig.text(
        0.012,
        0.86,
        f"{channel} sigma power (11–16 Hz)  ·  top ticks = {len(z_spindles)} detected {channel} spindles  ·  dashed lines = top {len(top_peaks)} bursts",
        transform=ax_sig.transAxes,
        fontsize=8.2,
        fontweight="bold",
        color=c_sig,
        va="top",
        ha="left",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.88},
    )

    ax_sig.set_xlim(0.0, dur_min)
    ax_sig.set_xticks(np.arange(0.0, dur_min + 0.1, 1.0))
    ax_sig.set_xlabel(f"Time within N2 segment (minutes; 0 min = {z0_s / 3600.0:.2f} h)")
    ax_sig.set_ylabel(f"{channel} sigma\n(µV²)", color=c_sig, fontweight="bold")
    ax_sig.tick_params(axis="y", colors=c_sig)
    ax_sig.spines[["top", "right"]].set_visible(False)
    ax_sig.spines["left"].set_color(c_sig)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.90, bottom=0.14)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", default=DEFAULT_CHANNEL)
    args = parser.parse_args()

    # Load timeseries_1s.csv and spindles.csv once across all 14 recordings.
    ts1 = pd.read_csv(
        COUPLING_DATASET_DIR / "timeseries_1s.csv",
        usecols=["recording_id", "t_start_s", "stage_code", "sigma_power_uv2", "hr_bpm"],
    )
    sp = pd.read_csv(
        COUPLING_DATASET_DIR / "spindles.csv",
        usecols=["recording_id", "channel", "stage_code", "peak_s"],
    )
    sp = sp[sp["channel"] == args.channel]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for rec_id, rec1 in ts1.groupby("recording_id", sort=True):
        rec1 = rec1.sort_values("t_start_s").reset_index(drop=True)
        rec_sp = sp[sp["recording_id"] == rec_id].sort_values("peak_s").reset_index(drop=True)
        z0 = select_zoom_n2_window(rec1, zoom_dur_s=ZOOM_DURATION_S)
        out_path = OUTPUT_DIR / f"{rec_id}.png"
        plot_n2_segment_panel_a(rec1, rec_sp, str(rec_id), z0, out_path, channel=args.channel)
        print(f"Saved: {out_path} (6-min N2 window: {z0 / 3600.0:.2f}–{(z0 + ZOOM_DURATION_S) / 3600.0:.2f} h)")


if __name__ == "__main__":
    main()
