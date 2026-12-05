"""Slow-wave-locked fast and slow sigma envelope coupling across 14 EDFs."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import pyedflib
from scipy.signal import butter, hilbert, sosfiltfilt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from initial_edf_parsing.core.reading_working import DATA_DIR, edf_files, load_recording
from initial_edf_parsing.psd.export_slow_waves_csv import detect_yasa_slow_waves

HALF_SEC = 1.5
FAST_BAND = (13.0, 16.0)
SLOW_BAND = (11.0, 13.0)


def _is_edf_inverted(edf_path: Path, channel: str) -> bool:
    """Returns True when the EDF header stores negative-up polarity."""
    with pyedflib.EdfReader(str(edf_path)) as edf:
        labels = edf.getSignalLabels()
        h = edf.getSignalHeader(labels.index(channel))
    return float(h["physical_max"]) < float(h["physical_min"])


def _hilbert_envelope(signal: np.ndarray, fs: int, band: tuple[float, float]) -> np.ndarray:
    sos = butter(4, band, btype="bandpass", fs=fs, output="sos")
    return np.abs(hilbert(sosfiltfilt(sos, signal)))


def process_recording(task: tuple[str, str, tuple[int, ...]]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Extracts mean SW ERP and % change fast/slow sigma envelopes for one EDF."""
    edf_name, channel, stages = task
    signal, fs, hyp, art, art_idx = load_recording(edf_name, channel)
    signal = np.asarray(signal, dtype=np.float64)
    if _is_edf_inverted(DATA_DIR / edf_name, channel):
        signal = -signal

    df_sw = detect_yasa_slow_waves(signal, fs, hyp, art, art_idx, channel=channel, stage_code=stages)
    fast_env = _hilbert_envelope(signal, fs, FAST_BAND)
    slow_env = _hilbert_envelope(signal, fs, SLOW_BAND)

    half = int(round(HALF_SEC * fs))
    win_len = 2 * half + 1
    art_col = art[:, art_idx]
    n_samples = len(signal)

    erp_sum = np.zeros(win_len, dtype=np.float64)
    fast_sum = np.zeros(win_len, dtype=np.float64)
    slow_sum = np.zeros(win_len, dtype=np.float64)
    n_sw = 0

    for t_peak in df_sw["NegPeak"].to_numpy(float) if not df_sw.empty else ():
        c = int(round(t_peak * fs))
        s, e = c - half, c + half + 1
        if s < 0 or e > n_samples or np.any(art_col[s:e] != 0):
            continue
        seg = signal[s:e]
        erp_sum += seg - seg.mean()
        fast_sum += fast_env[s:e]
        slow_sum += slow_env[s:e]
        n_sw += 1

    if n_sw == 0:
        nan_arr = np.full(win_len, np.nan)
        return 0, nan_arr, nan_arr, nan_arr

    erp_mean = erp_sum / n_sw
    fast_mean = fast_sum / n_sw
    slow_mean = slow_sum / n_sw
    fast_pct = (fast_mean - fast_mean.mean()) / fast_mean.mean() * 100.0
    slow_pct = (slow_mean - slow_mean.mean()) / slow_mean.mean() * 100.0
    return n_sw, erp_mean, fast_pct, slow_pct


def _mean_sem(arrs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.sum(np.isfinite(arrs), axis=0).clip(min=1)
    return np.nanmean(arrs, axis=0), np.nanstd(arrs, axis=0, ddof=1) / np.sqrt(n)


if __name__ == "__main__" and "--show" not in sys.argv:
    import matplotlib

    matplotlib.use("Agg")

import matplotlib.pyplot as plt

from initial_edf_parsing.core.plot_caption import (
    COUPLING_FIG_DIR,
    PLOT_CAPTIONS,
    savefig_with_caption,
)
from initial_edf_parsing.core.spindle_beatmap import FAST_COLOR, SLOW_COLOR


def plot_coupling(channel: str = "C3", stages: tuple[int, ...] = (2, 3, 4), show: bool = False) -> Path:
    if not edf_files:
        raise FileNotFoundError("No .edf files found in Guildford/.")

    tasks = [(p.name, channel, stages) for p in edf_files]
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as pool:
        results = list(pool.map(process_recording, tasks))

    counts = [r[0] for r in results]
    total_sw = sum(counts)
    erp_mean, erp_sem = _mean_sem(np.stack([r[1] for r in results]))
    fast_mean, fast_sem = _mean_sem(np.stack([r[2] for r in results]))
    slow_mean, slow_sem = _mean_sem(np.stack([r[3] for r in results]))

    fs = int(round((len(erp_mean) - 1) / (2 * HALF_SEC)))
    t = np.linspace(-HALF_SEC, HALF_SEC, len(erp_mean))
    t_up = float(t[int(np.nanargmax(erp_mean))])

    fig, (ax_sw, ax_sig) = plt.subplots(
        2, 1, sharex=True, figsize=(8.5, 5.4), gridspec_kw={"height_ratios": [1.0, 1.7], "hspace": 0.12}
    )

    ax_sw.fill_between(t, erp_mean - erp_sem, erp_mean + erp_sem, color="#94a3b8", alpha=0.35)
    ax_sw.plot(t, erp_mean, color="#0f172a", lw=2.0)
    ax_sw.axhline(0, color="#cbd5e1", lw=0.8)
    ax_sw.set_ylabel("Slow wave (µV)", fontsize=9.5)
    ax_sw.set_title(
        f"Slow-Wave–Spindle Coupling ({channel} EEG, {total_sw:,} NREM SWs across {len(results)} nights)",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )

    ax_sig.fill_between(t, fast_mean - fast_sem, fast_mean + fast_sem, color=FAST_COLOR, alpha=0.2)
    ax_sig.plot(t, fast_mean, color=FAST_COLOR, lw=2.2, label="Fast σ (13–16 Hz)")
    ax_sig.fill_between(t, slow_mean - slow_sem, slow_mean + slow_sem, color=SLOW_COLOR, alpha=0.18)
    ax_sig.plot(t, slow_mean, color=SLOW_COLOR, lw=2.0, label="Slow σ (11–13 Hz)")
    ax_sig.axhline(0, color="#94a3b8", ls=":", lw=0.9)
    ax_sig.set_ylabel("Sigma amplitude (%)", fontsize=9.5)
    ax_sig.set_xlabel("Time relative to slow-wave NegPeak (s)", fontsize=9.5)
    ax_sig.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.92)

    for ax in (ax_sw, ax_sig):
        ax.axvline(0.0, color="#475569", ls="--", lw=1.0, alpha=0.8)
        ax.axvline(t_up, color="#b91c1c", ls="--", lw=1.0, alpha=0.75)
        ax.set_xlim(-HALF_SEC, HALF_SEC)
        ax.grid(alpha=0.25, ls=":")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    y_top = ax_sw.get_ylim()[1]
    ax_sw.text(-0.04, y_top * 0.88, "Down", ha="right", va="top", fontsize=8.2, color="#475569")
    ax_sw.text(t_up + 0.04, y_top * 0.88, f"Up (+{t_up:.2f} s)", ha="left", va="top", fontsize=8.2, color="#b91c1c")

    fig.subplots_adjust(left=0.10, right=0.97, top=0.92, bottom=0.11)
    out_path = COUPLING_FIG_DIR / f"sw_spindle_coupling_{channel.lower()}.png"
    title, lines = PLOT_CAPTIONS["sw_spindle_coupling"]
    savefig_with_caption(fig, out_path, title, lines, dpi=150)
    if show:
        plt.show()
    plt.close(fig)

    f_idx, s_idx = int(np.nanargmax(fast_mean)), int(np.nanargmax(slow_mean))
    print(f"Clean SWs: {total_sw:,} ({fs} Hz, {channel}) | Up-state peak: +{t_up:.3f} s")
    print(f"Fast σ (13–16 Hz) peak: {t[f_idx]:+.3f} s ({fast_mean[f_idx]:+.1f}%)")
    print(f"Slow σ (11–13 Hz) peak: {t[s_idx]:+.3f} s ({slow_mean[s_idx]:+.1f}%)")
    print(f"Saved -> {out_path.relative_to(PROJECT_ROOT)}")
    return out_path


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Plot simple slow-wave-locked sigma envelope coupling.")
    p.add_argument("--channel", default="C3", help="EEG channel (default: C3).")
    p.add_argument("--stages", nargs="+", type=int, default=[2, 3, 4], help="NREM stage codes (default: 2 3 4).")
    p.add_argument("--show", action="store_true", help="Display figure interactively.")
    args = p.parse_args()
    plot_coupling(channel=args.channel, stages=tuple(args.stages), show=args.show)


if __name__ == "__main__":
    main()
