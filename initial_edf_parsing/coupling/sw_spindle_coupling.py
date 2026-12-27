"""Slow-wave-locked fast and slow sigma envelope coupling across 14 EDFs.

Inputs
------
- Raw 256 Hz EDF recordings in `Guildford/` (via `load_recording`), with automatic polarity
  inversion check (`is_edf_inverted`) so slow-wave troughs (`NegPeak`) are negative.
- YASA slow-wave detections (`detect_yasa_slow_waves`) in NREM stages (N2/N3/N4).

Outputs
-------
- `outputs/figures/coupling/sw_spindle_coupling_{channel}.png`: 2-panel grand-average
  slow-wave ERP (top) and % change in fast (13–16 Hz) & slow (11–13 Hz) sigma envelopes
  (bottom) over `[-1.5 s, +1.5 s]` around the slow-wave negative peak (`NegPeak = 0 s`).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import sys

import numpy as np

from initial_edf_parsing.core.constants import FAST_COLOR, SLOW_COLOR
from initial_edf_parsing.core.paths import COUPLING_FIG_DIR, DATA_DIR, PROJECT_ROOT
from initial_edf_parsing.core.reading_working import edf_files, load_recording
from initial_edf_parsing.core.signals import (
    hilbert_envelope as _hilbert_envelope,
    is_edf_inverted as _is_edf_inverted,
)
from initial_edf_parsing.psd.export_slow_waves_csv import detect_yasa_slow_waves

# Peri-event window half-width around each slow-wave NegPeak (total window = 3.0 s)
HALF_SEC = 1.5
# Fast vs. slow sigma frequency bands (Hz) for Hilbert amplitude envelopes
FAST_BAND = (13.0, 16.0)
SLOW_BAND = (11.0, 13.0)


@dataclass(frozen=True)
class RecordingSWCoupling:
    """Mean slow-wave ERP and sigma envelope % change for one recording.

    Attributes
    ----------
    n_slow_waves : int
        Number of artifact-free slow waves averaged in this recording.
    erp_mean : np.ndarray
        1D float64 mean slow-wave waveform in uV (shape `(2 * half + 1,)`).
    fast_sigma_pct : np.ndarray
        1D float64 % change of fast (13–16 Hz) sigma envelope relative to its window mean.
    slow_sigma_pct : np.ndarray
        1D float64 % change of slow (11–13 Hz) sigma envelope relative to its window mean.
    """

    n_slow_waves: int
    erp_mean: np.ndarray
    fast_sigma_pct: np.ndarray
    slow_sigma_pct: np.ndarray


def process_recording(task: tuple[str, str, tuple[int, ...]]) -> RecordingSWCoupling:
    """Extract mean SW ERP and % change fast/slow sigma envelopes for one EDF.

    Parameters
    ----------
    task : tuple[str, str, tuple[int, ...]]
        `(edf_name, channel, stages)` where `stages` is e.g. `(2, 3, 4)`.

    Returns
    -------
    RecordingSWCoupling
        Per-recording averages over `[-HALF_SEC, +HALF_SEC]` around `NegPeak`.
    """
    # Step 1: Load 256 Hz EEG, hypnogram, and artifact mask; flip polarity if EDF is negative-up
    edf_name, channel, stages = task
    signal, fs, hyp, art, art_idx = load_recording(edf_name, channel)
    signal = np.asarray(signal, dtype=np.float64)
    # Flip negative-up EDF channels so down-states are negative and up-states are positive
    if _is_edf_inverted(DATA_DIR / edf_name, channel):
        signal = -signal

    # Step 2: Detect NREM slow waves and compute fast (13–16 Hz) & slow (11–13 Hz) Hilbert envelopes
    df_sw = detect_yasa_slow_waves(signal, fs, hyp, art, art_idx, channel=channel, stage_code=stages)
    fast_env = _hilbert_envelope(signal, fs, FAST_BAND)
    slow_env = _hilbert_envelope(signal, fs, SLOW_BAND)

    half = int(round(HALF_SEC * fs))
    win_len = 2 * half + 1
    art_col = art[:, art_idx]
    n_samples = len(signal)

    # Step 3: Average clean [-1.5 s, +1.5 s] windows aligned to each slow-wave NegPeak (0 s)
    erp_sum = np.zeros(win_len, dtype=np.float64)
    fast_sum = np.zeros(win_len, dtype=np.float64)
    slow_sum = np.zeros(win_len, dtype=np.float64)
    n_sw = 0

    for t_peak in df_sw["NegPeak"].to_numpy(float) if not df_sw.empty else ():
        c = int(round(t_peak * fs))
        s, e = c - half, c + half + 1
        # Skip slow waves near recording edges or overlapping any artifact sample
        if s < 0 or e > n_samples or np.any(art_col[s:e] != 0):
            continue
        seg = signal[s:e]
        # Subtract per-window DC offset before averaging slow-wave ERP
        erp_sum += seg - seg.mean()
        fast_sum += fast_env[s:e]
        slow_sum += slow_env[s:e]
        n_sw += 1

    if n_sw == 0:
        nan_arr = np.full(win_len, np.nan)
        return RecordingSWCoupling(
            n_slow_waves=0,
            erp_mean=nan_arr,
            fast_sigma_pct=nan_arr,
            slow_sigma_pct=nan_arr,
        )

    # Step 4: Normalize sigma envelopes to % change relative to their 3 s window mean
    erp_mean = erp_sum / n_sw
    fast_mean = fast_sum / n_sw
    slow_mean = slow_sum / n_sw
    # Express sigma modulation as % change relative to the 3 s peri-SW window baseline
    fast_pct = (fast_mean - fast_mean.mean()) / fast_mean.mean() * 100.0
    slow_pct = (slow_mean - slow_mean.mean()) / slow_mean.mean() * 100.0
    return RecordingSWCoupling(
        n_slow_waves=n_sw,
        erp_mean=erp_mean,
        fast_sigma_pct=fast_pct,
        slow_sigma_pct=slow_pct,
    )


def _mean_sem(arrs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute column-wise mean and standard error of the mean (SEM) ignoring NaNs."""
    n = np.sum(np.isfinite(arrs), axis=0).clip(min=1)
    return np.nanmean(arrs, axis=0), np.nanstd(arrs, axis=0, ddof=1) / np.sqrt(n)


if __name__ == "__main__" and "--show" not in sys.argv:
    import matplotlib

    matplotlib.use("Agg")

import matplotlib.pyplot as plt


def plot_coupling(channel: str = "C3", stages: tuple[int, ...] = (2, 3, 4), show: bool = False) -> Path:
    """Compute across-night slow-wave-locked sigma coupling and save the 2-panel figure.

    Parameters
    ----------
    channel : str, optional
        Scalp EEG channel label (default: `"C3"`).
    stages : tuple[int, ...], optional
        NREM sleep stage codes to include (default: `(2, 3, 4)`).
    show : bool, optional
        If True, display the figure interactively via `plt.show()`.

    Returns
    -------
    Path
        Path to the saved PNG figure.
    """
    if not edf_files:
        raise FileNotFoundError("No .edf files found in Guildford/.")

    # Step 1: Process all EDF recordings in parallel (up to 6 workers)
    tasks = [(p.name, channel, stages) for p in edf_files]
    n_workers = min(6, os.cpu_count() or 1, len(tasks))
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(process_recording, tasks))
    else:
        results = [process_recording(t) for t in tasks]

    # Step 2: Average per-recording curves equally across all nights (14 nights -> mean ± SEM)
    total_sw = sum(r.n_slow_waves for r in results)
    erp_mean, erp_sem = _mean_sem(np.stack([r.erp_mean for r in results]))
    fast_mean, fast_sem = _mean_sem(np.stack([r.fast_sigma_pct for r in results]))
    slow_mean, slow_sem = _mean_sem(np.stack([r.slow_sigma_pct for r in results]))

    fs = int(round((len(erp_mean) - 1) / (2 * HALF_SEC)))
    t = np.linspace(-HALF_SEC, HALF_SEC, len(erp_mean))
    # Locate the depolarizing up-state peak following the NegPeak trough at t = 0 s
    t_up = float(t[int(np.nanargmax(erp_mean))])

    # Step 3: Plot top slow-wave ERP panel and bottom fast/slow sigma % modulation panel
    fig, (ax_sw, ax_sig) = plt.subplots(
        2, 1, sharex=True, figsize=(8.5, 5.4), gridspec_kw={"height_ratios": [1.0, 1.7], "hspace": 0.12}
    )

    # Top panel: grand-average slow-wave ERP (uV)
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

    # Bottom panel: fast (13–16 Hz) vs. slow (11–13 Hz) sigma amplitude % change
    ax_sig.fill_between(t, fast_mean - fast_sem, fast_mean + fast_sem, color=FAST_COLOR, alpha=0.2)
    ax_sig.plot(t, fast_mean, color=FAST_COLOR, lw=2.2, label="Fast σ (13–16 Hz)")
    ax_sig.fill_between(t, slow_mean - slow_sem, slow_mean + slow_sem, color=SLOW_COLOR, alpha=0.18)
    ax_sig.plot(t, slow_mean, color=SLOW_COLOR, lw=2.0, label="Slow σ (11–13 Hz)")
    ax_sig.axhline(0, color="#94a3b8", ls=":", lw=0.9)
    ax_sig.set_ylabel("Sigma amplitude (%)", fontsize=9.5)
    ax_sig.set_xlabel("Time relative to slow-wave NegPeak (s)", fontsize=9.5)
    ax_sig.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.92)

    # Shared vertical reference lines at NegPeak (0 s) and Up-state peak (+t_up s)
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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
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
    """CLI entrypoint for plotting slow-wave–spindle coupling on a chosen EEG channel."""
    import argparse

    p = argparse.ArgumentParser(description="Plot simple slow-wave-locked sigma envelope coupling.")
    p.add_argument("--channel", default="C3", help="EEG channel (default: C3).")
    p.add_argument("--stages", nargs="+", type=int, default=[2, 3, 4], help="NREM stage codes (default: 2 3 4).")
    p.add_argument("--show", action="store_true", help="Display figure interactively.")
    args = p.parse_args()
    plot_coupling(channel=args.channel, stages=tuple(args.stages), show=args.show)


if __name__ == "__main__":
    main()
