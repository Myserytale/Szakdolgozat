"""Infraslow Cardiac Rhythm & Parietal Sigma Synchronization Across All 14 EDFs.

Generates a 2-panel figure summarizing infraslow (0.006–0.04 Hz / 8–35 mHz)
heart-rate oscillations and their coupling to EEG sigma power at channel P3:
  - Panel A: Welch power spectral density (PSD, bpm²/Hz) of instantaneous
    heart rate (IHR) in clean N2 vs. deep slow-wave sleep (SWS, N3/N4).
  - Panel B: Night-level lagged cross-correlation r(tau) between infraslow
    P3 fast/slow sigma envelopes and IHR, compared against a time-reversed
    heart-rate surrogate.

Inputs:
  - ``compute_micro_and_infraslow(fs_grid=4.0, eeg_channel="P3")`` from ``ecg.py``.

Output:
  - ``OUT_FIG_DIR / "ecg_spindle_micro_and_infraslow.png"`` (160 dpi PNG).
"""

import sys

import matplotlib

# Use a non-interactive backend when saving to disk unless --show is passed
if "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from initial_edf_parsing.ecg.ecg import BAND_COLORS, OUT_FIG_DIR, compute_micro_and_infraslow

# Uniform 4 Hz grid for IHR/sigma envelopes and parietal EEG channel for sigma power
FS_GRID = 4.0
EEG_CHANNEL = "P3"
OUT_PATH = OUT_FIG_DIR / "ecg_spindle_micro_and_infraslow.png"


def plot_panel_a(ax: plt.Axes, res: dict) -> None:
    """Plot Panel A: heart-rate Welch infraslow PSD in clean N2 vs. deep SWS (4–45 mHz).

    Args:
        ax: Target Matplotlib Axes for Panel A.
        res: Dictionary returned by ``compute_micro_and_infraslow``, containing
            ``f_mhz`` (1D float array, mHz) and ``psd_hr_n2`` / ``psd_hr_sws``
            (2D float arrays of shape ``(n_segments, n_freqs)``, bpm²/Hz).
    """
    f_mhz = res["f_mhz"]
    psd_n2 = res["psd_hr_n2"]
    psd_sws = res["psd_hr_sws"]
    # Step 1: Select the 3.9–45.0 mHz infraslow band and compute mean ± SEM across bouts
    # Restrict display to the 3.9–45.0 mHz infraslow window
    mask = (f_mhz >= 3.9) & (f_mhz <= 45.0)
    fm = f_mhz[mask]

    # Compute mean and standard error of the mean (SEM = std(ddof=1) / sqrt(N)) across bouts
    n2_m = psd_n2[:, mask].mean(axis=0)
    n2_sem = psd_n2[:, mask].std(axis=0, ddof=1) / np.sqrt(len(psd_n2))
    sw_m = psd_sws[:, mask].mean(axis=0)
    sw_sem = psd_sws[:, mask].std(axis=0, ddof=1) / np.sqrt(len(psd_sws))

    # Step 2: Shade the 8–35 mHz infraslow band and plot N2 vs. SWS PSD curves + SEM ribbons
    # Shade the canonical 8–35 mHz infraslow cardiac/sigma band in light gray
    ax.axvspan(8.0, 35.0, color="#e2e8f0", alpha=0.45, zorder=0, label="8–35 mHz Infraslow Band")
    ax.plot(fm, n2_m, color="#1f77b4", lw=2.2, label=f"Stage N2 ({len(psd_n2)} segs)")
    ax.fill_between(fm, n2_m - n2_sem, n2_m + n2_sem, color="#1f77b4", alpha=0.18)

    ax.plot(fm, sw_m, color="#2ca02c", ls="--", lw=2.1, label=f"SWS N3/N4 ({len(psd_sws)} segs)")
    ax.fill_between(fm, sw_m - sw_sem, sw_m + sw_sem, color="#2ca02c", alpha=0.16)

    # Add 24% headroom above the N2 peak + SEM so the legend does not overlap the curve
    ymax = float(np.max(n2_m + n2_sem))
    ax.set_ylim(0.0, ymax * 1.24)
    ax.set_xlim(3.5, 45.0)
    ax.set_xlabel("Frequency (mHz)")
    ax.set_ylabel("IHR Power Spectral Density (bpm²/Hz)")
    ax.set_title("A. Infraslow Heart-Rate PSD: Clean N2 vs. SWS", fontsize=10.5, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.2, framealpha=0.92)


def plot_panel_b(ax: plt.Axes, res: dict) -> None:
    """Plot Panel B: night-level lagged cross-correlation of P3 sigma envelopes vs. HR.

    Args:
        ax: Target Matplotlib Axes for Panel B.
        res: Dictionary returned by ``compute_micro_and_infraslow``, containing
            ``tau_s`` (1D lag array in seconds) and ``xc_fast_nights``,
            ``xc_slow_nights``, ``xc_surr_nights`` (2D arrays of shape
            ``(n_nights, n_lags)``).
    """
    tau = res["tau_s"]
    xc_f, xc_s, xc_surr = res["xc_fast_nights"], res["xc_slow_nights"], res["xc_surr_nights"]
    n_nights = len(xc_f)

    # Step 1: Locate the peak mean cross-correlation for fast sigma to annotate on the plot
    mf = np.nanmean(xc_f, axis=0)
    pk_i = int(np.nanargmax(mf))
    pk_t, pk_v = float(tau[pk_i]), float(mf[pk_i])

    # Step 2: Plot mean ± SEM ribbons for fast sigma, slow sigma, and time-reversed HR surrogate
    for arr, color, ls, lw, label in [
        (xc_f, BAND_COLORS["fast"], "-", 2.3, f"Fast Sigma 13–15.5 Hz (peak r = {pk_v:+.2f} @ {pk_t:+.2f} s)"),
        (xc_s, BAND_COLORS["slow"], "-", 1.9, "Slow Sigma 11–13 Hz"),
        (xc_surr, "#7f7f7f", "--", 1.5, "Time-Reversed HR Surrogate"),
    ]:
        m = np.nanmean(arr, axis=0)
        # Count finite values per lag in case any night had NaNs at extreme lags
        sem = np.nanstd(arr, axis=0, ddof=1) / np.sqrt(np.sum(np.isfinite(arr), axis=0))
        ax.plot(tau, m, color=color, ls=ls, lw=lw, label=label)
        ax.fill_between(tau, m - sem, m + sem, color=color, alpha=0.16)

    # Step 3: Mark the fast-sigma peak and draw zero-lag / zero-correlation reference lines
    ax.plot(pk_t, pk_v, "o", color=BAND_COLORS["fast"], ms=5.5, zorder=6)
    ax.axvline(0.0, color="#222222", ls=":", lw=1.15)
    ax.axhline(0.0, color="#64748b", lw=0.8, alpha=0.65)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(min(-0.18, ymin - 0.04), max(0.38, ymax + 0.06))
    ax.set_xlim(-60.0, 60.0)
    ax.set_xlabel("Lag τ (s)  [τ > 0: Infraslow HR follows EEG sigma]")
    ax.set_ylabel(f"Cross-Correlation r(τ)  (Mean ± SEM, n={n_nights} nights)")
    ax.set_title(f"B. Infraslow Sigma–HR Cross-Correlation ({EEG_CHANNEL}, Clean N2)", fontsize=10.5, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)


def main() -> None:
    """Compute micro/infraslow metrics across all 14 EDFs and save the 2-panel figure."""
    # Step 1: Compute infraslow PSDs and lagged cross-correlations across all 14 EDFs
    res = compute_micro_and_infraslow(fs_grid=FS_GRID, eeg_channel=EEG_CHANNEL)
    # Step 2: Render Panel A (PSD) and Panel B (cross-correlation) side by side and save PNG
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.8, 4.9))
    plot_panel_a(ax_a, res)
    plot_panel_b(ax_b, res)

    fig.suptitle(
        f"Infraslow Cardiac Rhythm & {EEG_CHANNEL} Sigma Synchronization (All 14 EDFs)",
        fontsize=12.0,
        fontweight="bold",
    )
    # Leave top 6% of figure height for the suptitle
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=160)
    print(f"Saved {OUT_PATH}")
    if "--show" in sys.argv:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
