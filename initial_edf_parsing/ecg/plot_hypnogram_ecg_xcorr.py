"""Lag-Shifted Cross-Correlation between Hypnogram States/Derivatives and ECG (R-R Interval).

Computes and plots the mean ± SEM lagged Pearson cross-correlation across all
14 forced-desynchrony nights between binary sleep-stage indicators and the
artifact-cleaned R-R interval tachogram (resampled to a uniform 1 Hz grid):
  - Panel A (State-level, ±10 min at 2 s steps): tests whether cardiac R-R
    interval is systematically higher/lower during Sleep vs. Wake, SWS, N2, N1,
    or REM, and whether cardiac shifts lead or lag stage boundaries.
  - Panel B (Derivative-level, ±120 s at 1 s steps): correlates smoothed time
    derivatives d(Stage)/dt vs. d(R-R)/dt (Gaussian sigma = 15 s) to pinpoint
    the exact lead/lag timing around stage transitions.

Inputs:
  - ``BED_WAKE_CSV``: Lights-off / lights-on timestamps (s).
  - ``HYPART_DIR/*.hypart``: Sample-rate hypnogram stage codes.
  - ``edf_files``: Raw EDFs with ECG R-peaks.

Output:
  - ``OUT_FIG_DIR / "hypnogram_ecg_xcorr.png"`` (150 dpi PNG).
"""

import sys
import matplotlib

# Use a non-interactive backend when saving to disk unless --show is passed
if "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from initial_edf_parsing.core.reading_working import (
    BED_WAKE_CSV, HYPART_DIR, edf_files, load_bed_wake_windows, load_ecg, load_hypart,
)
from initial_edf_parsing.ecg.ecg import OUT_FIG_DIR, extract_clean_tachogram, masked_xcorr_lags, smooth_derivative

# 1. Settings
FS_GRID = 1.0            # 1 Hz uniform grid (exact 1 s lag resolution)
MAX_LAG_STATE_S = 600    # ±10 min for state-level cross-correlation
STEP_STATE_S = 2         # 2 s lag step for state-level curve
MAX_LAG_DERIV_S = 120    # ±120 s for derivative (transition) cross-correlation
DERIV_SIGMA_S = 15.0     # Gaussian derivative smoothing scale (s)
OUT_PATH = OUT_FIG_DIR / "hypnogram_ecg_xcorr.png"

# Guildford hypnogram codes: 5=Wake, 0=REM, 1=N1, 2=N2, 3=N3, 4=N4
# Each entry: (display label, indicator builder function, line color, line width, line style)
STAGE_SPECS = [
    ("Sleep vs. Wake", lambda h: (h != 5).astype(np.float64), "#111111", 2.5, "-"),
    ("SWS (N3+N4)",    lambda h: np.isin(h, [3, 4]).astype(np.float64), "#2ca02c", 1.8, "-"),
    ("N2",             lambda h: (h == 2).astype(np.float64), "#1f77b4", 1.8, "-"),
    ("N1",             lambda h: (h == 1).astype(np.float64), "#bcbd22", 1.6, "--"),
    ("REM",            lambda h: (h == 0).astype(np.float64), "#9467bd", 1.8, "-"),
]


def main() -> None:
    """Compute state and derivative cross-correlations across all nights and save figure."""
    # Step 1: Load lights-off/lights-on sleep windows and initialize per-stage curve lists
    windows = load_bed_wake_windows(BED_WAKE_CSV)
    state_curves: dict[str, list[np.ndarray]] = {name: [] for name, *_ in STAGE_SPECS}
    deriv_curves: dict[str, list[np.ndarray]] = {name: [] for name, *_ in STAGE_SPECS}
    lags_state = None
    lags_deriv = None

    for edf_path in sorted(edf_files):
        stem = edf_path.stem
        if stem not in windows:
            continue
        # Step 2: Load each night's ECG R-peaks and hypnogram, align to 1 Hz inside sleep window
        off_s, on_s = windows[stem]
        ecg_d = load_ecg(edf_path.name)
        fs = float(ecg_d["fs"])
        # Load sample-level hypnogram array (1 sample = 1/fs seconds)
        hyp, _, _ = load_hypart(HYPART_DIR / f"{stem}.hypart")
        # Extract artifact-cleaned R-R interval tachogram (ms) on a uniform 1 Hz grid
        tach = extract_clean_tachogram(ecg_d["rpeaks"], fs, len(hyp), fs_grid=FS_GRID)

        # Restrict to Lights-Off -> Lights-On sleep window on the 1 Hz grid
        i0, i1 = int(round(off_s * FS_GRID)), int(round(on_s * FS_GRID))
        # Downsample hypnogram from native fs (e.g., 256 Hz) to 1 Hz by striding
        hyp_1hz = hyp[:: int(round(fs / FS_GRID))][i0:i1]
        rr_1hz = tach["rr_ms"][i0:i1]
        n = min(len(hyp_1hz), len(rr_1hz))
        hyp_1hz, rr_1hz = hyp_1hz[:n], rr_1hz[:n]

        # Step 3: Compute state-level (±10 min) and derivative-level (±120 s) cross-correlations
        # Compute Gaussian-smoothed time derivative of R-R interval (ms/s)
        d_rr = smooth_derivative(rr_1hz, DERIV_SIGMA_S)

        for name, fn, *_ in STAGE_SPECS:
            ind = fn(hyp_1hz)
            # Skip any stage that never occurs (or fills 100%) in this night
            if np.std(ind) == 0:
                continue
            # State-level lagged correlation: stage indicator vs. R-R interval
            lags_s, r_s = masked_xcorr_lags(ind, rr_1hz, MAX_LAG_STATE_S, step=STEP_STATE_S)
            # Derivative-level lagged correlation: smoothed d(stage)/dt vs. d(R-R)/dt
            lags_d, r_d = masked_xcorr_lags(smooth_derivative(ind, DERIV_SIGMA_S), d_rr, MAX_LAG_DERIV_S, step=1)
            lags_state, lags_deriv = lags_s, lags_d
            state_curves[name].append(r_s)
            deriv_curves[name].append(r_d)

    # Step 4: Plot 1x2 Mean ± SEM curves across all 14 nights (Panel A: state; Panel B: derivative)
    fig, (ax_s, ax_d) = plt.subplots(1, 2, figsize=(14.5, 5.8))
    # Convert state-level lags from seconds to minutes for readability over ±10 min
    tau_state_min = lags_state / 60.0
    tau_deriv_s = lags_deriv

    print("=== State Cross-Correlation: Stage Indicator vs. R-R Interval ===")
    for name, _, color, lw, ls in STAGE_SPECS:
        # Stack all nights into (n_nights, n_lags) to compute Mean ± SEM
        arr = np.vstack(state_curves[name])
        mean = np.nanmean(arr, axis=0)
        sem = np.nanstd(arr, axis=0, ddof=1) / np.sqrt(np.sum(np.isfinite(arr), axis=0))
        ax_s.plot(tau_state_min, mean, color=color, lw=lw, ls=ls, label=f"{name} (n={len(arr)})")
        ax_s.fill_between(tau_state_min, mean - sem, mean + sem, color=color, alpha=0.14)

        # Find lag of maximum absolute correlation for summary logging and annotation
        pk_i = int(np.nanargmax(np.abs(mean)))
        pk_t_s, pk_r = float(lags_state[pk_i]), float(mean[pk_i])
        print(f"  {name:15s}: peak r = {pk_r:+.3f} at tau = {pk_t_s:+.0f} s ({pk_t_s / 60.0:+.2f} min)")
        if name == "Sleep vs. Wake":
            ax_s.plot(tau_state_min[pk_i], pk_r, "o", color=color, ms=6.0, zorder=6)
            ax_s.annotate(
                f"Max r = {pk_r:+.3f}\n@ τ = {pk_t_s:+.0f} s",
                xy=(tau_state_min[pk_i], pk_r),
                xytext=(tau_state_min[pk_i] + 1.8, pk_r - 0.05),
                arrowprops=dict(arrowstyle="->", color=color),
                fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=color),
            )

    ax_s.axvline(0.0, color="#444444", ls=":", lw=1.1)
    ax_s.axhline(0.0, color="#888888", lw=0.8, alpha=0.7)
    ax_s.set_xlim(-MAX_LAG_STATE_S / 60.0, MAX_LAG_STATE_S / 60.0)
    ax_s.set_xlabel("Time Shift τ (min)   [τ < 0: ECG leads hypnogram | τ > 0: ECG lags]")
    ax_s.set_ylabel("Cross-Correlation r(τ)  [Stage vs. R–R Interval]")
    ax_s.set_title("A. State Cross-Correlation: Sleep vs. Wake & Individual Stages", fontsize=10.5, fontweight="bold")
    ax_s.grid(True, ls="--", alpha=0.3)
    ax_s.legend(loc="lower right", fontsize=8.0, ncol=2, framealpha=0.92)

    print("\n=== Derivative Cross-Correlation: d(Stage)/dt vs. d(R-R)/dt ===")
    for name, _, color, lw, ls in STAGE_SPECS:
        arr = np.vstack(deriv_curves[name])
        mean = np.nanmean(arr, axis=0)
        sem = np.nanstd(arr, axis=0, ddof=1) / np.sqrt(np.sum(np.isfinite(arr), axis=0))
        ax_d.plot(tau_deriv_s, mean, color=color, lw=lw, ls=ls, label=f"d({name})/dt")
        ax_d.fill_between(tau_deriv_s, mean - sem, mean + sem, color=color, alpha=0.14)

        pk_i = int(np.nanargmax(np.abs(mean)))
        pk_t_s, pk_r = float(tau_deriv_s[pk_i]), float(mean[pk_i])
        print(f"  {name:15s}: peak r = {pk_r:+.3f} at tau = {pk_t_s:+.0f} s")
        if name == "Sleep vs. Wake":
            ax_d.plot(pk_t_s, pk_r, "o", color=color, ms=6.0, zorder=6)
            ax_d.annotate(
                f"Max r = {pk_r:+.3f}\n@ τ = {pk_t_s:+.0f} s",
                xy=(pk_t_s, pk_r),
                xytext=(pk_t_s - 78.0, pk_r - 0.05),
                arrowprops=dict(arrowstyle="->", color=color),
                fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=color),
            )

    ax_d.axvline(0.0, color="#444444", ls=":", lw=1.1)
    ax_d.axhline(0.0, color="#888888", lw=0.8, alpha=0.7)
    ax_d.set_xlim(-MAX_LAG_DERIV_S, MAX_LAG_DERIV_S)
    ax_d.set_xlabel("Time Shift τ (s)   [τ < 0: ECG leads hypnogram | τ > 0: ECG lags]")
    ax_d.set_ylabel("Cross-Correlation r_Δ(τ)  [d(Stage)/dt vs. d(R–R)/dt]")
    ax_d.set_title(f"B. Derivative Cross-Correlation (σ = {DERIV_SIGMA_S:.0f} s): Transition Lead/Lag", fontsize=10.5, fontweight="bold")
    ax_d.grid(True, ls="--", alpha=0.3)
    ax_d.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    fig.suptitle("Hypnogram–ECG Time-Shifted Cross-Correlation (Mean ± SEM across 14 Nights, Overlap T − |τ|)", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150)
    print(f"\nSaved {OUT_PATH}")
    if "--show" in sys.argv:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
