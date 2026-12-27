"""Time-Resolved Sliding-Window Hypnogram-ECG Cross-Correlation Across a Whole Recording.

Produces a 2-row figure for a single recording (or all 14 recordings with
``--export-all``):
  - Top row: 1 Hz stepped sleep-stage hypnogram (Wake, REM, N1–N4).
  - Bottom row: 2D time-lag heatmap ``r(t, tau)`` showing the Pearson
    cross-correlation between ordinal sleep depth (W=0 .. N4=5) and the
    cleaned R-R interval tachogram (ms) inside a sliding window (default 30 min,
    stepped every 60 s). With ``--derivative``, correlates Gaussian-smoothed
    time derivatives (sigma = 15 s) over ±120 s instead of raw state depth.

Inputs:
  - ``BED_WAKE_CSV``: Lights-off / lights-on timestamps (s).
  - ``HYPART_DIR/*.hypart``: Sample-rate hypnogram stage codes.
  - ``<stem>.edf``: Raw EDF containing ECG R-peaks.

Outputs:
  - ``OUT_FIG_DIR / "hypnogram_ecg_windowed_xcorr.png"`` (for default stem) or
    ``OUT_FIG_DIR / "windowed_xcorr/<stem>.png"`` (150 dpi PNG).
"""

import argparse
from pathlib import Path
import sys
import matplotlib

# Use a non-interactive backend when saving to disk unless --show is passed
if "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from initial_edf_parsing.core.reading_working import (
    BED_WAKE_CSV, HYPART_DIR, STAGE_TO_HYP_Y, edf_files, load_bed_wake_windows, load_ecg, load_hypart, plot_hypnogram_step,
)
from initial_edf_parsing.ecg.ecg import OUT_FIG_DIR, extract_clean_tachogram, smooth_derivative

# 1. Settings
DEFAULT_STEM = "BB0008_SP2"
FS_GRID = 1.0            # 1 Hz uniform grid
DEFAULT_WINDOW_MIN = 30  # Sliding window duration (min)
DEFAULT_STEP_SEC = 60    # Sliding window step (s)
STATE_MAX_LAG_S = 600    # ±10 min lag range for state-depth heatmap
STATE_LAG_STEP_S = 10    # 10 s lag step for state-depth heatmap
DERIV_MAX_LAG_S = 120    # ±120 s lag range for transition-derivative heatmap
DERIV_LAG_STEP_S = 2     # 2 s lag step for transition-derivative heatmap
DERIV_SIGMA_S = 15.0     # Gaussian derivative smoothing scale (s)
MIN_VALID_FRAC = 0.50    # Minimum finite sample fraction inside each window

OUT_PATH_DEFAULT = OUT_FIG_DIR / "hypnogram_ecg_windowed_xcorr.png"
OUT_PER_REC_DIR = OUT_FIG_DIR / "windowed_xcorr"

STAGE_TO_DEPTH = STAGE_TO_HYP_Y  # ordinal sleep depth W=0 -> N4=5


def sliding_window_xcorr(
    x: np.ndarray,
    y: np.ndarray,
    win_samples: int,
    starts: np.ndarray,
    lags: np.ndarray,
    min_valid_frac: float = MIN_VALID_FRAC,
) -> np.ndarray:
    """Compute exact vectorized sliding-window Pearson ``r(t, lag)`` via prefix sums.

    Evaluates ``corr(x[s : s + W], y[s + lag : s + lag + W])`` for every window
    start ``s`` in ``starts`` and every integer sample lag in ``lags``, masking
    NaN/artifact samples without interpolation.

    Args:
        x: 1D float array (e.g., ordinal sleep depth or its smoothed derivative).
        y: 1D float array (e.g., 1 Hz R-R interval in ms or its derivative).
        win_samples: Window width ``W`` in samples (e.g., 1800 for 30 min at 1 Hz).
        starts: 1D integer array of window start indices on ``x``.
        lags: 1D integer array of sample lags (negative: ``y`` leads ``x``;
            positive: ``y`` lags ``x``).
        min_valid_frac: Minimum fraction of mutually finite samples required
            inside a window to report a correlation (default 0.50).

    Returns:
        2D float64 array of shape ``(len(lags), len(starts))`` containing Pearson
        ``r`` in ``[-1, 1]`` (``NaN`` where valid sample count or variance is too low).
    """
    # Step 1: Globally z-score x and y so prefix sums stay numerically stable
    n = min(len(x), len(y))
    xv = np.asarray(x[:n], dtype=np.float64)
    yv = np.asarray(y[:n], dtype=np.float64)
    out = np.full((len(lags), len(starts)), np.nan, dtype=np.float64)
    min_n = max(30, int(np.ceil(win_samples * min_valid_frac)))

    if np.sum(np.isfinite(xv)) < min_n or np.sum(np.isfinite(yv)) < min_n:
        return out

    # Pre-center & scale globally (affine-invariant for Pearson r) to avoid floating-point cancellation
    xm_g, ym_g = float(np.nanmean(xv)), float(np.nanmean(yv))
    xs_g, ys_g = float(np.nanstd(xv)), float(np.nanstd(yv))
    if xs_g == 0.0 or ys_g == 0.0:
        return out
    xn = (xv - xm_g) / xs_g
    yn = (yv - ym_g) / ys_g

    # Step 2: Loop over lags, build prefix sums of valid masks, x, y, x^2, y^2, and x*y
    starts = np.asarray(starts, dtype=np.int64)
    for i, lag in enumerate(lags):
        lag_i = int(lag)
        n_eff = n - abs(lag_i)
        if n_eff < win_samples:
            continue
        # Align xa and ya for this lag and map window start indices into the aligned slice
        if lag_i >= 0:
            xa, ya = xn[:n_eff], yn[lag_i : lag_i + n_eff]
            s_off = starts
            ok_s = (s_off >= 0) & (s_off + win_samples <= n_eff)
        else:
            xa, ya = xn[-lag_i : -lag_i + n_eff], yn[:n_eff]
            s_off = starts + lag_i
            ok_s = (s_off >= 0) & (s_off + win_samples <= n_eff)
        if not np.any(ok_s):
            continue

        # Mutually finite sample mask; zero-fill invalid entries so prefix sums stay exact
        m = (np.isfinite(xa) & np.isfinite(ya)).astype(np.float64)
        x0 = np.where(m > 0.0, xa, 0.0)
        y0 = np.where(m > 0.0, ya, 0.0)

        # Prefix sums padded with a leading 0 so sum(a:b) = cs[b] - cs[a] in O(1)
        cs_m = np.concatenate(([0.0], np.cumsum(m)))
        cs_x = np.concatenate(([0.0], np.cumsum(x0)))
        cs_y = np.concatenate(([0.0], np.cumsum(y0)))
        cs_xx = np.concatenate(([0.0], np.cumsum(x0 * x0)))
        cs_yy = np.concatenate(([0.0], np.cumsum(y0 * y0)))
        cs_xy = np.concatenate(([0.0], np.cumsum(x0 * y0)))

        # Step 3: Evaluate O(1) window covariance and variances from prefix-sum differences
        idx0 = s_off[ok_s]
        idx1 = idx0 + win_samples

        # Window-wise sums of count, x, y, x^2, y^2, and x*y
        nv = cs_m[idx1] - cs_m[idx0]
        sx = cs_x[idx1] - cs_x[idx0]
        sy = cs_y[idx1] - cs_y[idx0]
        sxx = cs_xx[idx1] - cs_xx[idx0]
        syy = cs_yy[idx1] - cs_yy[idx0]
        sxy = cs_xy[idx1] - cs_xy[idx0]

        valid = nv >= min_n
        r_vals = np.full(len(idx0), np.nan, dtype=np.float64)
        if np.any(valid):
            nvv = nv[valid]
            # Unnormalized covariance and variances: N*cov = sum(xy) - sum(x)sum(y)/N
            cov = sxy[valid] - (sx[valid] * sy[valid]) / nvv
            vx = sxx[valid] - (sx[valid] ** 2) / nvv
            vy = syy[valid] - (sy[valid] ** 2) / nvv
            # Require per-sample normalized variance > 1e-6 (eliminates float cumsum drift on constant windows)
            min_var = 1e-6 * nvv
            denom_ok = (vx > min_var) & (vy > min_var)
            rv = np.full(int(np.sum(valid)), np.nan, dtype=np.float64)
            rv[denom_ok] = np.clip(cov[denom_ok] / np.sqrt(vx[denom_ok] * vy[denom_ok]), -1.0, 1.0)
            r_vals[valid] = rv

        out[i, ok_s] = r_vals
    return out


def plot_recording_windowed_xcorr(
    stem: str,
    windows: dict[str, tuple[float, float]],
    out_path: Path,
    window_min: int = DEFAULT_WINDOW_MIN,
    step_sec: int = DEFAULT_STEP_SEC,
    derivative: bool = False,
    show: bool = False,
) -> None:
    """Compute and save a 2D time-lag windowed hypnogram-ECG cross-correlation map.

    Args:
        stem: Recording stem (e.g., ``"BB0008_SP2"``).
        windows: Mapping from recording stem to ``(lights_off_s, lights_on_s)``.
        out_path: Destination PNG file path.
        window_min: Sliding window width in minutes.
        step_sec: Step size between consecutive window centers in seconds.
        derivative: If True, correlate 15 s Gaussian-smoothed derivatives over
            ±120 s; otherwise correlate raw ordinal sleep depth vs. R-R over ±10 min.
        show: If True, display the figure interactively via ``plt.show()``.
    """
    # Step 1: Load ECG R-peaks and hypnogram, align to 1 Hz inside [lights-off, lights-on]
    off_s, on_s = windows[stem]
    ecg_d = load_ecg(f"{stem}.edf")
    fs = float(ecg_d["fs"])
    hyp, _, _ = load_hypart(HYPART_DIR / f"{stem}.hypart")
    tach = extract_clean_tachogram(ecg_d["rpeaks"], fs, len(hyp), fs_grid=FS_GRID)

    # Slice both 1 Hz hypnogram and 1 Hz R-R tachogram to [lights-off, lights-on]
    i0, i1 = int(round(off_s * FS_GRID)), int(round(on_s * FS_GRID))
    hyp_1hz = hyp[:: int(round(fs / FS_GRID))][i0:i1]
    rr_1hz = tach["rr_ms"][i0:i1]
    n = min(len(hyp_1hz), len(rr_1hz))
    hyp_1hz, rr_1hz = hyp_1hz[:n], rr_1hz[:n]
    dur_h = n / 3600.0

    # Step 2: Build sliding-window grid edges and choose state-depth vs. derivative mode
    # Map categorical Guildford stage codes to ordinal sleep depth (Wake=0 .. N4=5)
    depth_1hz = np.array([STAGE_TO_DEPTH.get(int(c), np.nan) for c in hyp_1hz], dtype=np.float64)

    # Sliding-window coordinates (centered in time) and cell edges for pcolormesh
    win_s = int(window_min * 60)
    starts = np.arange(0, n - win_s + 1, step_sec, dtype=np.int64)
    t_center_h = (starts + 0.5 * win_s) / 3600.0
    dt_h = step_sec / 3600.0
    t_edges_h = np.concatenate(([t_center_h[0] - 0.5 * dt_h], t_center_h + 0.5 * dt_h))

    if derivative:
        x_sig = smooth_derivative(depth_1hz, DERIV_SIGMA_S)
        y_sig = smooth_derivative(rr_1hz, DERIV_SIGMA_S)
        lags = np.arange(-DERIV_MAX_LAG_S, DERIV_MAX_LAG_S + 1, DERIV_LAG_STEP_S, dtype=int)
        y_vals = lags.astype(np.float64)
        dy = float(DERIV_LAG_STEP_S)
        ylim = (-DERIV_MAX_LAG_S, DERIV_MAX_LAG_S)
        ylabel = "Time Shift τ (s)  [τ < 0: ECG leads | τ > 0: ECG lags]"
        vmax = 0.55
    else:
        x_sig = depth_1hz
        y_sig = rr_1hz
        lags = np.arange(-STATE_MAX_LAG_S, STATE_MAX_LAG_S + 1, STATE_LAG_STEP_S, dtype=int)
        y_vals = lags / 60.0
        dy = STATE_LAG_STEP_S / 60.0
        ylim = (-STATE_MAX_LAG_S / 60.0, STATE_MAX_LAG_S / 60.0)
        ylabel = "Time Shift τ (min)  [τ < 0: ECG leads | τ > 0: ECG lags]"
        vmax = 0.65

    # Step 3: Compute the 2D (lag x time) correlation heatmap
    # Compute (n_lags, n_windows) correlation matrix and lag bin edges
    corr_map = sliding_window_xcorr(x_sig, y_sig, win_s, starts, lags)
    y_edges = np.concatenate(([y_vals[0] - 0.5 * dy], y_vals + 0.5 * dy))

    # Step 4: Render hypnogram above the 2D heatmap with colorbar and save PNG
    fig = plt.figure(figsize=(12.5, 5.5))
    grid = fig.add_gridspec(
        2, 2, width_ratios=[1.0, 0.035], height_ratios=[0.8, 4.0], hspace=0.08, wspace=0.04,
    )
    ax_hyp = fig.add_subplot(grid[0, 0])
    ax = fig.add_subplot(grid[1, 0], sharex=ax_hyp)
    cax = fig.add_subplot(grid[1, 1])
    # Diverging RdBu_r colormap: red = positive r, blue = negative r, light gray = NaN/constant window
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="#e2e8f0")

    t_hyp_h = np.arange(n, dtype=np.float64) / 3600.0
    plot_hypnogram_step(ax_hyp, t_hyp_h, hyp_1hz, xlim=(0.0, dur_h))
    ax_hyp.tick_params(axis="x", labelbottom=False)

    pcm = ax.pcolormesh(t_edges_h, y_edges, corr_map, cmap=cmap, vmin=-vmax, vmax=vmax, shading="flat")
    ax.axhline(0.0, color="#222222", ls="--", lw=1.0, alpha=0.75)
    ax.set_xlim(0.0, dur_h)
    ax.set_ylim(*ylim)
    ax.set_facecolor("#e2e8f0")
    ax.set_xlabel("Time from Lights-Off (hours)")
    ax.set_ylabel(ylabel)
    fig.suptitle(
        f"{stem} — Windowed Hypnogram–ECG Cross-Correlation ({window_min}-min Window, Step {step_sec} s)",
        fontsize=11.5, fontweight="bold", y=0.99,
    )

    cb = fig.colorbar(pcm, cax=cax)
    cb.set_label("Cross-Correlation r(t, τ)")

    fig.subplots_adjust(left=0.12, right=0.91, top=0.91, bottom=0.14, hspace=0.08)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)

    # Report fraction of windows with valid correlation and median r at zero lag (tau=0)
    idx0 = int(np.argmin(np.abs(lags)))
    r0 = corr_map[idx0]
    med_r0 = float(np.nanmedian(r0)) if np.any(np.isfinite(r0)) else np.nan
    print(f"Saved {out_path}  |  valid={100 * np.mean(np.isfinite(r0)):.1f}%, med r(τ=0)={med_r0:+.3f}")
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    """Parse CLI arguments and generate windowed cross-correlation figure(s)."""
    # Step 1: Parse CLI options (--stem, --window-min, --step-sec, --derivative, --export-all)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stem", default=DEFAULT_STEM, help=f"Recording stem to plot (default: {DEFAULT_STEM}).")
    parser.add_argument("--window-min", type=int, default=DEFAULT_WINDOW_MIN, help="Sliding window width in minutes.")
    parser.add_argument("--step-sec", type=int, default=DEFAULT_STEP_SEC, help="Sliding window step in seconds.")
    parser.add_argument(
        "--derivative",
        action="store_true",
        help="Correlate σ = 15 s smoothed derivatives over ±120 s instead of sleep depth vs. R-R over ±10 min.",
    )
    parser.add_argument(
        "--export-all",
        action="store_true",
        help="Export time-resolved windowed xcorr plots for all 14 recordings into outputs/figures/ecg/windowed_xcorr/.",
    )
    parser.add_argument("--show", action="store_true", help="Display the figure interactively.")
    args = parser.parse_args()

    # Step 2: Render all 14 recordings or the single requested recording
    windows = load_bed_wake_windows(BED_WAKE_CSV)
    if args.export_all:
        OUT_PER_REC_DIR.mkdir(parents=True, exist_ok=True)
        for edf_path in sorted(edf_files):
            stem = edf_path.stem
            if stem not in windows:
                continue
            plot_recording_windowed_xcorr(
                stem, windows, OUT_PER_REC_DIR / f"{stem}.png",
                window_min=args.window_min, step_sec=args.step_sec, derivative=args.derivative, show=False,
            )
    else:
        out_path = OUT_PATH_DEFAULT if args.stem == DEFAULT_STEM else OUT_PER_REC_DIR / f"{args.stem}.png"
        plot_recording_windowed_xcorr(
            args.stem, windows, out_path,
            window_min=args.window_min, step_sec=args.step_sec, derivative=args.derivative, show=args.show,
        )


if __name__ == "__main__":
    main()
