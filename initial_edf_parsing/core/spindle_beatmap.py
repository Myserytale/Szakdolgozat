"""Crisp event-level raster/scatter and marginal frequency rendering for sleep spindles.

Inputs:
    1D arrays of spindle midpoint times (hours from Lights-Off) and spindle frequencies (Hz).
Outputs:
    Populated Matplotlib main scatter `Axes` (plus optional right-hand frequency histogram `Axes`)
    and summary count/percentage dictionary.
"""

import matplotlib.pyplot as plt
import numpy as np

from initial_edf_parsing.core.constants import FAST_COLOR, REF_CUTOFF_HZ, SLOW_COLOR

# Default y-axis bounds (Hz) framing the 11-16 Hz spindle passband with 0.25 Hz padding
DEFAULT_F_MIN = 10.75
DEFAULT_F_MAX = 16.25


def plot_spindle_raster(
    ax: plt.Axes,
    t_hours_sp: np.ndarray,
    freqs_sp: np.ndarray,
    t_max_h: float,
    *,
    f_min: float = DEFAULT_F_MIN,
    f_max: float = DEFAULT_F_MAX,
    cutoff_hz: float = REF_CUTOFF_HZ,
    marker_size: float = 11.0,
    alpha: float = 0.68,
    hist_ax: plt.Axes | None = None,
    hist_bin_hz: float = 0.25,
    hist_xmax: float | None = None,
    show_ref_label: bool = False,
) -> dict[str, float | int]:
    """Plots individual detected spindles as crisp frequency-vs-time scatter events.

    Every spindle is rendered at uniform visual contrast (no amplitude heatmap),
    colored blue below ``cutoff_hz`` and orange at or above ``cutoff_hz``.
    When ``hist_ax`` is provided, draws a matching marginal frequency histogram.

    Args:
        ax: Main Matplotlib `Axes` for time (hours) vs. frequency (Hz).
        t_hours_sp: 1D array of spindle midpoint times in hours from Lights-Off.
        freqs_sp: 1D array of spindle instantaneous frequencies in Hz.
        t_max_h: Right x-axis limit (sleep window duration in hours).
        f_min: Lower frequency bound in Hz.
        f_max: Upper frequency bound in Hz.
        cutoff_hz: Reference split between slow (< cutoff) and fast (>= cutoff) spindles.
        marker_size: Scatter point area in points^2.
        alpha: Marker opacity.
        hist_ax: Optional side `Axes` for the horizontal frequency histogram.
        hist_bin_hz: Histogram bin width in Hz.
        hist_xmax: Optional shared x-axis ceiling for the histogram counts.
        show_ref_label: If True, draws a small text tag above the `cutoff_hz` dashed line.

    Returns:
        Dict with keys `'total'`, `'slow'`, `'fast'`, `'slow_pct'`, `'fast_pct'`, `'max_bin_count'`.
    """
    # Step 1: Keep only finite events inside both the sleep window [0, t_max_h] and passband [f_min, f_max]
    t_arr = np.asarray(t_hours_sp, dtype=float)
    f_arr = np.asarray(freqs_sp, dtype=float)
    keep = (
        np.isfinite(t_arr)
        & np.isfinite(f_arr)
        & (t_arr >= 0.0)
        & (t_arr <= t_max_h)
        & (f_arr >= f_min)
        & (f_arr <= f_max)
    )
    t_valid = t_arr[keep]
    f_valid = f_arr[keep]

    # Step 2: Split events into slow (< 13 Hz) and fast (>= 13 Hz) populations and count each
    is_slow = f_valid < cutoff_hz
    is_fast = ~is_slow
    n_total = int(len(t_valid))
    n_slow = int(np.sum(is_slow))
    n_fast = int(np.sum(is_fast))

    # Step 3: Draw the 13 Hz reference line and scatter fast (orange) + slow (blue) spindle events
    ax.set_facecolor("#ffffff")
    # Dashed horizontal reference line separating slow vs. fast spindle bands
    ax.axhline(
        cutoff_hz,
        color="#475569",
        linestyle="--",
        linewidth=1.0,
        alpha=0.8,
        zorder=1,
    )
    if show_ref_label:
        ax.text(
            0.995,
            cutoff_hz + 0.06,
            f"{cutoff_hz:g} Hz ref",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="bottom",
            color="#334155",
            fontsize=7.8,
            bbox={
                "facecolor": "#ffffff",
                "alpha": 0.85,
                "edgecolor": "none",
                "pad": 1.2,
            },
            zorder=4,
        )

    if n_fast:
        ax.scatter(
            t_valid[is_fast],
            f_valid[is_fast],
            s=marker_size,
            color=FAST_COLOR,
            alpha=alpha,
            edgecolors="none",
            zorder=3,
            label=f"Fast ≥{cutoff_hz:g} Hz ({n_fast})",
        )
    if n_slow:
        ax.scatter(
            t_valid[is_slow],
            f_valid[is_slow],
            s=marker_size,
            color=SLOW_COLOR,
            alpha=alpha,
            edgecolors="none",
            zorder=3,
            label=f"Slow <{cutoff_hz:g} Hz ({n_slow})",
        )

    ax.set_xlim(0.0, t_max_h)
    ax.set_ylim(f_min, f_max)
    ax.set_yticks(np.arange(np.ceil(f_min), np.floor(f_max) + 0.1, 1.0))
    ax.grid(axis="y", color="#cbd5e1", linestyle=":", linewidth=0.75, alpha=0.85, zorder=0)
    ax.grid(axis="x", color="#e2e8f0", linestyle="-", linewidth=0.6, alpha=0.65, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    max_bin_count = 0
    if hist_ax is not None:
        # Step 4: Draw horizontal frequency histogram aligned to the main raster's y-axis
        hist_ax.set_facecolor("#ffffff")
        bins = np.arange(f_min, f_max + hist_bin_hz * 0.5, hist_bin_hz)
        counts, edges = np.histogram(f_valid, bins=bins)
        centers = 0.5 * (edges[:-1] + edges[1:])
        widths = np.diff(edges)
        # Color each 0.25 Hz bar blue (< 13 Hz) or orange (>= 13 Hz)
        colors = [SLOW_COLOR if c < cutoff_hz else FAST_COLOR for c in centers]
        hist_ax.barh(
            centers,
            counts,
            height=widths * 0.9,
            color=colors,
            alpha=0.82,
            edgecolor="#ffffff",
            linewidth=0.35,
            zorder=2,
        )
        hist_ax.axhline(
            cutoff_hz,
            color="#475569",
            linestyle="--",
            linewidth=1.0,
            alpha=0.8,
            zorder=3,
        )
        max_bin_count = int(counts.max()) if len(counts) else 0
        # Leave 12% headroom on the count axis unless a shared ceiling was supplied
        xmax = hist_xmax if hist_xmax is not None else max(1.0, max_bin_count * 1.12)
        hist_ax.set_xlim(0.0, xmax)
        hist_ax.set_ylim(f_min, f_max)
        hist_ax.tick_params(axis="y", labelleft=False, length=0)
        hist_ax.grid(axis="x", color="#e2e8f0", linestyle=":", linewidth=0.7, zorder=0)
        hist_ax.spines["top"].set_visible(False)
        hist_ax.spines["right"].set_visible(False)

    return {
        "total": n_total,
        "slow": n_slow,
        "fast": n_fast,
        "slow_pct": (100.0 * n_slow / n_total) if n_total else 0.0,
        "fast_pct": (100.0 * n_fast / n_total) if n_total else 0.0,
        "max_bin_count": max_bin_count,
    }


def compute_shared_hist_xmax(
    freq_arrays: list[np.ndarray],
    *,
    f_min: float = DEFAULT_F_MIN,
    f_max: float = DEFAULT_F_MAX,
    hist_bin_hz: float = 0.25,
) -> float:
    """Computes a shared histogram x-axis ceiling across multiple EEG channels (with 12% headroom)."""
    # Step 1: Build common 0.25 Hz frequency bin edges
    bins = np.arange(f_min, f_max + hist_bin_hz * 0.5, hist_bin_hz)
    peak = 0
    # Step 2: Find the highest single-bin spindle count across all channels
    for arr in freq_arrays:
        vals = np.asarray(arr, dtype=float)
        vals = vals[np.isfinite(vals) & (vals >= f_min) & (vals <= f_max)]
        if len(vals):
            counts, _ = np.histogram(vals, bins=bins)
            peak = max(peak, int(counts.max()))
    # Step 3: Add 12% visual headroom so bars never touch the right border
    return max(1.0, peak * 1.12)
