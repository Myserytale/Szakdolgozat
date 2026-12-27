"""Multi-Night N2 Segment HRV Correlations & FD Trajectory: Fast vs. Slow Spindles.

Generates a 2x2 diagnostic figure across all usable Stage N2 segments from the
14 forced-desynchrony nights (N=2 participants, SP2–SP8):
  - Panel A: N2 mean HR (bpm) vs. fast spindle density (>=13 Hz, /min), showing
    per-subject Spearman correlations, within-subject z-scored Pearson r, and
    the misleading pooled Spearman rho (Simpson's paradox).
  - Panel B: N2 mean HR (bpm) vs. slow spindle density (<13 Hz, /min).
  - Panel C: Within-subject z-scored log10 HF HRV power vs. fast/slow spindle
    density, testing whether vagal tone tracks fast spindles selectively.
  - Panel D: Forced-desynchrony episode trajectory (SP2 -> SP8) of within-
    subject z-scored N2 HR, fast spindle density, and slow spindle density.

Inputs:
  - ``align_ecg_segments_with_spindles()`` from ``ecg.py``.

Output:
  - ``OUT_FIG_DIR / "ecg_spindle_segment_correlations.png"`` (150 dpi PNG).
"""

import sys
import matplotlib

# Use a non-interactive backend when saving to disk unless --show is passed
if __name__ == "__main__" and "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from initial_edf_parsing.ecg.ecg import (
    BAND_COLORS,
    FAST_CUTOFF_HZ,
    OUT_FIG_DIR,
    SUBJECT_COLORS,
    align_ecg_segments_with_spindles,
    safe_zscore,
)

OUT_PATH = OUT_FIG_DIR / "ecg_spindle_segment_correlations.png"


def plot_hr_panel(
    ax: plt.Axes,
    df_n2: pd.DataFrame,
    y_col: str,
    ylabel: str,
    title: str,
    show_simpson: bool = False,
) -> None:
    """Plot N2 segment mean HR vs. a spindle density metric, per-subject and within-subject.

    Args:
        ax: Target Matplotlib Axes.
        df_n2: DataFrame of aligned N2 segments containing ``subject``,
            ``mean_hr_bpm``, and ``y_col``.
        y_col: Column name for the y-axis spindle density (/min).
        ylabel: Y-axis label string.
        title: Panel title string.
        show_simpson: If True, also display the pooled raw Spearman rho to
            illustrate Simpson's paradox across participants.
    """
    # Step 1: Plot each participant's scatter points, OLS regression line, and Spearman rho
    stats = []
    # Plot scatter + OLS regression line + Spearman rho separately for each participant
    for subj, color in SUBJECT_COLORS.items():
        sub = df_n2[df_n2["subject"] == subj][["mean_hr_bpm", y_col]].dropna()
        x, y = sub["mean_hr_bpm"].to_numpy(float), sub[y_col].to_numpy(float)
        ax.scatter(x, y, color=color, alpha=0.45, s=22, edgecolors="none", label=f"{subj} (n={len(sub)})")
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, slope * xs + intercept, color=color, lw=2.1)
        r_sp, _ = spearmanr(x, y)
        stats.append(f"{subj}: ρ = {r_sp:+.2f}")

    # Step 2: Compute within-subject z-scored Pearson r (and pooled raw rho if requested)
    # Z-score within each participant to remove baseline HR/density differences
    vz = df_n2.groupby("subject")[["mean_hr_bpm", y_col]].transform(safe_zscore).dropna()
    r_z, _ = pearsonr(vz["mean_hr_bpm"], vz[y_col])
    stats.append(f"Within-subj z: r = {r_z:+.2f}")
    if show_simpson:
        # Pooled correlation ignores participant grouping and can flip sign (Simpson's paradox)
        r_raw, _ = spearmanr(df_n2["mean_hr_bpm"], df_n2[y_col])
        stats.append(f"Pooled raw ρ = {r_raw:+.2f} (Simpson's)")

    # Step 3: Add headroom and render the statistics summary box and axes labels
    # Add 25% vertical headroom so the stats annotation box does not overlap points
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(min(-0.3, ymin), ymax + 0.25 * (ymax - ymin))
    ax.text(
        0.02,
        0.97,
        "\n".join(stats),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )
    ax.set_xlabel("N2 Segment Mean HR (bpm)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.9)


def main() -> None:
    """Align N2 ECG segments with YASA spindles and render the 2x2 correlation figure."""
    # Step 1: Load usable ECG segments aligned with YASA spindles and filter to Stage N2
    df_n2 = align_ecg_segments_with_spindles().query("hypno == 2").copy()
    print(f"Aligned N2 segments: n={len(df_n2)} (fast={int(df_n2['fast_count'].sum())}, slow={int(df_n2['slow_count'].sum())})")

    # Step 2: Render Panels A & B (N2 Mean HR vs. fast and slow spindle density)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    ax_fast, ax_slow, ax_hf, ax_fd = axes.ravel()
    plot_hr_panel(
        ax_fast,
        df_n2,
        "fast_density",
        "N2 Fast Spindle Density (/min)",
        f"A. N2 Mean HR vs. Fast (≥{FAST_CUTOFF_HZ:.0f} Hz) Spindles",
        show_simpson=True,
    )
    plot_hr_panel(
        ax_slow,
        df_n2,
        "slow_density",
        "N2 Slow Spindle Density (/min)",
        f"B. N2 Mean HR vs. Slow (<{FAST_CUTOFF_HZ:.0f} Hz) Spindles",
    )

    # Step 3: Render Panel C (within-subject z(log10 HF Power) vs. z(spindle density))
    z_df = df_n2.groupby("subject")[["log10_hf_power", "fast_density", "slow_density"]].transform(safe_zscore).dropna()
    hf_stats = []
    for band, col, label in [
        ("fast", "fast_density", f"Fast ≥{FAST_CUTOFF_HZ:.0f} Hz"),
        ("slow", "slow_density", f"Slow <{FAST_CUTOFF_HZ:.0f} Hz"),
    ]:
        x, y = z_df["log10_hf_power"].to_numpy(float), z_df[col].to_numpy(float)
        ax_hf.scatter(x, y, color=BAND_COLORS[band], alpha=0.35, s=20, edgecolors="none", label=label)
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        ax_hf.plot(xs, slope * xs + intercept, color=BAND_COLORS[band], lw=2.3)
        r_z, _ = pearsonr(x, y)
        hf_stats.append(f"{label}: r = {r_z:+.2f}")

    ymin, ymax = ax_hf.get_ylim()
    ax_hf.set_ylim(ymin, ymax + 0.22 * (ymax - ymin))
    ax_hf.text(
        0.02,
        0.97,
        "\n".join(hf_stats),
        transform=ax_hf.transAxes,
        va="top",
        ha="left",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )
    ax_hf.set_xlabel(r"Within-Subject $z(\log_{10}$ HF Power)")
    ax_hf.set_ylabel("Within-Subject z(N2 Spindle Density)")
    ax_hf.set_title(f"C. Vagal HF Power Tracks Fast Spindles Only (n={len(z_df)})", fontsize=10.5, fontweight="bold")
    ax_hf.grid(True, ls="--", alpha=0.3)
    ax_hf.legend(loc="upper right", fontsize=8.2, framealpha=0.9)

    # Step 4: Render Panel D (forced-desynchrony episode trajectory SP2 -> SP8) and save PNG
    # Highlight SP5 (mid-protocol circadian nadir / peak desynchrony)
    ax_fd.axvspan(4.75, 5.25, color="#e0e0e0", alpha=0.45, zorder=0, label="SP5 (mid-protocol)")
    ep_rows = []
    for subj in SUBJECT_COLORS:
        rows = []
        # Aggregate N2 segments per sleep episode (SP2..SP8) using duration-weighted HR and total counts/min
        for sp, g in df_n2[df_n2["subject"] == subj].groupby("sp"):
            dur_min = g["length"].sum() / 60.0
            rows.append(
                {
                    "subj": subj,
                    "sp": int(sp),
                    "hr": float(np.average(g["mean_hr_bpm"], weights=g["length"])),
                    "fast": float(g["fast_count"].sum() / dur_min),
                    "slow": float(g["slow_count"].sum() / dur_min),
                }
            )
        ndf = pd.DataFrame(rows).sort_values("sp")
        # Z-score each trajectory within-subject across SP2..SP8 so HR and spindle densities share one y-scale
        for c in ("hr", "fast", "slow"):
            ndf[f"z_{c}"] = safe_zscore(ndf[c])
        ep_rows.append(ndf)

    fd_df = pd.concat(ep_rows, ignore_index=True)
    fd_mean = fd_df.groupby("sp")[["z_hr", "z_fast", "z_slow"]].mean().reset_index()
    for col, color, ls, mk, label in [
        ("z_fast", BAND_COLORS["fast"], "-", "o", f"Fast ≥{FAST_CUTOFF_HZ:.0f} Hz (mean ± subj)"),
        ("z_slow", BAND_COLORS["slow"], "-", "s", f"Slow <{FAST_CUTOFF_HZ:.0f} Hz (mean ± subj)"),
        ("z_hr", "#1e293b", "--", "^", "N2 Mean HR (mean ± subj)"),
    ]:
        # Thin faint lines show each individual participant; thick line with markers shows the N=2 mean
        for _, g in fd_df.groupby("subj"):
            ax_fd.plot(g["sp"], g[col], color=color, ls=ls, lw=1.1, alpha=0.28)
        ax_fd.plot(fd_mean["sp"], fd_mean[col], color=color, ls=ls, marker=mk, lw=2.3, ms=6.2, label=label)

    ax_fd.axhline(0.0, color="#666666", ls=":", lw=1.0)
    ymin, ymax = ax_fd.get_ylim()
    ax_fd.set_ylim(ymin, ymax + 0.40 * (ymax - ymin))
    ax_fd.set_xticks(range(2, 9))
    ax_fd.set_xticklabels([f"SP{i}" for i in range(2, 9)])
    ax_fd.set_xlabel("Sleep Episode across Forced Desynchrony Protocol")
    ax_fd.set_ylabel("Within-Subject Z-Score (across SP2–SP8)")
    ax_fd.set_title("D. Forced Desynchrony Trajectory: N2 HR vs. Fast & Slow Spindles", fontsize=10.5, fontweight="bold")
    ax_fd.grid(True, ls="--", alpha=0.3)
    ax_fd.legend(loc="upper center", fontsize=7.8, ncol=2, framealpha=0.92)

    fig.suptitle(
        f"Multi-Night Usable N2 Segments: Fast vs. Slow YASA Spindles (n={len(df_n2)}, N=2 Participants)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150)
    print(f"Saved {OUT_PATH}")
    if "--show" in sys.argv:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
