"""Per-Night Reference Unmasks the Cardiac Signature of Sleep Stages (34 Subjects, 230 Nights).

Compares raw pooled heart rate (bpm) against per-night N2-referenced delta-HR
across the 5 AASM sleep stages (Wake, REM, N1, N2, SWS) over all 34 subjects
(230 nights) in ``ECG_HYP_CSV``:
  - Panel A: Raw mean HR per stage for each of the 34 subjects (colored by
    resting N2 HR) + 34-subject mean, showing how large between-subject baseline
    differences mask the sleep-stage curve (low ANOVA eta^2).
  - Panel B: Same-night N2-referenced delta-HR (``delta_hr_from_n2_bpm``),
    collapsing all 34 subjects onto a single tight U-shaped curve (Wake > REM >
    N1 > N2 > SWS) with dramatically higher stage-explained variance (eta^2).

Inputs:
  - ``load_per_night_hypno_ecg()`` from ``ecg.py`` (both ``all_usable`` and
    ``twave_qc`` T-wave double-count filtered sets).

Outputs:
  - ``REPORTS_DIR / "ecg_per_night_normalization_summary.csv"``
  - ``OUT_FIG_DIR / "ecg_hypnogram_per_night_normalization.png"`` (160 dpi PNG).
"""

import sys

import matplotlib

# Use a non-interactive backend when saving to disk unless --show is passed
if "--show" not in sys.argv:
    matplotlib.use("Agg")

from matplotlib.cm import ScalarMappable, coolwarm
from matplotlib.colors import Normalize
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import f_oneway, spearmanr

from initial_edf_parsing.core.paths import REPORTS_DIR
from initial_edf_parsing.ecg.ecg import (
    AASM_STAGE_ORDER,
    NORM_METRICS,
    OUT_FIG_DIR,
    load_per_night_hypno_ecg,
)

OUT_FIG_PATH = OUT_FIG_DIR / "ecg_hypnogram_per_night_normalization.png"
OUT_CSV_PATH = REPORTS_DIR / "ecg_per_night_normalization_summary.csv"


def compute_anova_eta2(df: pd.DataFrame, col: str) -> tuple[float, float]:
    """Compute 5-stage one-way ANOVA eta-squared (SS_between / SS_total) and F-statistic.

    Args:
        df: Segment DataFrame containing ``stage_label`` and ``col``.
        col: Numeric metric column name to test across the 5 AASM stages.

    Returns:
        ``(eta2, F_stat)`` where ``eta2`` is in ``[0, 1]`` (proportion of
        variance explained by sleep stage), or ``(nan, nan)`` if < 2 stages exist.
    """
    # Step 1: Group metric values by AASM stage and compute total sum of squares
    sub = df[["stage_label", col]].dropna()
    groups = [g[col].to_numpy(float) for _, g in sub.groupby("stage_label") if len(g) > 0]
    if len(groups) < 2:
        return np.nan, np.nan
    vals = sub[col].to_numpy(float)
    grand = float(np.mean(vals))
    ss_total = float(np.sum((vals - grand) ** 2))
    if ss_total <= 0:
        return np.nan, np.nan
    # Step 2: Compute between-group sum of squares, eta-squared, and one-way ANOVA F
    # Between-group sum of squares: sum_k n_k * (mean_k - grand_mean)^2
    ss_between = sum(len(g) * (float(np.mean(g)) - grand) ** 2 for g in groups)
    f_stat, _ = f_oneway(*groups)
    return float(ss_between / ss_total), float(f_stat)


def compute_nrem_spearman(df: pd.DataFrame, col: str) -> tuple[float, float]:
    """Compute Spearman rho and p-value against ordinal NREM depth (W=0, N1=1, N2=2, SWS=3).

    Args:
        df: Segment DataFrame containing ``nrem_depth`` (NaN for REM) and ``col``.
        col: Numeric metric column name.

    Returns:
        ``(rho, p_value)`` from ``scipy.stats.spearmanr``, or ``(nan, nan)`` if < 3 rows.
    """
    sub = df[["nrem_depth", col]].dropna()
    if len(sub) < 3:
        return np.nan, np.nan
    rho, pval = spearmanr(sub["nrem_depth"], sub[col])
    return float(rho), float(pval)


def build_summary_table(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute ANOVA eta2, NREM Spearman rho, and 34-subject stage means across normalizations.

    Args:
        datasets: Mapping from dataset label (e.g., ``"all_usable"``,
            ``"twave_qc"``) to segment DataFrames produced by
            ``load_per_night_hypno_ecg()``.

    Returns:
        Summary DataFrame with one row per ``(dataset, metric)`` pair.
    """
    # Step 1: Loop over datasets and HRV/HR metrics to compare 4 normalization tiers
    rows: list[dict] = []
    for ds_name, df in datasets.items():
        for metric in NORM_METRICS:
            # Compare global (raw), per-subject, per-night, and duration-weighted per-night z-scores
            eta_raw, f_raw = compute_anova_eta2(df, f"z_global_{metric}")
            eta_subj, f_subj = compute_anova_eta2(df, f"z_subj_{metric}")
            eta_night, f_night = compute_anova_eta2(df, f"z_night_{metric}")
            eta_nw, f_nw = compute_anova_eta2(df, f"z_night_w_{metric}")

            rho_raw, p_raw = compute_nrem_spearman(df, f"z_global_{metric}")
            rho_subj, p_subj = compute_nrem_spearman(df, f"z_subj_{metric}")
            rho_night, p_night = compute_nrem_spearman(df, f"z_night_{metric}")

            # Step 2: Compute 34-subject grand stage means (equal weight per participant)
            # Average within-subject first, then across subjects, so all 34 subjects weight equally
            subj_stage = (
                df.groupby(["subject", "stage_label"])[f"z_night_{metric}"]
                .mean()
                .groupby("stage_label")
                .mean()
            )
            row = {
                "dataset": ds_name,
                "metric": metric,
                "n_segments": int(df[metric].notna().sum()),
                "n_subjects": int(df.loc[df[metric].notna(), "subject"].nunique()),
                "eta2_raw": eta_raw,
                "F_raw": f_raw,
                "eta2_per_subject": eta_subj,
                "F_per_subject": f_subj,
                "eta2_per_night": eta_night,
                "F_per_night": f_night,
                "eta2_per_night_weighted": eta_nw,
                "F_per_night_weighted": f_nw,
                "per_night_vs_raw_ratio": eta_night / eta_raw if eta_raw > 0 else np.nan,
                "rho_nrem_raw": rho_raw,
                "p_nrem_raw": p_raw,
                "rho_nrem_per_subject": rho_subj,
                "p_nrem_per_subject": p_subj,
                "rho_nrem_per_night": rho_night,
                "p_nrem_per_night": p_night,
            }
            for st in AASM_STAGE_ORDER:
                row[f"mean_{st}"] = float(subj_stage.get(st, np.nan))
            rows.append(row)
    return pd.DataFrame(rows)


def compute_subject_color_map(df_qc: pd.DataFrame) -> tuple[dict[str, tuple], Normalize, pd.Series]:
    """Map each of the 34 subjects to a ``coolwarm`` RGBA color by resting N2 HR.

    Args:
        df_qc: T-wave QC-filtered segment DataFrame with ``subject`` and
            ``night_n2_hr_bpm`` columns.

    Returns:
        ``(colors_dict, norm, subj_n2_series)`` for plotting and colorbar rendering.
    """
    subj_n2 = df_qc.groupby("subject")["night_n2_hr_bpm"].mean().sort_values()
    norm = Normalize(vmin=float(subj_n2.min()), vmax=float(subj_n2.max()))
    colors = {subj: coolwarm(norm(float(val))) for subj, val in subj_n2.items()}
    return colors, norm, subj_n2


def plot_panel_a(
    ax: plt.Axes,
    df_qc: pd.DataFrame,
    subj_colors: dict[str, tuple],
    norm: Normalize,
    eta_raw_qc: float,
) -> None:
    """Plot Panel A: raw mean HR (bpm) per stage for all 34 subjects.

    Args:
        ax: Target Matplotlib Axes.
        df_qc: T-wave QC-filtered segment DataFrame.
        subj_colors: Subject -> RGBA color mapping from ``compute_subject_color_map``.
        norm: Matplotlib ``Normalize`` instance for the resting N2 HR colorbar.
        eta_raw_qc: One-way ANOVA eta^2 on raw HR across the 5 stages.
    """
    # Step 1: Pivot raw mean HR to (34 subjects x 5 stages) and plot each subject
    x = np.arange(len(AASM_STAGE_ORDER), dtype=float)
    # Pivot to (34 subjects x 5 AASM stages)
    subj_raw = (
        df_qc.groupby(["subject", "stage_label"])["mean_hr_bpm"]
        .mean()
        .unstack("stage_label")
        .reindex(columns=AASM_STAGE_ORDER)
    )
    for subj, row in subj_raw.iterrows():
        ax.plot(x, row.to_numpy(float), color=subj_colors[subj], lw=1.3, alpha=0.58)

    # Step 2: Overlay the 34-subject grand mean and inset resting-HR colorbar
    grand_mean = subj_raw.mean(axis=0).to_numpy(float)
    ax.plot(
        x,
        grand_mean,
        color="#111111",
        marker="o",
        lw=2.6,
        ms=6.2,
        zorder=6,
        label=f"34-Subject Mean (η² = {100 * eta_raw_qc:.1f}%)",
    )

    # Embedded horizontal colorbar showing each subject's resting N2 HR
    cax = ax.inset_axes([0.52, 0.87, 0.44, 0.045])
    sm = ScalarMappable(norm=norm, cmap=coolwarm)
    cbar = plt.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label("Subject Resting N2 HR (bpm)", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.5)

    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin - 3.0, ymax + 7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(AASM_STAGE_ORDER, fontsize=9.5)
    ax.set_xlabel("Hypnogram Stage (34 Subjects)")
    ax.set_ylabel("Raw Mean Heart Rate (bpm)")
    ax.set_title("A. Raw Mean Heart Rate by Stage (34 Subjects)", fontsize=10.5, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.3, framealpha=0.92)


def plot_panel_b(
    ax: plt.Axes,
    df_qc: pd.DataFrame,
    subj_colors: dict[str, tuple],
    eta_night_qc: float,
) -> None:
    """Plot Panel B: delta-HR relative to same-night N2 across all 34 subjects.

    Args:
        ax: Target Matplotlib Axes.
        df_qc: T-wave QC-filtered segment DataFrame.
        subj_colors: Subject -> RGBA color mapping from ``compute_subject_color_map``.
        eta_night_qc: One-way ANOVA eta^2 on per-night normalized HR across the 5 stages.
    """
    # Step 1: Pivot per-night delta-HR (vs. same-night N2) and plot all 34 subjects
    x = np.arange(len(AASM_STAGE_ORDER), dtype=float)
    subj_delta = (
        df_qc.groupby(["subject", "stage_label"])["delta_hr_from_n2_bpm"]
        .mean()
        .unstack("stage_label")
        .reindex(columns=AASM_STAGE_ORDER)
    )
    for subj, row in subj_delta.iterrows():
        ax.plot(x, row.to_numpy(float), color=subj_colors[subj], lw=1.25, alpha=0.50)

    # Step 2: Overlay 34-subject mean ± 95% CI errorbars and stage value annotations
    # 34-subject mean and 95% confidence interval (1.96 * SEM) per stage
    means = subj_delta.mean(axis=0).to_numpy(float)
    counts = subj_delta.notna().sum(axis=0).to_numpy(float)
    ci95 = 1.96 * subj_delta.std(axis=0, ddof=1).to_numpy(float) / np.sqrt(counts)

    ax.axhline(0.0, color="#475569", ls="--", lw=1.15, label="Same-Night N2 Baseline (0 bpm)")
    ax.errorbar(
        x,
        means,
        yerr=ci95,
        color="#111111",
        marker="o",
        lw=2.6,
        ms=6.2,
        capsize=4.0,
        zorder=7,
        label=f"34-Subject Mean ± 95% CI (η² = {100 * eta_night_qc:.1f}%)",
    )

    # Place numeric +delta bpm labels above or below each errorbar cap to avoid overlaps
    label_offsets = (+1.7, +1.5, +1.5, -2.3, +1.5)
    for xi, mv, ci, dy in zip(x, means, ci95, label_offsets):
        va = "bottom" if dy > 0 else "top"
        ax.text(
            xi + (0.06 if xi == 0 else 0.0),
            mv + (ci + 0.55 if dy > 0 else -(ci + 0.65)),
            f"{mv:+.1f}",
            ha="center",
            va=va,
            fontsize=8.6,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8),
        )

    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin - 2.5, ymax + 3.5)
    ax.set_xticks(x)
    ax.set_xticklabels(AASM_STAGE_ORDER, fontsize=9.5)
    ax.set_xlabel("Hypnogram Stage (34 Subjects)")
    ax.set_ylabel("ΔHR vs. Same-Night N2 Sleep (bpm)")
    ax.set_title("B. Per-Night Normalized ΔHR vs. Same-Night N2", fontsize=10.5, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.3, framealpha=0.92)


def main() -> None:
    """Load all-usable and T-wave QC datasets, save summary CSV, and render 2-panel figure."""
    # Step 1: Load both all-usable and T-wave QC datasets and export summary CSV
    df_all = load_per_night_hypno_ecg(filter_twave_double_count=False)
    df_qc = load_per_night_hypno_ecg(filter_twave_double_count=True)

    summary_df = build_summary_table({"all_usable": df_all, "twave_qc": df_qc})
    OUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(OUT_CSV_PATH, index=False)

    n_subj = int(df_qc["subject"].nunique())
    n_nights = int(df_qc.groupby(["subject", "sp"]).ngroups)
    print(
        f"Loaded {len(df_all):,} all-usable segments | T-wave QC: {len(df_qc):,} segments "
        f"({n_subj} subjects, {n_nights} nights)"
    )
    print(f"Saved summary CSV: {OUT_CSV_PATH}\n")
    disp_cols = [
        "dataset",
        "metric",
        "n_segments",
        "eta2_raw",
        "eta2_per_subject",
        "eta2_per_night",
        "per_night_vs_raw_ratio",
        "rho_nrem_raw",
        "rho_nrem_per_night",
    ]
    print(summary_df[disp_cols].round(3).to_string(index=False))

    # Step 2: Render Panel A (raw HR) vs. Panel B (per-night N2-referenced delta-HR)
    s_qc = summary_df[(summary_df["dataset"] == "twave_qc") & (summary_df["metric"] == "mean_hr_bpm")].iloc[0]
    subj_colors, norm, _ = compute_subject_color_map(df_qc)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.8, 5.1))
    plot_panel_a(ax_a, df_qc, subj_colors, norm, float(s_qc["eta2_raw"]))
    plot_panel_b(ax_b, df_qc, subj_colors, float(s_qc["eta2_per_night"]))

    fig.suptitle(
        f"Sleep-Stage Heart Rate Across {n_subj} Subjects ({n_nights} Nights): Raw vs. Same-Night N2 Reference",
        fontsize=12.2,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])

    OUT_FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG_PATH, dpi=160)
    print(f"\nSaved figure: {OUT_FIG_PATH}")
    if "--show" in sys.argv:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
