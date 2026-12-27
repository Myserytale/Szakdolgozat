"""Compare cardiac metrics between spindle and non-spindle N2 bins."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from initial_edf_parsing.core.paths import (
    COUPLING_DATASET_DIR,
    COUPLING_FIG_DIR as FIGURES_DIR,
)

STAGE = 2
DEFAULT_BIN_SEC = 10
DEFAULT_METRICS = ["hr_bpm", "dHR_dt", "hrv_hf_1m", "hrv_hf_2_5m"]

if __name__ == "__main__" and "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter


def load_n2_bins(bin_sec: int, exclude_boundary_bins: bool = False) -> pd.DataFrame:
    """Load N2 bins, optionally removing bins near each N2 bout's boundaries."""
    ts_path = COUPLING_DATASET_DIR / f"timeseries_{bin_sec}s.csv"
    df = pd.read_csv(ts_path)
    df = df.sort_values(["recording_id", "t_start_s"]).reset_index(drop=True)

    is_n2 = df["stage_code"] == STAGE
    bout_change = is_n2.ne(is_n2.shift(1)) | df["recording_id"].ne(df["recording_id"].shift(1))
    df["bout_id"] = bout_change.cumsum()

    n2 = df.loc[is_n2].copy()
    if exclude_boundary_bins:
        pos_in_bout = n2.groupby("bout_id").cumcount()
        bout_length = n2.groupby("bout_id")["bout_id"].transform("size")
        interior_mask = (pos_in_bout > 2) & (pos_in_bout < bout_length - 1)
        n2 = n2.loc[interior_mask].copy()

    return n2


def summarize_per_recording(
    n2_bins: pd.DataFrame, metrics: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize paired medians; recording-level Wilcoxon tests are exploratory."""
    keys = ["subject_id", "recording_id"]
    required = {*keys, "has_spindle", *metrics}
    missing = required.difference(n2_bins.columns)
    if missing:
        raise KeyError(f"Missing required N2-bin columns: {', '.join(sorted(missing))}")
    if not metrics:
        raise ValueError("At least one metric is required.")
    if not n2_bins["has_spindle"].isin([0, 1, False, True]).all():
        raise ValueError("has_spindle must contain only 0/1 or boolean values.")

    bins = n2_bins.copy()
    bins["has_spindle"] = bins["has_spindle"].astype("int8")

    counts = (
        bins.groupby([*keys, "has_spindle"], observed=True)
        .size()
        .unstack("has_spindle", fill_value=0)
        .reindex(columns=[0, 1], fill_value=0)
        .rename(columns={0: "n_no_spindle", 1: "n_spindle"})
        .reset_index()
    )
    grouped = bins.groupby([*keys, "has_spindle"], observed=True)[metrics].median()
    expected_columns = pd.MultiIndex.from_product([metrics, [0, 1]])
    wide = grouped.unstack("has_spindle").reindex(columns=expected_columns)

    per_rec = counts.copy()
    summary_rows = []
    rec_index = pd.MultiIndex.from_frame(per_rec[keys])

    for metric in metrics:
        no_sp = wide[(metric, 0)].reindex(rec_index).to_numpy(dtype=float)
        sp = wide[(metric, 1)].reindex(rec_index).to_numpy(dtype=float)
        paired = np.isfinite(no_sp) & np.isfinite(sp)
        paired_no_sp, paired_sp = no_sp[paired], sp[paired]
        diff = paired_sp - paired_no_sp

        per_rec[f"{metric}__no_spindle"] = no_sp
        per_rec[f"{metric}__spindle"] = sp
        per_rec[f"{metric}__diff"] = sp - no_sp

        n_rec = int(paired.sum())
        if n_rec >= 2 and np.any(diff != 0):
            stat, p_val = wilcoxon(diff)
        else:
            stat, p_val = np.nan, np.nan

        summary_rows.append(
            {
                "metric": metric,
                "n_recordings": n_rec,
                "median_no_spindle": float(np.median(paired_no_sp)) if n_rec else np.nan,
                "median_spindle": float(np.median(paired_sp)) if n_rec else np.nan,
                "median_diff_spindle_minus_no": float(np.median(diff)) if n_rec else np.nan,
                "iqr_diff": float(np.percentile(diff, 75) - np.percentile(diff, 25))
                if n_rec
                else np.nan,
                "wilcoxon_stat": float(stat) if np.isfinite(stat) else np.nan,
                "wilcoxon_p_across_recordings_exploratory": float(p_val)
                if np.isfinite(p_val)
                else np.nan,
            }
        )

    return per_rec, pd.DataFrame(summary_rows)


def _format_stats_summary(
    raw_vals: np.ndarray,
    pct_vals: np.ndarray | None,
    p_val: float,
) -> str:
    """Format compact median [IQR] and exploratory Wilcoxon p summary for one metric."""
    raw_q25, raw_med, raw_q75 = np.percentile(raw_vals, [25, 50, 75])
    n_neg = int(np.sum(raw_vals < 0))
    p_str = f"{p_val:.4f}" if np.isfinite(p_val) else "n/a"
    if pct_vals is not None and pct_vals.size:
        pct_q25, pct_med, pct_q75 = np.percentile(pct_vals, [25, 50, 75])
        return (
            f"Δ={raw_med:+.3g} [{raw_q75 - raw_q25:.3g}]  |  "
            f"%Δ={pct_med:+.1f}% [{pct_q75 - pct_q25:.1f}%]  |  "
            f"{n_neg}/{len(raw_vals)} ↓  |  p={p_str}"
        )
    return f"Δ={raw_med:+.3g} [{raw_q75 - raw_q25:.3g}]  |  {n_neg}/{len(raw_vals)} ↓  |  p={p_str}"


def plot_paired_differences(
    per_rec: pd.DataFrame,
    summary: pd.DataFrame,
    metrics: list[str],
    output_path: Path,
    bin_sec: int,
    show: bool = False,
) -> Path:
    """Plot paired differences (%Δ for positive-baseline metrics, raw Δ for zero-crossing)."""
    subjects = sorted(per_rec["subject_id"].dropna().astype(str).unique())
    palette = ["#1f77b4", "#d95f02", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]
    subject_colors = {s: palette[i % len(palette)] for i, s in enumerate(subjects)}
    p_by_metric = (
        summary.set_index("metric")["wilcoxon_p_across_recordings_exploratory"].to_dict()
        if not summary.empty
        else {}
    )

    pct_metrics: list[str] = []
    raw_metrics: list[str] = []
    for metric in metrics:
        paired = per_rec.dropna(subset=[f"{metric}__no_spindle", f"{metric}__spindle"])
        if not paired.empty and (paired[f"{metric}__no_spindle"] > 0).all():
            pct_metrics.append(metric)
        else:
            raw_metrics.append(metric)

    panel_groups = [
        (pct_metrics, True, "Relative change across positive-baseline metrics",
         "Relative paired difference: %Δ = 100 × (Spindle − No spindle) / No spindle"),
        (raw_metrics, False, "Raw difference for zero-crossing metric (%Δ undefined)",
         "Raw paired difference: Δ = Spindle − No spindle"),
    ]
    panel_groups = [g for g in panel_groups if g[0]]

    total_rows = max(sum(len(g[0]) for g in panel_groups), 1)
    fig, axes = plt.subplots(
        len(panel_groups),
        1,
        figsize=(11.5, 2.0 * total_rows + 1.5),
        gridspec_kw={"height_ratios": [len(g[0]) for g in panel_groups]},
        squeeze=False,
    )

    for ax, (group_metrics, is_pct, title, xlabel) in zip(axes[:, 0], panel_groups):
        y_centers = list(reversed(range(len(group_metrics))))
        ax.axvline(0.0, color="0.35", linestyle="--", linewidth=1.1, zorder=1)

        all_x: list[np.ndarray] = []
        for y_c, metric in zip(y_centers, group_metrics):
            paired = per_rec.dropna(subset=[f"{metric}__no_spindle", f"{metric}__spindle", f"{metric}__diff"])
            raw_vals = paired[f"{metric}__diff"].to_numpy(dtype=float)
            pct_vals = (
                100.0 * raw_vals / paired[f"{metric}__no_spindle"].to_numpy(dtype=float)
                if is_pct
                else None
            )
            plot_vals = pct_vals if pct_vals is not None else raw_vals
            all_x.append(plot_vals)

            subj_arr = paired["subject_id"].astype(str).to_numpy()
            offsets = np.linspace(0.14, -0.14, max(len(subjects), 1))
            for s_idx, subj in enumerate(subjects):
                vals_s = plot_vals[subj_arr == subj]
                if vals_s.size == 0:
                    continue
                y_pos = np.full(vals_s.size, y_c + (offsets[s_idx] if len(subjects) > 1 else 0.0))
                ax.scatter(
                    vals_s, y_pos, color=subject_colors[subj], s=44, alpha=0.88,
                    edgecolors="white", linewidths=0.6, zorder=3,
                )

            if raw_vals.size > 0:
                ax.text(
                    0.99, y_c + 0.34,
                    _format_stats_summary(raw_vals, pct_vals, p_by_metric.get(metric, np.nan)),
                    transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                    fontsize=8.2, color="0.25",
                )

        if all_x:
            flat_x = np.concatenate(all_x)
            lo, hi = min(0.0, float(np.min(flat_x))), max(0.0, float(np.max(flat_x)))
            pad = 0.18 * max(hi - lo, 1e-6)
            ax.set_xlim(lo - pad, hi + pad)

        ax.set_ylim(-0.55, len(group_metrics) - 0.35)
        ax.set_yticks(y_centers, group_metrics)
        for lbl in ax.get_yticklabels():
            lbl.set_fontweight("bold")
        if is_pct:
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.25)

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=subject_colors[s],
               markeredgecolor="white", markersize=7.5, label=s)
        for s in subjects
    ] + [Line2D([0], [0], color="0.35", linestyle="--", linewidth=1.1, label="No difference (0)")]

    fig.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.02),
        ncol=min(len(legend_handles), 4), frameon=True, fontsize=8.8,
    )
    fig.suptitle(
        f"N2 cardiac metrics: Spindle vs. No-spindle paired differences ({bin_sec} s bins)",
        fontsize=12.5, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.94))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-sec", type=int, choices=(1, 5, 10), default=DEFAULT_BIN_SEC)
    parser.add_argument(
        "--exclude-boundary-bins",
        action="store_true",
        help="Exclude the first 3 and final bin of each N2 bout.",
    )
    parser.add_argument("--show", action="store_true", help="Display the plot after saving it.")
    args = parser.parse_args()

    n2_bins = load_n2_bins(args.bin_sec, exclude_boundary_bins=args.exclude_boundary_bins)
    if n2_bins.empty:
        raise ValueError("No N2 bins found in the selected timeseries dataset.")

    per_rec, summary = summarize_per_recording(n2_bins, DEFAULT_METRICS)
    per_recording_path = COUPLING_DATASET_DIR / "n2_spindle_vs_no_spindle_per_recording.csv"
    summary_path = COUPLING_DATASET_DIR / "n2_spindle_vs_no_spindle_summary.csv"
    plot_path = FIGURES_DIR / "n2_spindle_vs_no_spindle_paired_diffs.png"

    per_recording_path.parent.mkdir(parents=True, exist_ok=True)
    per_rec.to_csv(per_recording_path, index=False)
    summary.to_csv(summary_path, index=False)
    plot_paired_differences(
        per_rec, summary, DEFAULT_METRICS, plot_path, args.bin_sec, show=args.show
    )
    print(f"Per-recording results: {per_recording_path}")
    print(f"Summary: {summary_path}")
    print(f"Paired difference plot: {plot_path}")


if __name__ == "__main__":
    main()
