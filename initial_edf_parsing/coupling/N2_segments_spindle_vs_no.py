"""Compare cardiac metrics between spindle and non-spindle N2 bins."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from initial_edf_parsing.core.reading_working import PROJECT_ROOT as CORE_ROOT

COUPLING_DATASET_DIR = CORE_ROOT / "outputs" / "coupling_dataset"
FIGURES_DIR = CORE_ROOT / "outputs" / "figures" / "coupling"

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


def _short_rec_label(rec_id: str, subject_id: str) -> str:
    """Strip redundant subject prefix from recording_id (e.g., BB0008_SP2 -> SP2)."""
    prefix = f"{subject_id}_"
    return rec_id.removeprefix(prefix)


def _spread_label_positions(
    xs: np.ndarray,
    labels: list[str],
    x_lo: float,
    x_hi: float,
    char_frac: float = 0.013,
) -> np.ndarray:
    """Repel 1D label x-positions in data coords so adjacent recording labels never overlap."""
    n = len(xs)
    if n <= 1:
        return xs.copy()
    span = max(x_hi - x_lo, 1e-9)
    half_widths = np.array([0.5 * (len(lbl) + 1.2) * char_frac * span for lbl in labels])
    lx = xs.copy()
    for _ in range(60):
        for i in range(n - 1):
            min_gap = half_widths[i] + half_widths[i + 1]
            gap = lx[i + 1] - lx[i]
            if gap < min_gap:
                shift = 0.5 * (min_gap - gap)
                lx[i] -= shift
                lx[i + 1] += shift
        lx = np.clip(lx, x_lo + half_widths, x_hi - half_widths)
    return lx


def _draw_metric_band(
    ax: plt.Axes,
    y_center: float,
    values: np.ndarray,
    subject_ids: np.ndarray,
    rec_ids: np.ndarray,
    subjects: list[str],
    subject_colors: dict[str, str | tuple[float, ...]],
    x_lo: float,
    x_hi: float,
    is_pct: bool,
) -> None:
    """Draw one metric band: per-subject paired-difference dots and non-overlapping labels."""
    if values.size == 0:
        return

    # Identify global min and max recording indices within this metric for exact value callouts.
    idx_min = int(np.argmin(values))
    idx_max = int(np.argmax(values))
    extreme_indices = {idx_min, idx_max}

    # Place first subject above center (labels upward) and second below (labels downward).
    n_subj = len(subjects)
    if n_subj == 1:
        dot_offsets = [0.0]
        label_offsets = [0.55]
        vas = ["bottom"]
    elif n_subj == 2:
        dot_offsets = [0.24, -0.24]
        label_offsets = [0.76, -0.76]
        vas = ["bottom", "top"]
    else:
        dot_offsets = np.linspace(0.5, -0.5, n_subj).tolist()
        label_offsets = [d + (0.38 if d >= 0 else -0.38) for d in dot_offsets]
        vas = ["bottom" if d >= 0 else "top" for d in dot_offsets]

    for s_idx, subject in enumerate(subjects):
        mask = np.flatnonzero(subject_ids == subject)
        if mask.size == 0:
            continue
        order = mask[np.argsort(values[mask])]
        s_vals = values[order]
        color = subject_colors[subject]
        y_dot = y_center + dot_offsets[s_idx]
        y_lbl = y_center + label_offsets[s_idx]
        va = vas[s_idx]

        ax.scatter(
            s_vals,
            np.full_like(s_vals, y_dot, dtype=float),
            color=color,
            s=46,
            alpha=0.92,
            edgecolors="white",
            linewidths=0.6,
            zorder=3,
        )

        labels: list[str] = []
        is_ext: list[bool] = []
        for orig_i, val in zip(order, s_vals):
            short_id = _short_rec_label(str(rec_ids[orig_i]), subject)
            if int(orig_i) in extreme_indices:
                val_str = f"{val:+.1f}%" if is_pct else f"{val:+.3g}"
                labels.append(f"{short_id} ({val_str})")
                is_ext.append(True)
            else:
                labels.append(short_id)
                is_ext.append(False)

        lx = _spread_label_positions(s_vals, labels, x_lo, x_hi)
        y_line_start = y_dot + (0.09 if y_lbl > y_dot else -0.09)
        y_line_end = y_lbl - (0.04 if y_lbl > y_dot else -0.04)

        for x_pt, x_tx, lbl, ext in zip(s_vals, lx, labels, is_ext):
            ax.plot(
                [x_pt, x_tx],
                [y_line_start, y_line_end],
                color=color,
                alpha=0.45,
                linewidth=0.75,
                zorder=2,
            )
            ax.text(
                x_tx,
                y_lbl,
                lbl,
                color=color,
                fontsize=7.6 if ext else 7.2,
                fontweight="bold" if ext else "normal",
                ha="center",
                va=va,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4, "alpha": 0.85},
                zorder=6,
            )


def _draw_stats_row(
    ax: plt.Axes,
    y_center: float,
    raw_vals: np.ndarray,
    pct_vals: np.ndarray | None,
    subject_ids: np.ndarray,
    subjects: list[str],
    p_val: float,
    col_x: list[float],
) -> None:
    """Render aligned summary stats (raw med/IQR, %Δ med/IQR, ↓ count, p, per-subject medians)."""
    n_rec = int(raw_vals.size)
    if n_rec == 0:
        return

    raw_q25, raw_med, raw_q75 = np.percentile(raw_vals, [25, 50, 75])
    raw_iqr = raw_q75 - raw_q25
    raw_str = f"{raw_med:+.3g} [{raw_iqr:.3g}]"

    if pct_vals is not None and pct_vals.size:
        pct_q25, pct_med, pct_q75 = np.percentile(pct_vals, [25, 50, 75])
        pct_str = f"{pct_med:+.1f}% [{pct_q75 - pct_q25:.1f}%]"
    else:
        pct_str = "— (crosses 0)"

    n_neg = int(np.sum(raw_vals < 0))
    dir_str = f"{n_neg}/{n_rec} ↓"
    p_str = f"{p_val:.4f}" if np.isfinite(p_val) else "n/a"
    sig = np.isfinite(p_val) and p_val < 0.05

    row_vals = [raw_str, pct_str, dir_str, p_str]
    for cx, text, is_p in zip(col_x, row_vals, [False, False, False, True]):
        ax.text(
            cx,
            y_center + 0.16,
            text,
            fontsize=8.8,
            fontweight="bold" if (is_p and sig) else "normal",
            color="0.1" if (not is_p or sig) else "0.35",
            ha="left",
            va="center",
        )

    # Secondary line shows per-subject medians so subject-level agreement is explicit.
    subj_parts: list[str] = []
    for subj in subjects:
        s_mask = subject_ids == subj
        if not np.any(s_mask):
            continue
        s_raw_med = float(np.median(raw_vals[s_mask]))
        if pct_vals is not None and pct_vals.size:
            s_pct_med = float(np.median(pct_vals[s_mask]))
            subj_parts.append(f"{subj}: {s_pct_med:+.1f}% ({s_raw_med:+.3g})")
        else:
            subj_parts.append(f"{subj}: {s_raw_med:+.3g}")
    if subj_parts:
        ax.text(
            col_x[0],
            y_center - 0.36,
            "   ·   ".join(subj_parts),
            fontsize=7.6,
            color="0.42",
            ha="left",
            va="center",
        )


def plot_paired_differences(
    per_rec: pd.DataFrame,
    summary: pd.DataFrame,
    metrics: list[str],
    output_path: Path,
    bin_sec: int,
    show: bool = False,
) -> Path:
    """Plot compact 2-panel paired differences (shared %Δ + raw dHR_dt) with aligned stats table."""
    subjects = sorted(per_rec["subject_id"].dropna().astype(str).unique())
    base_palette = ["#1f77b4", "#d95f02", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]
    if len(subjects) <= len(base_palette):
        subject_colors = {s: base_palette[i] for i, s in enumerate(subjects)}
    else:
        cmap = plt.get_cmap("tab10" if len(subjects) <= 10 else "turbo", len(subjects))
        subject_colors = {s: cmap(i) for i, s in enumerate(subjects)}

    # Partition into strictly positive-baseline metrics (shared %Δ panel) and zero-crossing metrics.
    pct_metrics: list[str] = []
    raw_only_metrics: list[str] = []
    for metric in metrics:
        paired = per_rec.dropna(subset=[f"{metric}__no_spindle", f"{metric}__spindle"])
        if not paired.empty and (paired[f"{metric}__no_spindle"] > 0).all():
            pct_metrics.append(metric)
        else:
            raw_only_metrics.append(metric)

    p_by_metric = (
        summary.set_index("metric")["wilcoxon_p_across_recordings_exploratory"].to_dict()
        if not summary.empty
        else {}
    )

    # Pre-extract per-metric arrays (per_rec schema: 1 row per paired recording).
    metric_data: dict[str, tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]] = {}
    for metric in [*pct_metrics, *raw_only_metrics]:
        no_col, sp_col, diff_col = (
            f"{metric}__no_spindle",
            f"{metric}__spindle",
            f"{metric}__diff",
        )
        paired = per_rec.dropna(subset=[no_col, sp_col, diff_col])
        raw_vals = paired[diff_col].to_numpy(dtype=float)
        pct_vals = (
            100.0 * raw_vals / paired[no_col].to_numpy(dtype=float)
            if metric in pct_metrics
            else None
        )
        subj_arr = paired["subject_id"].astype(str).to_numpy()
        rec_arr = paired["recording_id"].astype(str).to_numpy()
        metric_data[metric] = (raw_vals, pct_vals, subj_arr, rec_arr)

    has_pct = bool(pct_metrics)
    has_raw_only = bool(raw_only_metrics)
    n_panels = int(has_pct) + int(has_raw_only)
    height_ratios = [
        *([] if not has_pct else [len(pct_metrics)]),
        *([] if not has_raw_only else [len(raw_only_metrics)]),
    ]
    total_rows = max(len(pct_metrics) + len(raw_only_metrics), 1)
    fig = plt.figure(figsize=(13.5, 2.05 * total_rows + 1.6))
    gs = fig.add_gridspec(
        n_panels,
        2,
        width_ratios=[1.75, 1.25],
        height_ratios=height_ratios,
        hspace=0.38,
        wspace=0.06,
    )

    band_step = 3.0
    col_x = [0.01, 0.36, 0.68, 0.86]
    col_headers = list(zip(["Raw Δ med [IQR]", "%Δ med [IQR]", "↓ / n", "p (exp.)"], col_x))

    panel_row = 0
    if has_pct:
        ax_pct = fig.add_subplot(gs[panel_row, 0])
        ax_stats_pct = fig.add_subplot(gs[panel_row, 1])

        all_pct = np.concatenate(
            [metric_data[m][1] for m in pct_metrics if metric_data[m][1] is not None]
        )
        lo_p = min(0.0, float(np.min(all_pct)))
        hi_p = max(0.0, float(np.max(all_pct)))
        pad_p = 0.16 * max(hi_p - lo_p, 1.0)
        x_lo_p, x_hi_p = lo_p - pad_p, hi_p + pad_p

        ax_pct.axvline(0.0, color="0.35", linestyle="--", linewidth=1.1, zorder=1)
        y_centers = [(len(pct_metrics) - 1 - i) * band_step for i in range(len(pct_metrics))]
        y_min_p, y_max_p = -1.5, (len(pct_metrics) - 1) * band_step + 1.5

        for idx, (metric, yc) in enumerate(zip(pct_metrics, y_centers)):
            raw_vals, pct_vals, subj_arr, rec_arr = metric_data[metric]
            assert pct_vals is not None
            _draw_metric_band(
                ax_pct,
                yc,
                pct_vals,
                subj_arr,
                rec_arr,
                subjects,
                subject_colors,
                x_lo_p,
                x_hi_p,
                is_pct=True,
            )
            _draw_stats_row(
                ax_stats_pct,
                yc,
                raw_vals,
                pct_vals,
                subj_arr,
                subjects,
                p_by_metric.get(metric, np.nan),
                col_x,
            )
            if idx < len(pct_metrics) - 1:
                sep_y = yc - 0.5 * band_step
                ax_pct.axhline(sep_y, color="0.88", linewidth=0.9, zorder=0)
                ax_stats_pct.axhline(sep_y, color="0.88", linewidth=0.9, zorder=0)

        ax_pct.set_xlim(x_lo_p, x_hi_p)
        ax_pct.set_ylim(y_min_p, y_max_p)
        ax_pct.set_yticks(y_centers, pct_metrics)
        ax_pct.tick_params(axis="y", labelsize=10)
        for lbl in ax_pct.get_yticklabels():
            lbl.set_fontweight("bold")
        ax_pct.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
        ax_pct.set_xlabel(
            "Relative paired difference: %Δ = 100 × (Spindle − No spindle) / No spindle"
        )
        ax_pct.set_title(
            "Relative change across positive-baseline metrics", loc="left", fontsize=10, pad=8
        )
        ax_pct.spines[["top", "right"]].set_visible(False)
        ax_pct.grid(axis="x", alpha=0.25)

        ax_stats_pct.set_xlim(0.0, 1.0)
        ax_stats_pct.set_ylim(y_min_p, y_max_p)
        ax_stats_pct.axis("off")
        for header, hx in col_headers:
            ax_stats_pct.text(
                hx,
                y_max_p + 0.25,
                header,
                fontsize=8.8,
                fontweight="bold",
                color="0.2",
                ha="left",
                va="bottom",
            )
        ax_stats_pct.plot(
            [0.0, 0.99], [y_max_p + 0.05, y_max_p + 0.05], color="0.4", linewidth=0.9, clip_on=False
        )
        panel_row += 1

    if has_raw_only:
        ax_raw = fig.add_subplot(gs[panel_row, 0])
        ax_stats_raw = fig.add_subplot(gs[panel_row, 1])

        all_raw = np.concatenate([metric_data[m][0] for m in raw_only_metrics])
        lo_r = min(0.0, float(np.min(all_raw)))
        hi_r = max(0.0, float(np.max(all_raw)))
        pad_r = 0.16 * max(hi_r - lo_r, 1e-6)
        x_lo_r, x_hi_r = lo_r - pad_r, hi_r + pad_r

        ax_raw.axvline(0.0, color="0.35", linestyle="--", linewidth=1.1, zorder=1)
        y_centers_r = [
            (len(raw_only_metrics) - 1 - i) * band_step for i in range(len(raw_only_metrics))
        ]
        y_min_r, y_max_r = -1.5, (len(raw_only_metrics) - 1) * band_step + 1.5

        for idx, (metric, yc) in enumerate(zip(raw_only_metrics, y_centers_r)):
            raw_vals, _, subj_arr, rec_arr = metric_data[metric]
            _draw_metric_band(
                ax_raw,
                yc,
                raw_vals,
                subj_arr,
                rec_arr,
                subjects,
                subject_colors,
                x_lo_r,
                x_hi_r,
                is_pct=False,
            )
            _draw_stats_row(
                ax_stats_raw,
                yc,
                raw_vals,
                None,
                subj_arr,
                subjects,
                p_by_metric.get(metric, np.nan),
                col_x,
            )
            if idx < len(raw_only_metrics) - 1:
                sep_y = yc - 0.5 * band_step
                ax_raw.axhline(sep_y, color="0.88", linewidth=0.9, zorder=0)
                ax_stats_raw.axhline(sep_y, color="0.88", linewidth=0.9, zorder=0)

        ax_raw.set_xlim(x_lo_r, x_hi_r)
        ax_raw.set_ylim(y_min_r, y_max_r)
        ax_raw.set_yticks(y_centers_r, raw_only_metrics)
        ax_raw.tick_params(axis="y", labelsize=10)
        for lbl in ax_raw.get_yticklabels():
            lbl.set_fontweight("bold")
        ax_raw.set_xlabel("Raw paired difference: Δ = Spindle − No spindle")
        ax_raw.set_title(
            "Raw difference for zero-crossing metric (%Δ undefined)", loc="left", fontsize=10, pad=8
        )
        ax_raw.spines[["top", "right"]].set_visible(False)
        ax_raw.grid(axis="x", alpha=0.25)

        ax_stats_raw.set_xlim(0.0, 1.0)
        ax_stats_raw.set_ylim(y_min_r, y_max_r)
        ax_stats_raw.axis("off")

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=subject_colors[s],
            markeredgecolor="white",
            markersize=7.5,
            label=f"{s} (top)"
            if i == 0 and len(subjects) == 2
            else (f"{s} (bottom)" if i == 1 and len(subjects) == 2 else s),
        )
        for i, s in enumerate(subjects)
    ] + [
        Line2D([0], [0], color="0.35", linestyle="--", linewidth=1.1, label="No difference (0)"),
    ]

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncol=min(len(legend_handles), 4),
        frameon=True,
        fontsize=8.8,
    )
    fig.suptitle(
        f"N2 cardiac metrics: Spindle vs. No-spindle paired differences ({bin_sec} s bins)",
        fontsize=12.5,
        fontweight="bold",
        y=0.975,
    )
    fig.text(
        0.36,
        0.935,
        "← Lower during spindle bins   |   Higher during spindle bins →",
        ha="center",
        va="center",
        fontsize=9.2,
        color="0.35",
    )
    fig.text(
        0.5,
        0.005,
        "Labels show recording IDs (bold = min/max extreme with exact value). Secondary stats lines show per-subject medians. Wilcoxon p-values are exploratory across recordings.",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color="0.4",
    )
    fig.subplots_adjust(left=0.09, right=0.985, top=0.88, bottom=0.115)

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
