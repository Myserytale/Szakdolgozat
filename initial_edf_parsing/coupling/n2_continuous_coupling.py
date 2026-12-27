"""Steps 1-4: Within-bout continuous correlation, circular-shift surrogates, lagged CCF, and figure in N2."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from initial_edf_parsing.core.paths import (
    COUPLING_DATASET_DIR,
    COUPLING_FIG_DIR as FIGURES_DIR,
)

STAGE = 2
DEFAULT_BIN_SEC = 5
DEFAULT_MIN_BOUT_SEC = 60
DEFAULT_CCF_MIN_BOUT_SEC = 180
DEFAULT_MAX_LAG_SEC = 60
DEFAULT_N_SURROGATES = 200
DEFAULT_SEED = 42
MIN_SHIFT_SEC = 30
EEG_METRIC = "spindle_prob"
CARDIAC_METRICS = ["hr_bpm", "dHR_dt", "hrv_hf_1m", "hrv_hf_2_5m"]

if __name__ == "__main__" and "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def load_n2_bouts(bin_sec: int, min_bout_sec: int) -> pd.DataFrame:
    """Load N2 bins from timeseries_{bin_sec}s.csv and keep contiguous bouts >= min_bout_sec."""
    ts_path = COUPLING_DATASET_DIR / f"timeseries_{bin_sec}s.csv"
    df = pd.read_csv(ts_path)
    df = df.sort_values(["recording_id", "t_start_s"]).reset_index(drop=True)

    is_n2 = df["stage_code"] == STAGE
    bout_change = is_n2.ne(is_n2.shift(1)) | df["recording_id"].ne(df["recording_id"].shift(1))
    df["bout_id"] = bout_change.cumsum()

    n2 = df.loc[is_n2].copy()
    min_bins = max(int(np.ceil(min_bout_sec / bin_sec)), 1)
    bout_sizes = n2.groupby("bout_id")["bout_id"].transform("size")
    return n2.loc[bout_sizes >= min_bins].copy()


def _centered_spearman(bout_pairs: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, int, int]:
    """Compute Spearman rho on within-bout demeaned joint valid bins."""
    eeg_centered: list[np.ndarray] = []
    cardiac_centered: list[np.ndarray] = []
    n_bouts_used = 0

    for x_arr, y_arr in bout_pairs:
        valid = np.isfinite(x_arr) & np.isfinite(y_arr)
        if int(np.sum(valid)) < 6:
            continue
        xv = x_arr[valid]
        yv = y_arr[valid]
        # Demean within each bout to remove slow overnight drift and subject offsets.
        eeg_centered.append(xv - xv.mean())
        cardiac_centered.append(yv - yv.mean())
        n_bouts_used += 1

    if not eeg_centered:
        return np.nan, 0, 0

    x_all = np.concatenate(eeg_centered)
    y_all = np.concatenate(cardiac_centered)
    if x_all.size < 6:
        return np.nan, n_bouts_used, int(x_all.size)
    # Spearman rank correlation handles skewed HRV distributions without log transforms.
    return float(spearmanr(x_all, y_all).statistic), n_bouts_used, int(x_all.size)


def _random_bout_shift(length: int, min_shift_target: int, rng: np.random.Generator) -> int:
    """Draw a circular shift offset excluding small near-zero lags."""
    min_shift = max(1, min(min_shift_target, length // 4))
    hi_shift = length - min_shift
    if hi_shift >= min_shift:
        return int(rng.integers(min_shift, hi_shift + 1))
    return int(rng.integers(1, length))


def _circular_shift_null(
    bout_pairs: list[tuple[np.ndarray, np.ndarray]],
    obs_rho: float,
    bin_sec: int,
    n_surrogates: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Build autocorrelation-preserving null via within-bout circular shifts of the cardiac series."""
    if n_surrogates <= 0 or not np.isfinite(obs_rho) or not bout_pairs:
        return {
            "null_median": np.nan,
            "null_q025": np.nan,
            "null_q975": np.nan,
            "surr_p": np.nan,
            "rho_excess": np.nan,
        }

    min_shift_target = max(1, int(round(MIN_SHIFT_SEC / bin_sec)))
    null_rhos = np.full(n_surrogates, np.nan, dtype=float)

    for s_idx in range(n_surrogates):
        shifted_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for x_arr, y_arr in bout_pairs:
            if len(y_arr) < 6:
                continue
            shift = _random_bout_shift(len(y_arr), min_shift_target, rng)
            shifted_pairs.append((x_arr, np.roll(y_arr, shift)))
        null_rhos[s_idx] = _centered_spearman(shifted_pairs)[0]

    finite_null = null_rhos[np.isfinite(null_rhos)]
    if finite_null.size == 0:
        return {
            "null_median": np.nan,
            "null_q025": np.nan,
            "null_q975": np.nan,
            "surr_p": np.nan,
            "rho_excess": np.nan,
        }

    null_med = float(np.median(finite_null))
    surr_p = float((1 + np.sum(np.abs(finite_null) >= abs(obs_rho))) / (finite_null.size + 1))
    return {
        "null_median": null_med,
        "null_q025": float(np.percentile(finite_null, 2.5)),
        "null_q975": float(np.percentile(finite_null, 97.5)),
        "surr_p": surr_p,
        "rho_excess": float(obs_rho - null_med),
    }


def compute_zero_lag_correlations(
    n2_bouts: pd.DataFrame,
    bin_sec: int,
    eeg_col: str = EEG_METRIC,
    cardiac_cols: list[str] = CARDIAC_METRICS,
    n_surrogates: int = DEFAULT_N_SURROGATES,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute within-bout demeaned Spearman rho and circular-shift null per recording."""
    required = {"subject_id", "recording_id", "bout_id", eeg_col, *cardiac_cols}
    missing = required.difference(n2_bouts.columns)
    if missing:
        raise KeyError(f"Missing required N2 columns: {', '.join(sorted(missing))}")

    rng = np.random.default_rng(seed)
    per_rec_rows: list[dict[str, object]] = []
    for (subject_id, recording_id), rec_df in n2_bouts.groupby(
        ["subject_id", "recording_id"], sort=True
    ):
        row: dict[str, object] = {
            "subject_id": subject_id,
            "recording_id": recording_id,
            "n_bouts": int(rec_df["bout_id"].nunique()),
            "n_n2_bins": len(rec_df),
        }

        bouts_list = [bout for _, bout in rec_df.groupby("bout_id", sort=False)]
        for c_col in cardiac_cols:
            bout_pairs = [
                (
                    bout[eeg_col].to_numpy(dtype=float),
                    bout[c_col].to_numpy(dtype=float),
                )
                for bout in bouts_list
            ]
            obs_rho, n_bouts_used, n_bins_used = _centered_spearman(bout_pairs)
            surr = _circular_shift_null(bout_pairs, obs_rho, bin_sec, n_surrogates, rng)

            row[f"{c_col}__n_bouts"] = n_bouts_used
            row[f"{c_col}__n_bins"] = n_bins_used
            row[f"{c_col}__rho"] = obs_rho
            row[f"{c_col}__null_median"] = surr["null_median"]
            row[f"{c_col}__null_q025"] = surr["null_q025"]
            row[f"{c_col}__null_q975"] = surr["null_q975"]
            row[f"{c_col}__rho_excess"] = surr["rho_excess"]
            row[f"{c_col}__surr_p"] = surr["surr_p"]

        per_rec_rows.append(row)

    per_rec = pd.DataFrame(per_rec_rows)

    summary_rows: list[dict[str, object]] = []
    for c_col in cardiac_cols:
        rhos = per_rec[f"{c_col}__rho"].dropna().to_numpy(dtype=float)
        excess = per_rec[f"{c_col}__rho_excess"].dropna().to_numpy(dtype=float)
        null_meds = per_rec[f"{c_col}__null_median"].dropna().to_numpy(dtype=float)
        surr_ps = per_rec[f"{c_col}__surr_p"].dropna().to_numpy(dtype=float)

        n_rec = int(rhos.size)
        if n_rec >= 2 and np.any(rhos != 0):
            stat, p_val = wilcoxon(rhos)
        else:
            stat, p_val = np.nan, np.nan

        if excess.size >= 2 and np.any(excess != 0):
            _, p_excess = wilcoxon(excess)
        else:
            p_excess = np.nan

        summary_rows.append(
            {
                "eeg_metric": eeg_col,
                "cardiac_metric": c_col,
                "n_recordings": n_rec,
                "median_rho": float(np.median(rhos)) if n_rec else np.nan,
                "iqr_rho": float(np.percentile(rhos, 75) - np.percentile(rhos, 25))
                if n_rec
                else np.nan,
                "median_null_rho": float(np.median(null_meds)) if null_meds.size else np.nan,
                "median_rho_excess": float(np.median(excess)) if excess.size else np.nan,
                "n_positive": int(np.sum(rhos > 0)),
                "n_negative": int(np.sum(rhos < 0)),
                "n_sig_surr_p05": int(np.sum(surr_ps < 0.05)),
                "wilcoxon_stat": float(stat) if np.isfinite(stat) else np.nan,
                "wilcoxon_p_across_recordings_exploratory": float(p_val)
                if np.isfinite(p_val)
                else np.nan,
                "wilcoxon_p_excess_exploratory": float(p_excess)
                if np.isfinite(p_excess)
                else np.nan,
            }
        )

    return per_rec, pd.DataFrame(summary_rows)


def _detrend_and_zscore(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Linearly detrend and z-score finite entries; zero-fill NaNs alongside a boolean mask."""
    valid = np.isfinite(arr)
    if int(np.sum(valid)) < 12:
        return None
    t_idx = np.flatnonzero(valid).astype(float)
    vals = arr[valid].astype(float)
    slope, intercept = np.polyfit(t_idx, vals, 1)
    resid = vals - (slope * t_idx + intercept)
    sd = float(np.std(resid))
    if sd <= 1e-9:
        return None
    out = np.zeros(len(arr), dtype=float)
    out[valid] = resid / sd
    return out, valid


def _ccf_curve_for_bouts(
    prepared_bouts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    lags: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Compute pooled normalized cross-correlation r(lag) = corr(EEG(t), Cardiac(t + lag))."""
    num = np.zeros(len(lags), dtype=float)
    ss_x = np.zeros(len(lags), dtype=float)
    ss_y = np.zeros(len(lags), dtype=float)
    n_pairs = np.zeros(len(lags), dtype=int)

    for x, mx, y, my in prepared_bouts:
        n_len = len(x)
        for li, lag in enumerate(lags):
            if lag >= 0:
                if lag >= n_len:
                    continue
                xa, ma = x[: n_len - lag], mx[: n_len - lag]
                yb, mb = y[lag:], my[lag:]
            else:
                if -lag >= n_len:
                    continue
                xa, ma = x[-lag:], mx[-lag:]
                yb, mb = y[: n_len + lag], my[: n_len + lag]
            joint = ma & mb
            cnt = int(np.sum(joint))
            if cnt < 10:
                continue
            xv = xa[joint]
            yv = yb[joint]
            num[li] += float(np.dot(xv, yv))
            ss_x[li] += float(np.dot(xv, xv))
            ss_y[li] += float(np.dot(yv, yv))
            n_pairs[li] += cnt

    denom = np.sqrt(ss_x * ss_y)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where((denom > 1e-12) & (n_pairs >= 20), num / denom, np.nan)
    return r, int(np.median(n_pairs)) if np.any(n_pairs > 0) else 0


def compute_lagged_ccf(
    n2_bouts: pd.DataFrame,
    bin_sec: int,
    max_lag_sec: int = DEFAULT_MAX_LAG_SEC,
    min_bout_sec: int = DEFAULT_CCF_MIN_BOUT_SEC,
    eeg_col: str = EEG_METRIC,
    cardiac_cols: list[str] = CARDIAC_METRICS,
    n_surrogates: int = DEFAULT_N_SURROGATES,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute lagged CCF curves (lag > 0: EEG leads cardiac) and surrogate peak summaries."""
    min_bins = max(int(np.ceil(min_bout_sec / bin_sec)), 1)
    bout_sizes = n2_bouts.groupby("bout_id")["bout_id"].transform("size")
    long_bouts = n2_bouts.loc[bout_sizes >= min_bins].copy()
    if long_bouts.empty:
        raise ValueError(f"No N2 bouts >= {min_bout_sec} s available for lagged CCF.")

    max_lag_bins = max(1, int(round(max_lag_sec / bin_sec)))
    lags = np.arange(-max_lag_bins, max_lag_bins + 1, dtype=int)
    lag_secs = lags * bin_sec
    min_shift_target = max(1, int(round(MIN_SHIFT_SEC / bin_sec)))
    rng = np.random.default_rng(seed + 1)

    curve_rows: list[dict[str, object]] = []
    peak_rows: list[dict[str, object]] = []

    for (subject_id, recording_id), rec_df in long_bouts.groupby(
        ["subject_id", "recording_id"], sort=True
    ):
        bouts_list = [bout for _, bout in rec_df.groupby("bout_id", sort=False)]
        for c_col in cardiac_cols:
            prepared: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            for bout in bouts_list:
                px = _detrend_and_zscore(bout[eeg_col].to_numpy(dtype=float))
                py = _detrend_and_zscore(bout[c_col].to_numpy(dtype=float))
                if px is not None and py is not None:
                    prepared.append((px[0], px[1], py[0], py[1]))

            if not prepared:
                continue

            obs_r, med_pairs = _ccf_curve_for_bouts(prepared, lags)
            null_curves = np.full((n_surrogates, len(lags)), np.nan, dtype=float)
            for s_idx in range(n_surrogates):
                shifted = []
                for x, mx, y, my in prepared:
                    shift = _random_bout_shift(len(y), min_shift_target, rng)
                    shifted.append((x, mx, np.roll(y, shift), np.roll(my, shift)))
                null_curves[s_idx] = _ccf_curve_for_bouts(shifted, lags)[0]

            null_med = np.nanmedian(null_curves, axis=0)
            null_q025 = np.nanpercentile(null_curves, 2.5, axis=0)
            null_q975 = np.nanpercentile(null_curves, 97.5, axis=0)
            excess = obs_r - null_med

            for li, lag_s in enumerate(lag_secs):
                curve_rows.append(
                    {
                        "subject_id": subject_id,
                        "recording_id": recording_id,
                        "eeg_metric": eeg_col,
                        "cardiac_metric": c_col,
                        "lag_s": int(lag_s),
                        "n_bouts": len(prepared),
                        "median_n_pairs": med_pairs,
                        "r": float(obs_r[li]) if np.isfinite(obs_r[li]) else np.nan,
                        "null_median": float(null_med[li]) if np.isfinite(null_med[li]) else np.nan,
                        "null_q025": float(null_q025[li]) if np.isfinite(null_q025[li]) else np.nan,
                        "null_q975": float(null_q975[li]) if np.isfinite(null_q975[li]) else np.nan,
                        "r_excess": float(excess[li]) if np.isfinite(excess[li]) else np.nan,
                    }
                )

            if np.any(np.isfinite(excess)):
                i_peak = int(np.nanargmax(np.abs(excess)))
                peak_lag = int(lag_secs[i_peak])
                peak_r = float(obs_r[i_peak])
                peak_excess = float(excess[i_peak])
                # Empirical p-value at the recording's peak excess lag across all lags (max-stat).
                max_null_abs = np.nanmax(np.abs(null_curves - null_med), axis=1)
                surr_max_p = float(
                    (1 + np.sum(max_null_abs >= abs(peak_excess))) / (len(max_null_abs) + 1)
                )
            else:
                peak_lag, peak_r, peak_excess, surr_max_p = np.nan, np.nan, np.nan, np.nan

            i_zero = int(max_lag_bins)
            peak_rows.append(
                {
                    "subject_id": subject_id,
                    "recording_id": recording_id,
                    "eeg_metric": eeg_col,
                    "cardiac_metric": c_col,
                    "n_bouts": len(prepared),
                    "peak_lag_s": peak_lag,
                    "peak_r": peak_r,
                    "peak_r_excess": peak_excess,
                    "r_at_0s": float(obs_r[i_zero]) if np.isfinite(obs_r[i_zero]) else np.nan,
                    "surr_maxstat_p": surr_max_p,
                }
            )

    curves_df = pd.DataFrame(curve_rows)
    peaks_df = pd.DataFrame(peak_rows)

    summary_rows: list[dict[str, object]] = []
    for c_col in cardiac_cols:
        sub_c = curves_df[curves_df["cardiac_metric"] == c_col]
        sub_p = peaks_df[peaks_df["cardiac_metric"] == c_col]
        if sub_c.empty:
            continue

        med_curve = sub_c.groupby("lag_s")["r"].median()
        med_excess_curve = sub_c.groupby("lag_s")["r_excess"].median()
        best_lag = int(med_excess_curve.abs().idxmax())
        summary_rows.append(
            {
                "eeg_metric": eeg_col,
                "cardiac_metric": c_col,
                "n_recordings": int(sub_p["recording_id"].nunique()),
                "group_peak_lag_s": best_lag,
                "group_med_r_at_peak": float(med_curve.loc[best_lag]),
                "group_med_r_at_0s": float(med_curve.loc[0]),
                "rec_peak_lag_med_s": float(sub_p["peak_lag_s"].median()),
                "rec_peak_lag_iqr_s": float(
                    sub_p["peak_lag_s"].quantile(0.75) - sub_p["peak_lag_s"].quantile(0.25)
                ),
                "n_sig_maxstat_p05": int((sub_p["surr_maxstat_p"] < 0.05).sum()),
            }
        )

    return curves_df, pd.DataFrame(summary_rows)


def plot_ccf_curves(
    ccf_curves: pd.DataFrame,
    ccf_summary: pd.DataFrame,
    zero_summary: pd.DataFrame,
    cardiac_cols: list[str],
    output_path: Path,
    bin_sec: int,
    show: bool = False,
) -> Path:
    """Plot 2x2 lagged CCF curves (subject medians + individual nights + 95% null band)."""
    subjects = sorted(ccf_curves["subject_id"].dropna().astype(str).unique())
    base_palette = ["#1f77b4", "#d95f02", "#2ca02c", "#9467bd"]
    subject_colors = {s: base_palette[i % len(base_palette)] for i, s in enumerate(subjects)}

    ccf_sum_map = ccf_summary.set_index("cardiac_metric").to_dict(orient="index")
    zero_sum_map = zero_summary.set_index("cardiac_metric").to_dict(orient="index")

    # Compute shared symmetric-style y-limits from subject medians & null bands for cross-panel comparison.
    y_abs_max = float(
        np.nanmax(
            np.abs(
                np.concatenate(
                    [
                        ccf_curves["r"].to_numpy(dtype=float),
                        ccf_curves["null_q025"].to_numpy(dtype=float),
                        ccf_curves["null_q975"].to_numpy(dtype=float),
                    ]
                )
            )
        )
    )
    y_lim = max(0.22, min(0.45, 1.12 * y_abs_max))

    ncols = 2
    nrows = int(np.ceil(len(cardiac_cols) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(12.2, 4.1 * nrows), sharex=True, sharey=True, squeeze=False
    )

    for idx, (ax, c_col) in enumerate(zip(axes.flat, cardiac_cols)):
        sub = ccf_curves[ccf_curves["cardiac_metric"] == c_col].copy()
        if sub.empty:
            ax.axis("off")
            continue

        # Median 95% circular-shift surrogate interval across recordings.
        null_band = sub.groupby("lag_s")[["null_q025", "null_q975"]].median().sort_index()
        lags = null_band.index.to_numpy(dtype=float)
        ax.fill_between(
            lags,
            null_band["null_q025"].to_numpy(dtype=float),
            null_band["null_q975"].to_numpy(dtype=float),
            color="0.82",
            alpha=0.7,
            zorder=1,
        )
        ax.axhline(0.0, color="0.65", linewidth=0.9, zorder=1)
        ax.axvline(0.0, color="0.35", linestyle="--", linewidth=1.0, zorder=2)

        # Faint individual recording curves behind bold subject-median curves.
        for subj in subjects:
            color = subject_colors[subj]
            subj_df = sub[sub["subject_id"] == subj]
            for _, rec_df in subj_df.groupby("recording_id", sort=False):
                rec_sorted = rec_df.sort_values("lag_s")
                ax.plot(
                    rec_sorted["lag_s"],
                    rec_sorted["r"],
                    color=color,
                    alpha=0.18,
                    linewidth=0.85,
                    zorder=2,
                )
            med_subj = subj_df.groupby("lag_s")["r"].median().sort_index()
            ax.plot(
                med_subj.index.to_numpy(dtype=float),
                med_subj.to_numpy(dtype=float),
                color=color,
                linewidth=2.3,
                zorder=4,
            )

        # Overall 14-recording median curve + peak marker.
        med_all = sub.groupby("lag_s")["r"].median().sort_index()
        ax.plot(
            med_all.index.to_numpy(dtype=float),
            med_all.to_numpy(dtype=float),
            color="0.15",
            linewidth=1.5,
            linestyle=":",
            zorder=5,
        )

        cs = ccf_sum_map.get(c_col, {})
        zs = zero_sum_map.get(c_col, {})
        peak_lag = int(cs.get("group_peak_lag_s", 0))
        peak_r = float(cs.get("group_med_r_at_peak", np.nan))
        n_sig = int(cs.get("n_sig_maxstat_p05", 0))
        n_rec = int(cs.get("n_recordings", 0))
        zero_rho = float(zs.get("median_rho", np.nan))

        if np.isfinite(peak_r):
            ax.scatter([peak_lag], [peak_r], color="0.15", marker="D", s=44, zorder=6)
            va = "bottom" if peak_r >= 0 else "top"
            y_off = 0.018 if peak_r >= 0 else -0.018
            ha = "right" if peak_lag > 35 else ("left" if peak_lag < -35 else "center")
            ax.text(
                peak_lag,
                peak_r + y_off,
                f"{peak_lag:+d} s ({peak_r:+.3f})",
                fontsize=8.3,
                fontweight="bold",
                color="0.15",
                ha=ha,
                va=va,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4, "alpha": 0.85},
                zorder=7,
            )

        ax.set_title(
            f"{c_col}  |  peak: {peak_lag:+d} s (r={peak_r:+.3f})  ·  0 s ρ={zero_rho:+.3f}  ·  sig: {n_sig}/{n_rec}",
            loc="left",
            fontsize=9.5,
            pad=7,
        )
        ax.set_xlim(float(lags.min()), float(lags.max()))
        ax.set_xticks(np.arange(-60, 61, 15))
        ax.set_ylim(-y_lim, y_lim)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.22)

        if idx % ncols == 0:
            ax.set_ylabel("Cross-correlation r(τ)")
        if idx // ncols == nrows - 1:
            ax.set_xlabel("Lag τ (s):  ← Cardiac leads   |   spindle_prob leads →")

    for ax in axes.flat[len(cardiac_cols) :]:
        ax.set_visible(False)

    legend_handles = [
        Line2D(
            [0], [0], color=subject_colors[s], linewidth=2.3, label=f"{s} median (thin = nights)"
        )
        for s in subjects
    ] + [
        Line2D(
            [0],
            [0],
            color="0.15",
            linewidth=1.5,
            linestyle=":",
            marker="D",
            markersize=5.5,
            label="All 14 median & peak",
        ),
        Patch(facecolor="0.82", alpha=0.7, label="95% circular-shift null"),
        Line2D([0], [0], color="0.35", linestyle="--", linewidth=1.0, label="Lag 0 s"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=min(len(legend_handles), 5),
        frameon=True,
        fontsize=8.6,
    )
    fig.suptitle(
        f"N2 continuous coupling: spindle_prob × cardiac cross-correlation ({bin_sec} s bins, bouts ≥ 180 s)",
        fontsize=12.2,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.004,
        "Positive lag τ > 0: spindle_prob leads cardiac by τ s. Zero-lag ρ from within-bout Spearman (bouts ≥ 60 s); sig = recordings with max-stat surrogate p < 0.05.",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color="0.4",
    )
    fig.tight_layout(rect=(0, 0.065, 1, 0.94))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-sec", type=int, choices=(5, 10), default=DEFAULT_BIN_SEC)
    parser.add_argument("--min-bout-sec", type=int, default=DEFAULT_MIN_BOUT_SEC)
    parser.add_argument("--ccf-min-bout-sec", type=int, default=DEFAULT_CCF_MIN_BOUT_SEC)
    parser.add_argument("--max-lag-sec", type=int, default=DEFAULT_MAX_LAG_SEC)
    parser.add_argument("--n-surrogates", type=int, default=DEFAULT_N_SURROGATES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--show", action="store_true", help="Display the plot after saving it.")
    args = parser.parse_args()

    n2_bouts = load_n2_bouts(args.bin_sec, args.min_bout_sec)
    if n2_bouts.empty:
        raise ValueError("No contiguous N2 bouts met the minimum length criterion.")

    per_rec, summary = compute_zero_lag_correlations(
        n2_bouts,
        bin_sec=args.bin_sec,
        n_surrogates=args.n_surrogates,
        seed=args.seed,
    )
    ccf_curves, ccf_summary = compute_lagged_ccf(
        n2_bouts,
        bin_sec=args.bin_sec,
        max_lag_sec=args.max_lag_sec,
        min_bout_sec=args.ccf_min_bout_sec,
        n_surrogates=args.n_surrogates,
        seed=args.seed,
    )

    per_rec_path = (
        COUPLING_DATASET_DIR / f"n2_continuous_zero_lag_{args.bin_sec}s_per_recording.csv"
    )
    summary_path = COUPLING_DATASET_DIR / f"n2_continuous_zero_lag_{args.bin_sec}s_summary.csv"
    ccf_curves_path = COUPLING_DATASET_DIR / f"n2_continuous_ccf_{args.bin_sec}s_curves.csv"
    ccf_summary_path = COUPLING_DATASET_DIR / f"n2_continuous_ccf_{args.bin_sec}s_summary.csv"
    plot_path = FIGURES_DIR / f"n2_continuous_ccf_{args.bin_sec}s.png"

    per_rec_path.parent.mkdir(parents=True, exist_ok=True)
    per_rec.to_csv(per_rec_path, index=False)
    summary.to_csv(summary_path, index=False)
    ccf_curves.to_csv(ccf_curves_path, index=False)
    ccf_summary.to_csv(ccf_summary_path, index=False)
    plot_ccf_curves(
        ccf_curves,
        ccf_summary,
        summary,
        CARDIAC_METRICS,
        plot_path,
        args.bin_sec,
        show=args.show,
    )

    print(f"Zero-lag summary ({summary_path}):")
    print(summary.to_string(index=False))
    print(f"\nLagged CCF summary ({ccf_summary_path}):")
    print(ccf_summary.to_string(index=False))
    print(f"\nCCF figure: {plot_path}")


if __name__ == "__main__":
    main()
