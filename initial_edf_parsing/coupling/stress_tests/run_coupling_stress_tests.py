"""Reproducible stress tests auditing N2 spindle/sigma–ECG coupling against confounds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from initial_edf_parsing.core.reading_working import PROJECT_ROOT as CORE_ROOT

COUPLING_DATASET_DIR = CORE_ROOT / "outputs" / "coupling_dataset"
YASA_CSV_DIR = CORE_ROOT / "outputs" / "spindles_csv" / "yasa"
FIGURES_DIR = CORE_ROOT / "outputs" / "figures" / "coupling" / "stress_tests"
REPORTS_DIR = CORE_ROOT / "outputs" / "reports" / "coupling_stress_tests"

STAGE = 2
MAX_LAG_SEC = 60
BIN_SEC = 5
DETREND_MA_BINS = 25   # 125 s centered moving average on 5 s grid
MIN_BOUT_BINS = 24     # >= 120 s contiguous N2 bouts
TRIM_EDGE_BINS = 12    # 60 s trimmed from start and end of each N2 bout
SURGE_THRESH_BPM = 3.0 # |ΔHR| > 3 bpm excluded in calm-N2 filter
MIN_SHIFT_BINS = 6     # >= 30 s circular shift
DEFAULT_N_SURROGATES = 200
DEFAULT_SEED = 42

if __name__ == "__main__" and "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# =============================================================================
# Test 1: Detector & Frequency Specificity (Rules Out Alpha / Arousal Leakage)
# =============================================================================
def run_test1_spindle_specificity(ts1: pd.DataFrame) -> pd.DataFrame:
    """Compare infraslow (~50 s) phase locking across spindle detectors, frequencies, and N2 background."""
    sp = pd.read_csv(
        COUPLING_DATASET_DIR / "spindles.csv",
        usecols=["subject_id", "recording_id", "channel", "stage_code", "peak_s", "freq_hz"],
    )
    sp_c3 = sp[(sp["channel"] == "C3") & (sp["stage_code"] == STAGE)].copy()
    sp_c3["t_start_s"] = np.rint(sp_c3["peak_s"]).astype(int)
    sp_c3 = sp_c3.merge(
        ts1[["recording_id", "t_start_s", "infraslow_phase_rad"]],
        on=["recording_id", "t_start_s"],
        how="left",
    )

    # Load strict default YASA (1-30 Hz broadband, which rejects broadband micro-arousals).
    yasa_parts: list[pd.DataFrame] = []
    for rec_id in sorted(ts1["recording_id"].unique()):
        ydf = pd.read_csv(YASA_CSV_DIR / f"{rec_id}.csv")
        ydf = ydf[ydf["sleep_stage"] == "N2"].copy()
        ydf["subject_id"] = rec_id.split("_")[0]
        ydf["recording_id"] = rec_id
        ydf["t_start_s"] = np.rint(0.5 * (ydf["start_s"] + ydf["end_s"])).astype(int)
        yasa_parts.append(ydf[["subject_id", "recording_id", "t_start_s", "frequency_Hz", "n_channels"]])

    yasa_all = pd.concat(yasa_parts, ignore_index=True).merge(
        ts1[["recording_id", "t_start_s", "infraslow_phase_rad"]],
        on=["recording_id", "t_start_s"],
        how="left",
    )

    n2_bg = ts1[ts1["stage_code"] == STAGE].dropna(subset=["infraslow_phase_rad"])

    subsets: list[tuple[str, pd.DataFrame]] = [
        ("N2 background (all 1 s)", n2_bg),
        ("Coupling YASA 4–30 Hz: All", sp_c3),
        ("Coupling YASA 4–30 Hz: Slow (<13 Hz)", sp_c3[sp_c3["freq_hz"] < 13.0]),
        ("Coupling YASA 4–30 Hz: Fast (≥13 Hz)", sp_c3[sp_c3["freq_hz"] >= 13.0]),
        ("Strict YASA 1–30 Hz: All", yasa_all),
        ("Strict YASA 1–30 Hz: Global (≥5 ch)", yasa_all[yasa_all["n_channels"] >= 5]),
        ("Strict YASA 1–30 Hz: Fast (≥13 Hz)", yasa_all[yasa_all["frequency_Hz"] >= 13.0]),
    ]

    summary_rows: list[dict[str, object]] = []
    for label, df_sub in subsets:
        rec_stats: list[dict[str, object]] = []
        for (subj, rec_id), g in df_sub.dropna(subset=["infraslow_phase_rad"]).groupby(
            ["subject_id", "recording_id"], sort=True
        ):
            ang = g["infraslow_phase_rad"].to_numpy(dtype=float)
            if ang.size == 0:
                continue
            z = np.mean(np.exp(1j * ang))
            r_val = float(np.abs(z))
            deg = float(np.degrees(np.angle(z)))
            ray_p = float(np.exp(-ang.size * (r_val ** 2)))
            rec_stats.append(
                {
                    "subject_id": subj,
                    "recording_id": rec_id,
                    "n_events": int(ang.size),
                    "R": r_val,
                    "pref_deg": deg,
                    "rayleigh_p": ray_p,
                }
            )
        rdf = pd.DataFrame(rec_stats)
        z_nights = np.mean(np.exp(1j * np.radians(rdf["pref_deg"].to_numpy(dtype=float))))
        bb8_r = float(rdf[rdf["subject_id"] == "BB0008"]["R"].median())
        bb9_r = float(rdf[rdf["subject_id"] == "BB0009"]["R"].median())
        summary_rows.append(
            {
                "subset": label,
                "total_events": int(rdf["n_events"].sum()),
                "median_R": float(rdf["R"].median()),
                "q25_R": float(rdf["R"].quantile(0.25)),
                "q75_R": float(rdf["R"].quantile(0.75)),
                "bb0008_median_R": bb8_r,
                "bb0009_median_R": bb9_r,
                "preferred_deg": float(np.degrees(np.angle(z_nights))),
                "dir_consistency_R_nights": float(np.abs(z_nights)),
                "n_nights_rayleigh_p05": int((rdf["rayleigh_p"] < 0.05).sum()),
            }
        )

    return pd.DataFrame(summary_rows)


# =============================================================================
# Test 2 & Test 3: Bout-Boundary Trim, HR-Surge Exclusion & Placebo Calibration
# =============================================================================
def _prepare_bout_series(
    hr: np.ndarray,
    dhr: np.ndarray,
    sig: np.ndarray,
    condition: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Detrend 5 s bout arrays (125 s MA), apply stress-test mask, and z-score kept entries."""
    hr_tr = pd.Series(hr).rolling(DETREND_MA_BINS, center=True, min_periods=1).mean().to_numpy(dtype=float)
    dhr_tr = pd.Series(dhr).rolling(DETREND_MA_BINS, center=True, min_periods=1).mean().to_numpy(dtype=float)
    sig_tr = pd.Series(sig).rolling(DETREND_MA_BINS, center=True, min_periods=1).mean().to_numpy(dtype=float)

    hr_r = hr - hr_tr
    dhr_r = dhr - dhr_tr
    sig_r = sig - sig_tr

    keep = np.isfinite(hr_r) & np.isfinite(dhr_r) & np.isfinite(sig_r)
    if condition in ("trim_60s", "calm_no_surges"):
        if len(hr) <= 2 * TRIM_EDGE_BINS + 12:
            return None
        keep[:TRIM_EDGE_BINS] = False
        keep[-TRIM_EDGE_BINS:] = False
    if condition == "calm_no_surges":
        keep &= np.abs(hr_r) <= SURGE_THRESH_BPM

    if int(np.sum(keep)) < 12:
        return None

    def _z(arr: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
        v = arr[mask]
        v = v - float(np.mean(v))
        sd = float(np.std(v))
        if sd <= 1e-9:
            return None
        out = np.zeros(len(arr), dtype=float)
        out[mask] = v / sd
        return out

    zx, zy, zdy = _z(sig_r, keep), _z(hr_r, keep), _z(dhr_r, keep)
    if zx is None or zy is None or zdy is None:
        return None
    return zx, zy, zdy, keep


def _pooled_ccf(
    bouts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    lags: np.ndarray,
) -> np.ndarray:
    """Compute pooled normalized CCF r(lag) = corr(x(t), y(t + lag)) over kept boolean masks."""
    num = np.zeros(len(lags), dtype=float)
    ss_x = np.zeros(len(lags), dtype=float)
    ss_y = np.zeros(len(lags), dtype=float)
    n_pairs = np.zeros(len(lags), dtype=int)

    for x, y, m in bouts:
        n_len = len(x)
        for li, lag in enumerate(lags):
            if lag >= 0:
                if lag >= n_len:
                    continue
                xa, ma = x[: n_len - lag], m[: n_len - lag]
                yb, mb = y[lag:], m[lag:]
            else:
                if -lag >= n_len:
                    continue
                xa, ma = x[-lag:], m[-lag:]
                yb, mb = y[: n_len + lag], m[: n_len + lag]
            j = ma & mb
            cnt = int(np.sum(j))
            if cnt < 8:
                continue
            xv, yv = xa[j], yb[j]
            num[li] += float(np.dot(xv, yv))
            ss_x[li] += float(np.dot(xv, xv))
            ss_y[li] += float(np.dot(yv, yv))
            n_pairs[li] += cnt

    denom = np.sqrt(ss_x * ss_y)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((denom > 1e-12) & (n_pairs >= 16), num / denom, np.nan)


def _random_shift(length: int, rng: np.random.Generator) -> int:
    lo = max(1, min(MIN_SHIFT_BINS, length // 4))
    hi = length - lo
    return int(rng.integers(lo, hi + 1)) if hi >= lo else int(rng.integers(1, length))


def run_test2_and_test3_ccf_stress(
    n_surrogates: int = DEFAULT_N_SURROGATES,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run 5 s detrended CCF under 3 strictness filters + circular-shift placebo calibration."""
    ts5 = (
        pd.read_csv(
            COUPLING_DATASET_DIR / "timeseries_5s.csv",
            usecols=["subject_id", "recording_id", "t_start_s", "stage_code", "sigma_power_uv2", "hr_bpm", "dHR_dt"],
        )
        .sort_values(["recording_id", "t_start_s"])
        .reset_index(drop=True)
    )
    is_n2 = ts5["stage_code"] == STAGE
    ts5["bout_id"] = (
        is_n2.ne(is_n2.shift(1)) | ts5["recording_id"].ne(ts5["recording_id"].shift(1))
    ).cumsum()
    n2 = ts5.loc[is_n2].copy()
    n2 = n2[n2.groupby("bout_id")["bout_id"].transform("size") >= MIN_BOUT_BINS].copy()

    max_lag_bins = MAX_LAG_SEC // BIN_SEC
    lags = np.arange(-max_lag_bins, max_lag_bins + 1, dtype=int)
    lag_secs = lags * BIN_SEC
    zero_i = int(np.flatnonzero(lag_secs == 0)[0])
    p5_i = int(np.flatnonzero(lag_secs == 5)[0])

    conditions = [
        ("baseline", "All N2 bouts (≥2 min)"),
        ("trim_60s", "Trim ±60 s bout edges"),
        ("calm_no_surges", "Trim ±60 s & |ΔHR| ≤ 3 bpm"),
    ]

    rng = np.random.default_rng(seed)
    curve_rows: list[dict[str, object]] = []
    rec_rows: list[dict[str, object]] = []
    placebo_rows: list[dict[str, object]] = []

    for cond_key, cond_label in conditions:
        for (subj, rec_id), rdf in n2.groupby(["subject_id", "recording_id"], sort=True):
            hr_bouts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            dhr_bouts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            n_kept_bins = 0
            for _, b in rdf.groupby("bout_id", sort=False):
                prep = _prepare_bout_series(
                    b["hr_bpm"].to_numpy(dtype=float),
                    b["dHR_dt"].to_numpy(dtype=float),
                    b["sigma_power_uv2"].to_numpy(dtype=float),
                    condition=cond_key,
                )
                if prep is None:
                    continue
                zx, zy, zdy, m = prep
                hr_bouts.append((zx, zy, m))
                dhr_bouts.append((zx, zdy, m))
                n_kept_bins += int(np.sum(m))

            obs_hr = _pooled_ccf(hr_bouts, lags)
            obs_dhr = _pooled_ccf(dhr_bouts, lags)

            # Build 200 within-bout circular-shift surrogates for both HR and dHR/dt.
            null_hr = np.full((n_surrogates, len(lags)), np.nan, dtype=float)
            null_dhr = np.full((n_surrogates, len(lags)), np.nan, dtype=float)
            for s_idx in range(n_surrogates):
                sh_hr, sh_dhr = [], []
                for (zx, zy, m), (_, zdy, _) in zip(hr_bouts, dhr_bouts):
                    sh = _random_shift(len(zy), rng)
                    m_sh = np.roll(m, sh)
                    sh_hr.append((zx, np.roll(zy, sh), m & m_sh))
                    sh_dhr.append((zx, np.roll(zdy, sh), m & m_sh))
                null_hr[s_idx] = _pooled_ccf(sh_hr, lags)
                null_dhr[s_idx] = _pooled_ccf(sh_dhr, lags)

            # Omnibus max(|r|) surrogate p-values.
            max_null_hr = np.nanmax(np.abs(null_hr), axis=1)
            max_null_dhr = np.nanmax(np.abs(null_dhr), axis=1)
            p_hr = float((1 + np.sum(max_null_hr >= np.nanmax(np.abs(obs_hr)))) / (n_surrogates + 1))
            p_dhr = float((1 + np.sum(max_null_dhr >= np.nanmax(np.abs(obs_dhr)))) / (n_surrogates + 1))

            for card_name, obs_arr, null_mat in [("hr_bpm", obs_hr, null_hr), ("dHR_dt", obs_dhr, null_dhr)]:
                q025 = np.nanpercentile(null_mat, 2.5, axis=0)
                q975 = np.nanpercentile(null_mat, 97.5, axis=0)
                for li, ls in enumerate(lag_secs):
                    curve_rows.append(
                        {
                            "condition": cond_key,
                            "condition_label": cond_label,
                            "subject_id": subj,
                            "recording_id": rec_id,
                            "cardiac_metric": card_name,
                            "lag_s": int(ls),
                            "r": float(obs_arr[li]),
                            "null_q025": float(q025[li]),
                            "null_q975": float(q975[li]),
                        }
                    )

            rec_rows.append(
                {
                    "condition": cond_key,
                    "condition_label": cond_label,
                    "subject_id": subj,
                    "recording_id": rec_id,
                    "kept_n2_hours": round(n_kept_bins * BIN_SEC / 3600.0, 2),
                    "r_0s_hr": float(obs_hr[zero_i]),
                    "surr_p_hr": p_hr,
                    "r_p5s_dhr": float(obs_dhr[p5_i]),
                    "surr_p_dhr": p_dhr,
                }
            )

            # Test 3 (Placebo negative control on baseline): treat 1 random circular shift as a "fake recording"
            # and test it against the remaining surrogates to verify null calibration (~5% false positives).
            if cond_key == "baseline":
                fake_hr = null_hr[0]
                rest_max = np.nanmax(np.abs(null_hr[1:]), axis=1)
                fake_p = float((1 + np.sum(rest_max >= np.nanmax(np.abs(fake_hr)))) / len(null_hr))
                placebo_rows.append(
                    {
                        "subject_id": subj,
                        "recording_id": rec_id,
                        "real_r_0s_hr": float(obs_hr[zero_i]),
                        "real_surr_p": p_hr,
                        "placebo_r_0s_hr": float(fake_hr[zero_i]),
                        "placebo_surr_p": fake_p,
                    }
                )

    curves_df = pd.DataFrame(curve_rows)
    per_rec_df = pd.DataFrame(rec_rows)
    placebo_df = pd.DataFrame(placebo_rows)

    # Build compact condition-level summary (pooled + per subject BB0008 / BB0009).
    sum_rows: list[dict[str, object]] = []
    base_hr_med = float(per_rec_df[per_rec_df["condition"] == "baseline"]["r_0s_hr"].median())
    base_dhr_med = float(per_rec_df[per_rec_df["condition"] == "baseline"]["r_p5s_dhr"].median())
    for cond_key, cond_label in conditions:
        g = per_rec_df[per_rec_df["condition"] == cond_key]
        bb8 = g[g["subject_id"] == "BB0008"]
        bb9 = g[g["subject_id"] == "BB0009"]
        med_hr = float(g["r_0s_hr"].median())
        med_dhr = float(g["r_p5s_dhr"].median())
        sum_rows.append(
            {
                "condition": cond_key,
                "condition_label": cond_label,
                "total_kept_n2_hours": round(float(g["kept_n2_hours"].sum()), 2),
                "median_r_0s_hr": med_hr,
                "retained_hr_pct": round(100.0 * med_hr / base_hr_med, 1),
                "bb0008_r_0s_hr": float(bb8["r_0s_hr"].median()),
                "bb0009_r_0s_hr": float(bb9["r_0s_hr"].median()),
                "n_nights_hr_pos": int((g["r_0s_hr"] > 0).sum()),
                "n_nights_hr_p05": int((g["surr_p_hr"] < 0.05).sum()),
                "median_r_p5s_dhr": med_dhr,
                "retained_dhr_pct": round(100.0 * med_dhr / base_dhr_med, 1),
                "bb0008_r_p5s_dhr": float(bb8["r_p5s_dhr"].median()),
                "bb0009_r_p5s_dhr": float(bb9["r_p5s_dhr"].median()),
                "n_nights_dhr_neg": int((g["r_p5s_dhr"] < 0).sum()),
                "n_nights_dhr_p05": int((g["surr_p_dhr"] < 0.05).sum()),
            }
        )

    return curves_df, per_rec_df, pd.DataFrame(sum_rows), placebo_df


# =============================================================================
# Presentable 3-Panel Proof Figure
# =============================================================================
def plot_stress_test_proof(
    spec_df: pd.DataFrame,
    curves_df: pd.DataFrame,
    per_rec_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    placebo_df: pd.DataFrame,
    output_path: Path,
    show: bool = False,
) -> Path:
    """Plot 3-panel thesis proof figure auditing transitions, HR surges, subjects, and spindle specificity."""
    fig = plt.figure(figsize=(14.4, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 1.05, 1.25], wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # -------------------------------------------------------------------------
    # PANEL A: 5 s CCF across progressively stricter N2 filters
    # -------------------------------------------------------------------------
    c_base = "#d95f02"
    c_trim = "#1f77b4"
    c_calm = "#0f766e"
    style_map = [
        ("baseline", "All N2 bouts ≥2 m", c_base, "-", 2.3),
        ("trim_60s", "Trim ±60 s edges", c_trim, "--", 2.0),
        ("calm_no_surges", "Trim ±60 s & |ΔHR| ≤ 3 bpm", c_calm, "-", 2.2),
    ]

    # Plot 95% null band from calm condition (widest/most conservative null).
    null_sub = curves_df[
        (curves_df["condition"] == "calm_no_surges") & (curves_df["cardiac_metric"] == "hr_bpm")
    ]
    null_band = null_sub.groupby("lag_s")[["null_q025", "null_q975"]].median().sort_index()
    lags = null_band.index.to_numpy(dtype=float)

    ax_a.axhline(0.0, color="0.55", lw=0.9, zorder=1)
    ax_a.axvline(0.0, color="0.30", ls="--", lw=1.0, zorder=2)
    ax_a.fill_between(
        lags,
        null_band["null_q025"].to_numpy(dtype=float),
        null_band["null_q975"].to_numpy(dtype=float),
        color="0.83",
        alpha=0.65,
        lw=0.0,
        zorder=1,
    )

    a_handles: list[object] = []
    for cond_key, lbl, col, ls, lw in style_map:
        sub = curves_df[
            (curves_df["condition"] == cond_key) & (curves_df["cardiac_metric"] == "hr_bpm")
        ]
        med = sub.groupby("lag_s")["r"].median().sort_index()
        ax_a.plot(lags, med.to_numpy(dtype=float), color=col, ls=ls, lw=lw, zorder=4)
        a_handles.append(Line2D([0], [0], color=col, ls=ls, lw=lw, label=f"{lbl} ({med.loc[0]:+.2f})"))

    a_handles.append(Patch(facecolor="0.83", alpha=0.65, label="Single-night 95% null (calm N2)"))
    ax_a.legend(handles=a_handles, loc="upper left", fontsize=7.5, frameon=True)
    ax_a.set_xlim(-60, 60)
    ax_a.set_xticks(np.arange(-60, 61, 30))
    ax_a.set_ylim(-0.12, 0.30)
    ax_a.set_xlabel("Lag relative to sigma burst (s)")
    ax_a.set_ylabel("14-night median CCF r(τ)  [sigma × HR]", fontweight="bold")
    ax_a.set_title(
        "A. Bout-edge & HR-surge stress test\n(5 s detrended N2 sigma × HR)",
        loc="left",
        fontsize=9.8,
        fontweight="bold",
        pad=8,
    )
    ax_a.spines[["top", "right"]].set_visible(False)
    ax_a.grid(alpha=0.22)

    # -------------------------------------------------------------------------
    # PANEL B: Per-recording r(0 s) across conditions + Placebo control (by subject)
    # -------------------------------------------------------------------------
    subj_colors = {"BB0008": "#1f77b4", "BB0009": "#d95f02"}
    x_positions = [0, 1, 2, 3]
    x_labels = ["All N2\nbouts", "Trim\n±60 s", "Calm N2\n|ΔHR|≤3", "Placebo\n(shifted)"]

    ax_b.axhline(0.0, color="0.45", ls="--", lw=1.0, zorder=1)
    # Plot individual nights connected across the 3 real conditions, plus placebo dots at x=3.
    offsets = {"BB0008": -0.10, "BB0009": 0.10}
    for subj, col in subj_colors.items():
        s_rec = per_rec_df[per_rec_df["subject_id"] == subj]
        piv = s_rec.pivot(index="recording_id", columns="condition", values="r_0s_hr")[
            ["baseline", "trim_60s", "calm_no_surges"]
        ]
        for _, row in piv.iterrows():
            xs = [0 + offsets[subj], 1 + offsets[subj], 2 + offsets[subj]]
            ax_b.plot(xs, row.to_numpy(dtype=float), color=col, alpha=0.28, lw=1.0, zorder=2)
            ax_b.scatter(xs, row.to_numpy(dtype=float), color=col, s=26, alpha=0.82, edgecolors="white", lw=0.4, zorder=3)

        # Placebo dots at x=3
        p_vals = placebo_df[placebo_df["subject_id"] == subj]["placebo_r_0s_hr"].to_numpy(dtype=float)
        ax_b.scatter(
            np.full(len(p_vals), 3 + offsets[subj]),
            p_vals,
            color=col,
            marker="x",
            s=30,
            alpha=0.75,
            zorder=3,
        )

    # Group median markers (dark diamonds) across all 14 nights at each column.
    grp_meds = [
        float(per_rec_df[per_rec_df["condition"] == "baseline"]["r_0s_hr"].median()),
        float(per_rec_df[per_rec_df["condition"] == "trim_60s"]["r_0s_hr"].median()),
        float(per_rec_df[per_rec_df["condition"] == "calm_no_surges"]["r_0s_hr"].median()),
        float(placebo_df["placebo_r_0s_hr"].median()),
    ]
    ax_b.scatter(x_positions, grp_meds, color="0.12", marker="D", s=46, zorder=5)
    for x_p, m_v in zip(x_positions, grp_meds):
        ax_b.text(x_p, m_v + 0.017, f"{m_v:+.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="0.12")

    n_calm_pos = int((per_rec_df[per_rec_df["condition"] == "calm_no_surges"]["r_0s_hr"] > 0).sum())
    n_plac_sig = int((placebo_df["placebo_surr_p"] < 0.05).sum())
    b_handles = [
        Line2D([0], [0], marker="o", color=subj_colors["BB0008"], lw=1.2, markersize=5, label="BB0008 (7 nights)"),
        Line2D([0], [0], marker="o", color=subj_colors["BB0009"], lw=1.2, markersize=5, label="BB0009 (7 nights)"),
        Line2D([0], [0], marker="D", color="0.12", ls="None", markersize=5.5, label="14-night median"),
    ]
    ax_b.legend(handles=b_handles, loc="lower left", fontsize=7.6, frameon=True)
    ax_b.set_xticks(x_positions, x_labels, fontsize=8.4)
    ax_b.set_xlim(-0.45, 3.45)
    b_ymax = max(0.32, float(per_rec_df["r_0s_hr"].max()) + 0.03)
    ax_b.set_ylim(-0.12, b_ymax)
    ax_b.set_ylabel("Per-night zero-lag r(0 s)  [sigma × HR]", fontweight="bold")
    ax_b.set_title(
        f"B. Per-night replication & placebo check\n(Calm N2: {n_calm_pos}/14 > 0 · Placebo p<0.05: {n_plac_sig}/14)",
        loc="left",
        fontsize=9.8,
        fontweight="bold",
        pad=8,
    )
    ax_b.spines[["top", "right"]].set_visible(False)
    ax_b.grid(axis="y", alpha=0.22)

    # -------------------------------------------------------------------------
    # PANEL C: Detector & frequency specificity (Infraslow resultant vector R)
    # -------------------------------------------------------------------------
    y_idx = np.arange(len(spec_df))
    bg_r = float(spec_df.iloc[0]["median_R"])
    ax_c.axvline(bg_r, color="0.45", ls="--", lw=1.0, zorder=1)

    for i, row in spec_df.iterrows():
        is_bg = i == 0
        is_strict = "Strict" in str(row["subset"])
        col = "0.48" if is_bg else ("#0f766e" if is_strict else "#d95f02")
        ax_c.hlines(i, row["q25_R"], row["q75_R"], color=col, lw=2.6, alpha=0.75, zorder=3)
        ax_c.scatter([row["median_R"]], [i], color=col, s=56, edgecolors="white", lw=0.7, zorder=4)
        ax_c.text(
            float(row["q75_R"]) + 0.004,
            i,
            f"R={row['median_R']:.3f} ({row['preferred_deg']:+.0f}°)",
            va="center",
            ha="left",
            fontsize=7.8,
            fontweight="bold" if i == len(spec_df) - 1 else "normal",
            color=col,
        )

    short_labels = [
        "N2 background\n(null baseline)",
        "4–30 Hz: All",
        "4–30 Hz: Slow\n(<13 Hz)",
        "4–30 Hz: Fast\n(≥13 Hz)",
        "Strict 1–30 Hz:\nAll",
        "Strict 1–30 Hz:\nGlobal (≥5 ch)",
        "Strict 1–30 Hz:\nFast (≥13 Hz)",
    ]
    ax_c.set_yticks(y_idx, short_labels, fontsize=8.0)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0.0, 0.185)
    ax_c.set_xlabel("Infraslow (~50 s) phase locking R  (14-night med & IQR)")
    ax_c.set_title(
        "C. Spindle specificity (rules out alpha/arousals)\nStrict fast (≥13 Hz) spindles lock strongest",
        loc="left",
        fontsize=9.8,
        fontweight="bold",
        pad=8,
    )
    ax_c.spines[["top", "right"]].set_visible(False)
    ax_c.grid(axis="x", alpha=0.22)

    fig.suptitle(
        "Stress-test audit of N2 spindle–ECG coupling: bout edges, HR surges, placebo null & fast-spindle specificity",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.14)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-surrogates", type=int, default=DEFAULT_N_SURROGATES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    ts1 = pd.read_csv(
        COUPLING_DATASET_DIR / "timeseries_1s.csv",
        usecols=["subject_id", "recording_id", "t_start_s", "stage_code", "infraslow_phase_rad"],
    )

    spec_df = run_test1_spindle_specificity(ts1)
    curves_df, per_rec_df, summary_df, placebo_df = run_test2_and_test3_ccf_stress(
        n_surrogates=args.n_surrogates,
        seed=args.seed,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    spec_path = REPORTS_DIR / "test1_spindle_specificity.csv"
    rec_path = REPORTS_DIR / "test2_ccf_arousal_trim_per_recording.csv"
    sum_path = REPORTS_DIR / "test2_ccf_arousal_trim_summary.csv"
    plac_path = REPORTS_DIR / "test3_placebo_calibration.csv"
    fig_path = FIGURES_DIR / "stress_test_summary.png"

    spec_df.to_csv(spec_path, index=False)
    per_rec_df.to_csv(rec_path, index=False)
    summary_df.to_csv(sum_path, index=False)
    placebo_df.to_csv(plac_path, index=False)

    plot_stress_test_proof(
        spec_df=spec_df,
        curves_df=curves_df,
        per_rec_df=per_rec_df,
        summary_df=summary_df,
        placebo_df=placebo_df,
        output_path=fig_path,
        show=args.show,
    )

    print("=== Test 1: Spindle & Frequency Specificity ===")
    print(spec_df[["subset", "total_events", "median_R", "bb0008_median_R", "bb0009_median_R", "preferred_deg", "dir_consistency_R_nights"]].to_string(index=False))
    print("\n=== Test 2: Bout-Edge Trim & HR-Surge Exclusion (5 s CCF) ===")
    print(summary_df[["condition_label", "total_kept_n2_hours", "median_r_0s_hr", "retained_hr_pct", "bb0008_r_0s_hr", "bb0009_r_0s_hr", "n_nights_hr_p05", "median_r_p5s_dhr", "retained_dhr_pct", "n_nights_dhr_p05"]].to_string(index=False))
    print("\n=== Test 3: Placebo Calibration ===")
    print(f"Real r(0s) median={placebo_df['real_r_0s_hr'].median():+.3f} ({(placebo_df['real_surr_p']<0.05).sum()}/14 p<0.05) | Placebo r(0s) median={placebo_df['placebo_r_0s_hr'].median():+.3f} ({(placebo_df['placebo_surr_p']<0.05).sum()}/14 p<0.05)")
    print(f"\nFigure saved: {fig_path}")


if __name__ == "__main__":
    main()
