"""Core ECG tachogram, HRV-segment alignment, and fast/slow spindle coupling."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import interp1d
from scipy.signal import butter, detrend, hilbert, sosfiltfilt, welch

_PKG_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_PKG_DIR / s) for s in ("core", "infraslow", "psd") if str(_PKG_DIR / s) not in sys.path]

from infraslow import contiguous_segments
from night_spectrum_evolution_csv import (
    BED_WAKE_CSV,
    ECG_HYP_CSV,
    SLOW_WAVES_CSV_DIR,
    SPINDLES_CSV_DIR,
    load_bed_wake_windows,
    load_spindle_df,
)
from plot_caption import ECG_FIG_DIR
from reading_working import HYPART_DIR, PROJECT_ROOT, edf_files, load_ecg, load_hypart, load_recording

STAGE_MAP = {5: "W", 0: "REM", 1: "N1", 2: "N2", 3: "N3", 4: "N4"}
ECG_HYP_34_CSV = PROJECT_ROOT / "outputs" / "ecg_csv" / "ecg_analysis_hypno_only_0b_kubios_like_34.csv"
AASM_STAGE_MAP = {5: "W", 1: "N1", 0: "REM", 2: "N2", 3: "SWS"}
AASM_STAGE_ORDER = ("W", "N1", "REM", "N2", "SWS")
NORM_METRICS = ("mean_hr_bpm", "sdnn_ms", "rmssd_ms", "poincare_sd2", "sd1_sd2", "log10_lf_hf", "sample_entropy")
OUT_FIG_DIR = ECG_FIG_DIR
SUBJECT_COLORS = {"BB0008": "#1f77b4", "BB0009": "#d62728"}
FAST_CUTOFF_HZ = 13.0
BAND_COLORS = {"fast": "#1f77b4", "slow": "#ff7f0e"}


def safe_zscore(s: pd.Series) -> pd.Series:
    """Returns sample z-scores, or NaN when fewer than 2 finite values or zero variance."""
    valid = s.dropna()
    sd = float(valid.std(ddof=1)) if len(valid) >= 2 else np.nan
    return (s - float(valid.mean())) / sd if np.isfinite(sd) and sd > 0 else pd.Series(np.nan, index=s.index)


def weighted_zscore(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Returns duration-weighted z-scores over finite positive-weight entries."""
    vals = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    out = np.full(len(vals), np.nan, dtype=np.float64)
    mask = np.isfinite(vals) & np.isfinite(w) & (w > 0)
    if np.sum(mask) < 2:
        return out
    mu = float(np.average(vals[mask], weights=w[mask]))
    var = float(np.average((vals[mask] - mu) ** 2, weights=w[mask]))
    sd = float(np.sqrt(var))
    if np.isfinite(sd) and sd > 0:
        out[mask] = (vals[mask] - mu) / sd
    return out


def load_per_night_hypno_ecg(
    ecg_csv_path: Path = ECG_HYP_34_CSV,
    filter_twave_double_count: bool = False,
) -> pd.DataFrame:
    """Loads 34-subject SWS-merged ECG/HRV segments and adds global, per-subject, and per-night z-scores."""
    df = pd.read_csv(ecg_csv_path)
    df = df[(df["usable_segment"] == 1) & (df["hypno"].isin(AASM_STAGE_MAP))].copy()
    df = df.replace([np.inf, -np.inf], np.nan)

    df["is_twave_suspect"] = (df["mean_hr_bpm"] > 95.0) & (df["rmssd_ms"] > 120.0)
    if filter_twave_double_count:
        df = df[~df["is_twave_suspect"]].copy()

    df["sd1_sd2"] = np.where(df["poincare_sd2"] > 0, df["poincare_sd1"] / df["poincare_sd2"], np.nan)
    df["log10_lf_hf"] = np.where(df["lf_hf_ratio"] > 0, np.log10(df["lf_hf_ratio"].to_numpy(float)), np.nan)
    df["log10_hf_power"] = np.where(df["hf_power"] > 0, np.log10(df["hf_power"].to_numpy(float)), np.nan)
    df["stage_label"] = df["hypno"].map(AASM_STAGE_MAP)
    df["nrem_depth"] = df["hypno"].map({5: 0, 1: 1, 2: 2, 3: 3})
    df = df.reset_index(drop=True)

    night_groups = df.groupby(["subject", "sp"]).groups
    lengths = df["length"].to_numpy(float)

    for col in NORM_METRICS:
        df[f"z_global_{col}"] = safe_zscore(df[col])
        df[f"z_subj_{col}"] = df.groupby("subject")[col].transform(safe_zscore)
        df[f"z_night_{col}"] = df.groupby(["subject", "sp"])[col].transform(safe_zscore)

        vals = df[col].to_numpy(float)
        zw = np.full(len(df), np.nan, dtype=np.float64)
        for idx in night_groups.values():
            zw[idx] = weighted_zscore(vals[idx], lengths[idx])
        df[f"z_night_w_{col}"] = zw

    # Same-night duration-weighted N2 reference baselines in physical units
    n2_groups = df[df["hypno"] == 2].groupby(["subject", "sp"]).groups
    for ref_col, out_col in (
        ("mean_hr_bpm", "night_n2_hr_bpm"),
        ("poincare_sd2", "night_n2_sd2_ms"),
        ("sd1_sd2", "night_n2_sd1_sd2"),
        ("log10_lf_hf", "night_n2_log10_lf_hf"),
    ):
        ref_vals = np.full(len(df), np.nan, dtype=np.float64)
        col_arr = df[ref_col].to_numpy(float)
        for night_key, n2_idx in n2_groups.items():
            v_n2, w_n2 = col_arr[n2_idx], lengths[n2_idx]
            m = np.isfinite(v_n2) & np.isfinite(w_n2) & (w_n2 > 0)
            if np.any(m):
                ref_vals[night_groups[night_key]] = float(np.average(v_n2[m], weights=w_n2[m]))
        df[out_col] = ref_vals

    df["delta_hr_from_n2_bpm"] = df["mean_hr_bpm"] - df["night_n2_hr_bpm"]
    df["delta_log10_lf_hf_from_n2"] = df["log10_lf_hf"] - df["night_n2_log10_lf_hf"]
    df["pct_sd1_sd2_from_n2"] = np.where(
        df["night_n2_sd1_sd2"] > 0,
        100.0 * (df["sd1_sd2"] - df["night_n2_sd1_sd2"]) / df["night_n2_sd1_sd2"],
        np.nan,
    )

    return df


def extract_clean_tachogram(
    rpeaks: np.ndarray, fs: float, n_samples: int, fs_grid: float = 4.0,
    rr_bounds: tuple[float, float] = (300.0, 2000.0), rel_dev_max: float = 0.30, max_gap_s: float = 5.0,
) -> dict:
    """Cleans R-R intervals and linearly interpolates instantaneous HR onto a uniform grid."""
    rpeaks = np.asarray(rpeaks, dtype=np.int64).ravel()
    n_grid = int(np.floor(n_samples / float(fs) * float(fs_grid)))
    t_grid = np.arange(n_grid, dtype=np.float64) / float(fs_grid)
    nan_grid = np.full(n_grid, np.nan, dtype=np.float64)
    empty = {"t_grid": t_grid, "ihr_bpm": nan_grid, "rr_ms": nan_grid.copy(),
             "valid_grid_mask": np.zeros(n_grid, dtype=bool), "good_fraction": 0.0}
    if len(rpeaks) < 3 or n_grid == 0:
        return empty

    rr_ms, t_beats = np.diff(rpeaks) / float(fs) * 1000.0, rpeaks[1:] / float(fs)
    plausible = np.isfinite(rr_ms) & (rr_ms >= rr_bounds[0]) & (rr_ms <= rr_bounds[1])
    if not np.any(plausible):
        return empty

    rr_plaus = np.where(plausible, rr_ms, np.nan)
    med = pd.Series(rr_plaus).rolling(15, center=True, min_periods=3).median().to_numpy(float)
    med = np.where(np.isfinite(med), med, float(np.nanmedian(rr_plaus)))
    good = plausible & np.isfinite(med) & (med > 0) & (np.abs(rr_ms - med) / med < rel_dev_max)
    t_good, rr_good = t_beats[good], rr_ms[good]
    if len(t_good) < 2:
        return empty

    ihr_grid = interp1d(t_good, 60000.0 / rr_good, kind="linear", bounds_error=False, fill_value=np.nan)(t_grid)
    rr_grid = interp1d(t_good, rr_good, kind="linear", bounds_error=False, fill_value=np.nan)(t_grid)
    mask = (t_grid >= t_good[0]) & (t_grid <= t_good[-1])
    for idx in np.where(np.diff(t_good) > max_gap_s)[0]:
        mask &= ~((t_grid > t_good[idx]) & (t_grid < t_good[idx + 1]))
    ihr_grid[~mask], rr_grid[~mask] = np.nan, np.nan
    return {"t_grid": t_grid, "ihr_bpm": ihr_grid, "rr_ms": rr_grid,
            "valid_grid_mask": mask, "good_fraction": float(np.mean(good))}


def align_ecg_segments_with_spindles(
    detector: str = "yasa", subjects: tuple[str, ...] = ("BB0008", "BB0009"), ecg_csv_path: Path = ECG_HYP_CSV,
) -> pd.DataFrame:
    """Aligns usable NeuroKit2 HRV segments with total, slow (<13 Hz), and fast (>=13 Hz) spindles."""
    df = pd.read_csv(ecg_csv_path)
    df = df[df["subject"].isin(subjects) & (df["usable_segment"] == 1)].copy().replace([np.inf, -np.inf], np.nan)
    windows = load_bed_wake_windows(BED_WAKE_CSV)
    df["seg_start_rel_s"] = df["period"].astype(float) * 1200.0 + df["start"].astype(float)
    df["seg_end_rel_s"] = df["seg_start_rel_s"] + df["length"].astype(float)
    df["stage_label"] = df["hypno"].map(STAGE_MAP).fillna("Unknown")

    for col in ("spindle_count", "slow_count", "fast_count"):
        df[col] = 0
    for col in ("spindle_density", "slow_density", "fast_density", "spindle_amp_uV", "spindle_freq_Hz"):
        df[col] = np.nan

    for (subj, sp), g in df.groupby(["subject", "sp"]):
        stem = f"{subj}_SP{int(sp)}"
        off_s, on_s = windows[stem]
        sp_df = load_spindle_df(SPINDLES_CSV_DIR / detector / f"{stem}.csv", off_s, on_s)
        mid = sp_df["mid_rel_s"].to_numpy(float) if not sp_df.empty else np.array([], float)
        freqs = sp_df["frequency_Hz"].to_numpy(float) if not sp_df.empty else np.array([], float)
        for idx, row in g.iterrows():
            m = (mid >= row["seg_start_rel_s"]) & (mid < row["seg_end_rel_s"])
            n_sp, n_sl = int(np.sum(m)), int(np.sum(m & (freqs < FAST_CUTOFF_HZ)))
            n_fa, dur_min = int(np.sum(m & (freqs >= FAST_CUTOFF_HZ))), float(row["length"]) / 60.0
            df.loc[idx, ["spindle_count", "slow_count", "fast_count"]] = [n_sp, n_sl, n_fa]
            if dur_min > 0:
                df.loc[idx, ["spindle_density", "slow_density", "fast_density"]] = [n_sp / dur_min, n_sl / dur_min, n_fa / dur_min]
            if n_sp > 0:
                df.loc[idx, ["spindle_amp_uV", "spindle_freq_Hz"]] = [
                    float(sp_df.loc[m, "amplitude_uV"].mean()), float(freqs[m].mean())]

    df["log10_hf_power"] = np.where(df["hf_power"] > 0, np.log10(df["hf_power"].to_numpy(float)), np.nan)
    for col in ("spindle_density", "slow_density", "fast_density", "mean_hr_bpm", "rmssd_ms", "hf_power", "lf_hf_ratio"):
        df[f"z_{col}"] = df.groupby(["subject", "hypno"])[col].transform(safe_zscore)
        df[f"z_night_{col}"] = df.groupby(["subject", "sp"])[col].transform(safe_zscore)
    return df.reset_index(drop=True)


def _cross_corr_lags(x: np.ndarray, y: np.ndarray, max_lag: int) -> np.ndarray:
    """Computes lag-wise Pearson correlation corr(x(t), y(t + lag)) for lag in [-max_lag, max_lag]."""
    out = np.full(2 * max_lag + 1, np.nan, dtype=np.float64)
    for i, lag in enumerate(range(-max_lag, max_lag + 1)):
        xs, ys = (x[: len(x) - lag], y[lag:]) if lag >= 0 else (x[-lag:], y[: len(x) + lag])
        sx, sy = np.std(xs), np.std(ys)
        if len(xs) >= 10 and sx > 0 and sy > 0:
            out[i] = float(np.mean((xs - np.mean(xs)) * (ys - np.mean(ys))) / (sx * sy))
    return out


def compute_micro_and_infraslow(
    detector: str = "yasa",
    trace_stem: str = "BB0008_SP6",
    trace_window_s: tuple[float, float] = (22572.0, 22892.0),
    fs_grid: float = 4.0,
    eeg_channel: str = "P3",
) -> dict:
    """Computes N2 vs. SWS HR infraslow PSD, P3 sigma-HR xcorr (0.006-0.04 Hz), RSA-filtered train-onset dHR, and trace."""
    max_lag = int(round(60.0 * fs_grid))
    nperseg = int(round(256.0 * fs_grid))
    noverlap = int(round(192.0 * fs_grid))
    sos_infra = butter(3, (0.006, 0.04), btype="bandpass", fs=fs_grid, output="sos")
    sos_de_rsa = butter(3, 0.12, btype="lowpass", fs=fs_grid, output="sos")

    n_pre, n_post = int(round(12.0 * fs_grid)), int(round(18.0 * fs_grid)) + 1
    t_rel_train = np.arange(-n_pre, n_post, dtype=np.float64) / fs_grid
    base_mask = (t_rel_train >= -10.0) & (t_rel_train <= -3.0)

    psd_hr_n2, psd_hr_sws = [], []
    xc_fast, xc_slow, xc_surr = [], [], []
    ep_fast_train: list[np.ndarray] = []
    f_psd: np.ndarray | None = None
    trace_bundle = None

    for edf_path in sorted(edf_files):
        stem = edf_path.stem
        sig_eeg, fs_raw, hyp, art, art_idx = load_recording(edf_path.name, eeg_channel)
        fs = float(fs_raw)
        ecg_d = load_ecg(edf_path.name)
        tach = extract_clean_tachogram(ecg_d["rpeaks"], fs, len(hyp), fs_grid=fs_grid)
        ihr, vmask = tach["ihr_bpm"], tach["valid_grid_mask"]
        step = int(round(fs / fs_grid))

        # 4s-smoothed fast (13-15.5 Hz) and slow (11-13 Hz) sigma power envelopes downsampled to 4 Hz
        sos_f = butter(4, (13.0, 15.5), btype="bandpass", fs=fs, output="sos")
        sos_s = butter(4, (11.0, 13.0), btype="bandpass", fs=fs, output="sos")
        roll_win = int(round(4.0 * fs))
        min_p = max(1, int(round(fs)))
        env_f = (
            pd.Series(np.abs(hilbert(sosfiltfilt(sos_f, sig_eeg))) ** 2)
            .rolling(roll_win, center=True, min_periods=min_p)
            .mean()
            .to_numpy(float)[::step][: len(ihr)]
        )
        env_s = (
            pd.Series(np.abs(hilbert(sosfiltfilt(sos_s, sig_eeg))) ** 2)
            .rolling(roll_win, center=True, min_periods=min_p)
            .mean()
            .to_numpy(float)[::step][: len(ihr)]
        )

        art_clean = art[:, art_idx] == 0
        clean_n2 = ((hyp == 2) & art_clean)[::step][: len(ihr)] & vmask
        clean_sws = (np.isin(hyp, [3, 4]) & art_clean)[::step][: len(ihr)] & vmask

        for s0, s1 in contiguous_segments(clean_n2, nperseg):
            hr_seg = detrend(ihr[s0:s1])
            f_p, p_hr = welch(hr_seg, fs=fs_grid, window="hann", nperseg=nperseg, noverlap=noverlap)
            f_psd = f_p
            psd_hr_n2.append(p_hr)

            f_db = detrend(10.0 * np.log10(np.maximum(env_f[s0:s1], 1e-4)))
            s_db = detrend(10.0 * np.log10(np.maximum(env_s[s0:s1], 1e-4)))
            f_inf = sosfiltfilt(sos_infra, f_db)
            s_inf = sosfiltfilt(sos_infra, s_db)
            hr_inf = sosfiltfilt(sos_infra, hr_seg)
            xc_fast.append(_cross_corr_lags(f_inf, hr_inf, max_lag))
            xc_slow.append(_cross_corr_lags(s_inf, hr_inf, max_lag))
            xc_surr.append(_cross_corr_lags(f_inf, hr_inf[::-1], max_lag))

        for s0, s1 in contiguous_segments(clean_sws, nperseg):
            f_p, p_hr = welch(detrend(ihr[s0:s1]), fs=fs_grid, window="hann", nperseg=nperseg, noverlap=noverlap)
            if f_psd is None:
                f_psd = f_p
            psd_hr_sws.append(p_hr)

        sp_n2 = pd.read_csv(SPINDLES_CSV_DIR / detector / f"{stem}.csv").query("sleep_stage == 'N2'").sort_values("start_s")
        ihr_fill = pd.Series(ihr).interpolate(limit=20).bfill().ffill().to_numpy(float)
        ihr_smooth = sosfiltfilt(sos_de_rsa, ihr_fill)
        fast_starts = sp_n2.loc[sp_n2["frequency_Hz"] >= FAST_CUTOFF_HZ, "start_s"].to_numpy(float)
        gaps_pre = np.diff(fast_starts, prepend=-999.0)
        for st_s, gp_s in zip(fast_starts, gaps_pre):
            c = int(round(st_s * fs_grid))
            if gp_s >= 10.0 and c >= n_pre and c + n_post <= len(ihr) and clean_n2[c - n_pre : c + n_post].all():
                seg = ihr_smooth[c - n_pre : c + n_post]
                ep_fast_train.append(seg - float(np.mean(seg[base_mask])))

        if stem == trace_stem:
            i0 = max(0, int(round(trace_window_s[0] * fs_grid)))
            i1 = min(len(ihr), int(round(trace_window_s[1] * fs_grid)))
            if i1 > i0:
                t0_s, t1_s = i0 / fs_grid, i1 / fs_grid
                t_s = np.arange(i1 - i0, dtype=float) / fs_grid
                ihr_tr = pd.Series(ihr[i0:i1]).interpolate().bfill().ffill().to_numpy(float)
                f_db_tr = 10.0 * np.log10(np.maximum(env_f[i0:i1], 1e-4))
                f_db_tr = f_db_tr - float(np.mean(f_db_tr))
                sigma_infra_tr = sosfiltfilt(
                    sos_infra, detrend(f_db_tr)
                )
                ihr_infra_tr = sosfiltfilt(sos_infra, detrend(ihr_tr))
                r_trace = float(
                    np.corrcoef(sigma_infra_tr, ihr_infra_tr)[0, 1]
                )
                sp_all = pd.read_csv(SPINDLES_CSV_DIR / detector / f"{stem}.csv")
                sp_win = sp_all[(sp_all["start_s"] >= t0_s) & (sp_all["end_s"] <= t1_s)]
                fast_spans = [
                    (float(s - t0_s), float(e - t0_s))
                    for s, e in zip(
                        sp_win.loc[sp_win["frequency_Hz"] >= FAST_CUTOFF_HZ, "start_s"],
                        sp_win.loc[sp_win["frequency_Hz"] >= FAST_CUTOFF_HZ, "end_s"],
                    )
                ]
                slow_spans = [
                    (float(s - t0_s), float(e - t0_s))
                    for s, e in zip(
                        sp_win.loc[sp_win["frequency_Hz"] < FAST_CUTOFF_HZ, "start_s"],
                        sp_win.loc[sp_win["frequency_Hz"] < FAST_CUTOFF_HZ, "end_s"],
                    )
                ]
                trace_bundle = {
                    "stem": stem,
                    "t_s": t_s,
                    "t0_s": t0_s,
                    "t1_s": t1_s,
                    "ihr": ihr_tr,
                    "ihr_infra_band": ihr_infra_tr,
                    "sigma_infra_band": sigma_infra_tr,
                    "r_trace": r_trace,
                    "fast_spans": fast_spans,
                    "slow_spans": slow_spans,
                }

    f_mhz = f_psd * 1000.0 if f_psd is not None else np.array([], dtype=float)
    return {
        "eeg_channel": eeg_channel,
        "f_mhz": f_mhz,
        "psd_hr_n2": np.vstack(psd_hr_n2),
        "psd_hr_sws": np.vstack(psd_hr_sws),
        "tau_s": np.arange(-max_lag, max_lag + 1, dtype=float) / fs_grid,
        "xc_fast": np.vstack(xc_fast),
        "xc_slow": np.vstack(xc_slow),
        "xc_surr": np.vstack(xc_surr),
        "t_rel_train": t_rel_train,
        "ep_fast_train": np.vstack(ep_fast_train),
        "trace": trace_bundle,
    }


def extract_edr_from_ecg(
    ecg_clean: np.ndarray,
    polarity: float,
    rpeaks: np.ndarray,
    fs: float,
    fs_grid: float = 8.0,
) -> dict:
    """Reconstructs continuous ECG-Derived Respiration (0.16-0.38 Hz) from QRS R-S voltage height (zero bpm)."""
    ecg_oriented = np.asarray(ecg_clean, dtype=np.float64) * float(polarity)
    rpeaks = np.asarray(rpeaks, dtype=np.int64).ravel()
    fs_f = float(fs)
    t_grid = np.arange(0.0, len(ecg_oriented) / fs_f, 1.0 / float(fs_grid), dtype=np.float64)
    if len(t_grid) > int(np.floor(len(ecg_oriented) / fs_f * float(fs_grid))):
        t_grid = t_grid[: int(np.floor(len(ecg_oriented) / fs_f * float(fs_grid)))]

    win_rs = max(1, int(round(0.06 * fs_f)))
    valid_p = rpeaks[(rpeaks > int(round(0.10 * fs_f))) & (rpeaks + int(round(0.10 * fs_f)) < len(ecg_oriented))]
    qrs_uv = np.array([ecg_oriented[p] - np.min(ecg_oriented[p : p + win_rs]) for p in valid_p], dtype=np.float64) * 1000.0

    rr_ms = np.diff(valid_p) / fs_f * 1000.0
    t_beats_rr = valid_p[1:] / fs_f
    qrs_rr = qrs_uv[1:]

    plausible = np.isfinite(rr_ms) & (rr_ms >= 350.0) & (rr_ms <= 1800.0) & np.isfinite(qrs_rr)
    t_plaus, q_plaus, rr_plaus = t_beats_rr[plausible], qrs_rr[plausible], rr_ms[plausible]
    med21 = pd.Series(q_plaus).rolling(21, center=True, min_periods=5).median().bfill().ffill().to_numpy(float)
    good_q = np.abs(q_plaus - med21) / np.maximum(med21, 1.0) < 0.35

    t_good, q_good, rr_good = t_plaus[good_q], q_plaus[good_q], rr_plaus[good_q]
    edr_uv = interp1d(t_good, q_good, kind="cubic", bounds_error=False, fill_value=np.nan)(t_grid)
    mask = (t_grid >= t_good[0]) & (t_grid <= t_good[-1])
    for idx in np.where(np.diff(t_good) > 5.0)[0]:
        mask &= ~((t_grid > t_good[idx]) & (t_grid < t_good[idx + 1]))
    edr_uv[~mask] = np.nan

    edr_fill = pd.Series(edr_uv).interpolate(limit=int(round(5.0 * fs_grid))).bfill().ffill().to_numpy(float)
    sos_resp = butter(3, (0.16, 0.38), btype="bandpass", fs=float(fs_grid), output="sos")
    edr_bp_uv = sosfiltfilt(sos_resp, edr_fill)
    raw_phase = np.angle(hilbert(edr_bp_uv))
    return {
        "t_grid": t_grid,
        "edr_uv": edr_uv,
        "edr_bp_uv": edr_bp_uv,
        "raw_phase": raw_phase,
        "beat_t_s": t_good,
        "beat_qrs_uv": q_good,
        "beat_rr_ms": rr_good,
    }


def _rayleigh_stats(phases: np.ndarray) -> dict:
    """Computes circular mean angle, PLV, Rayleigh Z, and p-value."""
    ph = np.asarray(phases, dtype=np.float64)
    ph = ph[np.isfinite(ph)]
    n = len(ph)
    if n == 0:
        return {"n": 0, "plv": np.nan, "z": np.nan, "p": np.nan, "pref_deg": np.nan}
    z_vec = np.mean(np.exp(1j * ph))
    plv = float(np.abs(z_vec))
    z_stat = float(n * (plv ** 2))
    return {
        "n": int(n),
        "plv": plv,
        "z": z_stat,
        "p": float(np.exp(-z_stat)),
        "pref_deg": float(np.degrees(np.angle(z_vec))),
    }


def compute_edr_spindle_and_swa(
    detector: str = "yasa",
    demo_stem: str = "BB0008_SP2",
    demo_window_s: tuple[float, float] = (5880.0, 5902.0),
    fs_grid: float = 8.0,
    n_surrogates: int = 200,
) -> dict:
    """Quantifies EDR respiratory spindle phase-locking and constant-bpm slow-wave coupling across all 14 EDFs."""
    windows = load_bed_wake_windows(BED_WAKE_CSV)
    rng = np.random.default_rng(42)

    fast_ph_by_subj: dict[str, list[np.ndarray]] = {"BB0008": [], "BB0009": []}
    slow_ph_list: list[np.ndarray] = []
    surr_inputs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    ep_rows: list[dict] = []
    demo_bundle = None

    for edf_path in sorted(edf_files):
        stem = edf_path.stem
        subj = stem.split("_")[0]
        off_s, _ = windows[stem]
        ecg_d = load_ecg(edf_path.name)
        fs = float(ecg_d["fs"])
        hyp, art, art_chs = load_hypart(HYPART_DIR / f"{stem}.hypart")
        art_c3 = art[:, next(i for i, n in enumerate(art_chs) if n.startswith("ArtiFFT C3-"))]

        edr_d = extract_edr_from_ecg(ecg_d["ecg_clean"], ecg_d["polarity"], ecg_d["rpeaks"], fs, fs_grid=fs_grid)
        edr_uv, raw_phase = edr_d["edr_uv"], edr_d["raw_phase"]
        step = int(round(fs / fs_grid))

        clean_n2 = ((hyp == 2) & (art_c3 == 0))[::step][: len(raw_phase)] & np.isfinite(edr_uv)
        unif_phase = np.full_like(raw_phase, np.nan)
        n_clean = int(np.sum(clean_n2))
        if n_clean > 10:
            unif_phase[clean_n2] = 2.0 * np.pi * (stats.rankdata(raw_phase[clean_n2]) / n_clean) - np.pi

        sp_n2 = pd.read_csv(SPINDLES_CSV_DIR / detector / f"{stem}.csv").query("sleep_stage == 'N2'")
        for is_fast, label in [(sp_n2["frequency_Hz"] >= FAST_CUTOFF_HZ, "fast"), (sp_n2["frequency_Hz"] < FAST_CUTOFF_HZ, "slow")]:
            sub_sp = sp_n2[is_fast]
            mid_s = 0.5 * (sub_sp["start_s"].to_numpy(float) + sub_sp["end_s"].to_numpy(float))
            idx = np.clip(np.round(mid_s * fs_grid).astype(int), 0, len(unif_phase) - 1)
            idx = idx[clean_n2[idx]]
            if label == "fast":
                fast_ph_by_subj[subj].append(unif_phase[idx])
                surr_inputs.append((unif_phase, clean_n2, idx))
            else:
                slow_ph_list.append(unif_phase[idx])

        sw_df = pd.read_csv(SLOW_WAVES_CSV_DIR / f"{stem}.csv")
        hyp_m = np.where(hyp == 4, 3, hyp)
        t_beats_rr, rr_good = edr_d["beat_t_s"], edr_d["beat_rr_ms"]
        nperseg_w, noverlap_w = int(round(32.0 * fs_grid)), int(round(16.0 * fs_grid))

        for ep in range(1, len(sw_df) - 1):
            e0, e1 = int(round((off_s + ep * 30.0) * fs)), int(round((off_s + (ep + 1) * 30.0) * fs))
            s_blk = hyp_m[e0:e1]
            if len(s_blk) == 0:
                continue
            stg = int(stats.mode(s_blk, keepdims=False).mode)
            if stg not in AASM_STAGE_MAP:
                continue

            t0_w, t1_w = off_s + (ep - 1) * 30.0, off_s + (ep + 2) * 30.0
            g0, g1 = int(round(t0_w * fs_grid)), int(round(t1_w * fs_grid))
            if g0 < 0 or g1 > len(edr_uv) or float(np.mean(np.isfinite(edr_uv[g0:g1]))) < 0.85:
                continue
            bm = (t_beats_rr >= t0_w) & (t_beats_rr < t1_w)
            if int(np.sum(bm)) < 45:
                continue

            ew = pd.Series(edr_uv[g0:g1]).interpolate().bfill().ffill().to_numpy(float)
            f_p, p_e = welch(ew - np.mean(ew), fs=fs_grid, window="hann", nperseg=nperseg_w, noverlap=noverlap_w)
            rb = (f_p >= 0.14) & (f_p <= 0.42)
            pr = p_e[rb] / (np.sum(p_e[rb]) + 1e-12)
            resp_reg = float(1.0 + np.sum(pr * np.log(pr + 1e-12)) / np.log(len(pr)))
            resp_brpm = float(f_p[rb][int(np.argmax(p_e[rb]))] * 60.0)
            hr_bpm = float(np.mean(60000.0 / rr_good[bm]))
            swa_uv2 = max(float(sw_df["slow_wave_uV2"].iloc[ep]), 0.1)
            ep_rows.append(
                {
                    "stem": stem,
                    "subject": subj,
                    "epoch": ep,
                    "hypno": stg,
                    "stage_label": AASM_STAGE_MAP[stg],
                    "resp_reg": resp_reg,
                    "resp_brpm": resp_brpm,
                    "hr_bpm": hr_bpm,
                    "swa_uv2": swa_uv2,
                    "log10_swa": float(np.log10(swa_uv2)),
                }
            )

        if stem == demo_stem:
            sig_c3, fs_eeg, _, _, _ = load_recording(edf_path.name, "C3")
            eeg_bp = sosfiltfilt(butter(3, (0.5, 30.0), btype="bandpass", fs=fs_eeg, output="sos"), sig_c3)
            w0, w1 = demo_window_s
            i0_e, i1_e = int(round(w0 * fs_eeg)), int(round(w1 * fs_eeg))
            i0_g, i1_g = int(round(w0 * fs_grid)), int(round(w1 * fs_grid))
            bm_d = (edr_d["beat_t_s"] >= w0) & (edr_d["beat_t_s"] <= w1)
            q_win = edr_d["beat_qrs_uv"][bm_d]
            edr_bp_win = edr_d["edr_bp_uv"][i0_g:i1_g]
            sp_fast_demo = sp_n2[
                (sp_n2["frequency_Hz"] >= FAST_CUTOFF_HZ) & (sp_n2["start_s"] >= w0) & (sp_n2["end_s"] <= w1)
            ]
            demo_bundle = {
                "stem": stem,
                "w0_s": w0,
                "w1_s": w1,
                "t_eeg_s": np.arange(i1_e - i0_e, dtype=float) / float(fs_eeg),
                "eeg_c3_uv": eeg_bp[i0_e:i1_e],
                "beat_t_rel_s": edr_d["beat_t_s"][bm_d] - w0,
                "beat_qrs_centered_uv": q_win - float(np.mean(q_win)),
                "t_edr_rel_s": np.arange(i1_g - i0_g, dtype=float) / fs_grid,
                "edr_bp_centered_uv": edr_bp_win - float(np.mean(edr_bp_win)),
                "fast_spans": [(float(s - w0), float(e - w0)) for s, e in zip(sp_fast_demo["start_s"], sp_fast_demo["end_s"])],
            }

    fast_all = np.concatenate(fast_ph_by_subj["BB0008"] + fast_ph_by_subj["BB0009"])
    bb8_fast = np.concatenate(fast_ph_by_subj["BB0008"])
    bb9_fast = np.concatenate(fast_ph_by_subj["BB0009"])
    slow_all = np.concatenate(slow_ph_list)

    bin_edges = np.linspace(-np.pi, np.pi, 13)
    bin_centers_deg = np.degrees(0.5 * (bin_edges[:-1] + bin_edges[1:]))

    def _hist_pct(ph_arr: np.ndarray) -> np.ndarray:
        cnt, _ = np.histogram(ph_arr, bins=bin_edges)
        exp = len(ph_arr) / 12.0
        return 100.0 * (cnt - exp) / exp

    surr_hists = np.zeros((n_surrogates, 12), dtype=float)
    surr_z_arr = np.zeros(n_surrogates, dtype=float)
    j_lo, j_hi = int(round(5.0 * fs_grid)), int(round(15.0 * fs_grid))
    for s_i in range(n_surrogates):
        sh_ph = []
        for u_ang, cn2, idx in surr_inputs:
            jit = rng.choice([-1, 1], size=len(idx)) * rng.integers(j_lo, j_hi + 1, size=len(idx))
            j_idx = np.clip(idx + jit, 0, len(u_ang) - 1)
            j_idx = j_idx[cn2[j_idx]]
            sh_ph.append(u_ang[j_idx])
        cat = np.concatenate(sh_ph)
        surr_hists[s_i] = _hist_pct(cat)
        surr_z_arr[s_i] = float(len(cat) * (np.abs(np.mean(np.exp(1j * cat))) ** 2))

    epoch_df = pd.DataFrame(ep_rows)
    epoch_df["zn_resp_reg"] = epoch_df.groupby("stem")["resp_reg"].transform(safe_zscore)
    epoch_df["zn_hr"] = epoch_df.groupby("stem")["hr_bpm"].transform(safe_zscore)
    epoch_df["delta_log10_swa"] = epoch_df["log10_swa"] - epoch_df.groupby("stem")["log10_swa"].transform("mean")
    epoch_df["zn_log_swa"] = epoch_df.groupby("stem")["log10_swa"].transform(safe_zscore)

    return {
        "fast_phases": fast_all,
        "slow_phases": slow_all,
        "fast_stats": _rayleigh_stats(fast_all),
        "slow_stats": _rayleigh_stats(slow_all),
        "bb8_stats": _rayleigh_stats(bb8_fast),
        "bb9_stats": _rayleigh_stats(bb9_fast),
        "bin_centers_deg": bin_centers_deg,
        "fast_pct": _hist_pct(fast_all),
        "slow_pct": _hist_pct(slow_all),
        "surr_pct_lo": np.percentile(surr_hists, 5.0, axis=0),
        "surr_pct_hi": np.percentile(surr_hists, 95.0, axis=0),
        "surr_z_arr": surr_z_arr,
        "epoch_df": epoch_df.dropna().reset_index(drop=True),
        "demo": demo_bundle,
    }
