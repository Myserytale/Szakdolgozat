"""
Modular Sleep Spindle Comparison Engine
=======================================
Evaluates Custom (SciPy Hilbert) vs. Dip-Bridged vs. YASA spindle detection
across six evaluation modules on single-channel EEG (256 Hz, µV):

1. Sample-level (Point-by-Point) Binary Classification (F1, IoU, Cohen's κ, MCC).
2. Event-level (Spindle-by-Spindle) 1-to-1 Greedy Matching & IoU (Warby et al., 2014; Lacourse et al., 2019).
3. Boundary & Temporal Precision (Onset, Offset, Center-to-Center, Duration Error in ms).
4. Morphological & Spectral Feature Agreement (Pearson r, Bland-Altman Bias & 95% LoA).
5. Parameter Sensitivity / Threshold Sweep (0.75–3.0 SD PR Curve & F1 Optimization).
6. Spindle Incidence Across Sleep Stages (N1, N2, N3, N4, REM) with N2-calibrated YASA RMS.

Inputs:
    - EDF recording + `_hypart.txt` hypnogram/artifacts loaded via `load_recording`.
Outputs:
    - Static 2-panel comparison figure (`outputs/.../spindle_comparison_yasa.png`).
    - Structured benchmark JSON (`outputs/reports/spindle_comparison_report.json`).
"""

import json
from pathlib import Path
import sys
import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.stats import pearsonr
import yasa

from initial_edf_parsing.core.paths import REPORTS_DIR, SPINDLES_FIG_DIR
from initial_edf_parsing.core.reading_working import load_recording
from initial_edf_parsing.spindles.spindles import (
    create_spindle_mask,
    detect_custom_spindles,
    detect_custom_spindles_bridged,
    detect_yasa_spindles,
)


# ==============================================================================
# Module 1: Sample-Level (By-Sample) Comparison
# ==============================================================================
def compute_sample_metrics(
    custom_spindles: list[dict],
    yasa_spindles: list[dict],
    valid_mask: np.ndarray,
    fs: int,
) -> dict:
    """Compute sample-by-sample classification metrics restricted to valid (clean N2) samples.

    Converts both event lists into boolean masks over `(n_samples,)`, slices to
    `valid_mask`, and evaluates TP/FP/FN/TN, Precision, Recall, Specificity, F1,
    global IoU, Cohen's kappa (κ), and Matthews Correlation Coefficient (MCC).
    """
    # Step 1: Convert event lists to boolean sample masks restricted to clean N2.
    n_samples = len(valid_mask)
    # Build 1D boolean masks and restrict both to clean N2 samples so wake/artifact
    # zeros do not artificially inflate True Negatives (TN) and Specificity.
    c_mask = create_spindle_mask(n_samples, custom_spindles, as_int=False)[valid_mask]
    y_mask = create_spindle_mask(n_samples, yasa_spindles, as_int=False)[valid_mask]

    # Step 2: Count sample-wise confusion-matrix cells (TP, FP, FN, TN).
    tp = int(np.sum(c_mask & y_mask))
    fp = int(np.sum(c_mask & ~y_mask))
    fn = int(np.sum(~c_mask & y_mask))
    tn = int(np.sum(~c_mask & ~y_mask))
    total = tp + fp + fn + tn

    # Step 3: Compute precision, recall, specificity, F1, global IoU, Cohen's kappa, and MCC.
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    iou_global = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

    # Cohen's kappa: observed agreement p_o vs. chance agreement p_e.
    p_o = (tp + tn) / total if total > 0 else 0.0
    p_yes = ((tp + fp) / total) * ((tp + fn) / total) if total > 0 else 0.0
    p_no = ((tn + fn) / total) * ((tn + fp) / total) if total > 0 else 0.0
    p_e = p_yes + p_no
    kappa = (p_o - p_e) / (1.0 - p_e) if (1.0 - p_e) > 0 else 0.0

    # Matthews Correlation Coefficient (balanced even when spindles are rare vs. TN).
    denom = np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0

    return {
        "tp_sec": round(tp / fs, 2),
        "fp_sec": round(fp / fs, 2),
        "fn_sec": round(fn / fs, 2),
        "tn_sec": round(tn / fs, 2),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1": round(f1, 4),
        "iou_global": round(iou_global, 4),
        "cohen_kappa": round(kappa, 4),
        "mcc": round(mcc, 4),
    }


# ==============================================================================
# Module 2: Event-Level Matching (IoU & 1-to-1 Greedy Matching)
# ==============================================================================
def compute_event_iou(sp1: dict, sp2: dict) -> float:
    """Compute Intersection over Union (Jaccard index) between two spindle intervals.

    Both `sp1` and `sp2` use integer sample indices `start` (inclusive) and `end` (exclusive).
    """
    inter = max(0, min(sp1["end"], sp2["end"]) - max(sp1["start"], sp2["start"]))
    if inter == 0:
        return 0.0
    union = max(sp1["end"], sp2["end"]) - min(sp1["start"], sp2["start"])
    return float(inter / union)


def match_spindle_events(
    custom_spindles: list[dict],
    yasa_spindles: list[dict],
    iou_thresh: float = 0.2,
) -> dict:
    """Perform 1-to-1 greedy bipartite matching sorted by descending IoU (Lacourse et al., 2019).

    Every `(custom_idx, yasa_idx)` pair with `IoU >= iou_thresh` is ranked highest-IoU
    first; each custom and YASA event can be matched at most once.
    """
    # Step 1: Collect all overlapping (custom, yasa) pairs with IoU >= iou_thresh.
    candidates = []
    any_overlap_custom = set()
    any_overlap_yasa = set()

    # Collect all overlapping pairs (tracking any IoU > 0 separately from >= iou_thresh).
    for i, c in enumerate(custom_spindles):
        for j, y in enumerate(yasa_spindles):
            iou = compute_event_iou(c, y)
            if iou > 0:
                any_overlap_custom.add(i)
                any_overlap_yasa.add(j)
                if iou >= iou_thresh:
                    candidates.append((iou, i, j))

    # Step 2: Sort candidates by descending IoU and greedily assign 1-to-1 matches.
    # Greedily pair highest-IoU matches first to enforce strict 1-to-1 assignment.
    candidates.sort(key=lambda x: x[0], reverse=True)
    matched_c = set()
    matched_y = set()
    matches = []

    for iou, i, j in candidates:
        if i not in matched_c and j not in matched_y:
            matched_c.add(i)
            matched_y.add(j)
            matches.append(
                {
                    "custom_idx": i,
                    "yasa_idx": j,
                    "iou": round(iou, 4),
                    "custom": custom_spindles[i],
                    "yasa": yasa_spindles[j],
                }
            )

    # Step 3: Compute event-level TP, FP, FN, Precision, Recall, F1, and IoU summaries.
    tp = len(matches)
    fp = len(custom_spindles) - tp
    fn = len(yasa_spindles) - tp

    precision = tp / len(custom_spindles) if custom_spindles else 0.0
    recall = tp / len(yasa_spindles) if yasa_spindles else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    ious = [m["iou"] for m in matches]

    return {
        "iou_threshold": iou_thresh,
        "n_custom": len(custom_spindles),
        "n_yasa": len(yasa_spindles),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "median_iou": round(float(np.median(ious)), 4) if ious else 0.0,
        "any_overlap_custom_pct": round(len(any_overlap_custom) / len(custom_spindles) * 100, 2)
        if custom_spindles
        else 0.0,
        "matches": matches,
        "unmatched_custom": [custom_spindles[i] for i in range(len(custom_spindles)) if i not in matched_c],
        "unmatched_yasa": [yasa_spindles[j] for j in range(len(yasa_spindles)) if j not in matched_y],
    }


# ==============================================================================
# Module 3: Boundary & Temporal Alignment Analysis
# ==============================================================================
def compute_boundary_metrics(matches: list[dict], fs: int) -> dict:
    """Compute onset, offset, center, and duration differences (`Custom - YASA`) in milliseconds."""
    if not matches:
        return {}

    # Step 1: Compute per-match onset, offset, midpoint, and duration differences (ms).
    onset_diff_ms = []
    offset_diff_ms = []
    center_diff_ms = []
    dur_diff_ms = []

    for m in matches:
        c, y = m["custom"], m["yasa"]
        # Positive values mean Custom occurred later (or lasted longer) than YASA.
        onset_diff_ms.append((c["start"] - y["start"]) / fs * 1000.0)
        offset_diff_ms.append((c["end"] - y["end"]) / fs * 1000.0)
        c_mid = 0.5 * (c["start"] + c["end"])
        y_mid = 0.5 * (y["start"] + y["end"])
        center_diff_ms.append((c_mid - y_mid) / fs * 1000.0)
        dur_diff_ms.append((c["dur"] - y["dur"]) * 1000.0)

    # Step 2: Summarize each timing-error distribution with mean, SD, median, and MAE.
    def _stats(arr):
        """Summarize a 1D error array (ms) with mean, SD, median, and MAE."""
        a = np.asarray(arr, dtype=float)
        return {
            "mean_ms": round(float(np.mean(a)), 1),
            "std_ms": round(float(np.std(a)), 1),
            "median_ms": round(float(np.median(a)), 1),
            "mae_ms": round(float(np.mean(np.abs(a))), 1),
        }

    return {
        "onset_error": _stats(onset_diff_ms),
        "offset_error": _stats(offset_diff_ms),
        "center_error": _stats(center_diff_ms),
        "duration_error": _stats(dur_diff_ms),
    }


# ==============================================================================
# Module 4: Morphological & Spectral Feature Agreement
# ==============================================================================
def compute_feature_agreement(matches: list[dict]) -> dict:
    """Compare duration (s), peak amplitude (µV), and frequency (Hz) on matched spindles.

    Computes group means/SDs, Bland-Altman bias (`mean(Custom - YASA)`), MAE,
    95% Limits of Agreement (`bias ± 1.96 * SD`), and Pearson correlation (`r`, `p`).
    """
    if len(matches) < 2:
        return {}

    features = ["dur", "peak_amp", "freq"]
    out = {}
    for feat in features:
        c_vals = np.array([m["custom"][feat] for m in matches], dtype=float)
        y_vals = np.array([m["yasa"][feat] for m in matches], dtype=float)
        diff = c_vals - y_vals
        r_val, p_val = pearsonr(c_vals, y_vals)
        mean_diff = float(np.mean(diff))
        std_diff = float(np.std(diff))
        out[feat] = {
            "custom_mean": round(float(np.mean(c_vals)), 3),
            "custom_std": round(float(np.std(c_vals)), 3),
            "yasa_mean": round(float(np.mean(y_vals)), 3),
            "yasa_std": round(float(np.std(y_vals)), 3),
            "bias": round(mean_diff, 3),
            "mae": round(float(np.mean(np.abs(diff))), 3),
            "loa_lower": round(mean_diff - 1.96 * std_diff, 3),
            "loa_upper": round(mean_diff + 1.96 * std_diff, 3),
            "pearson_r": round(float(r_val), 4),
            "p_value": float(p_val),
        }
    return out


# ==============================================================================
# Module 5: Parameter Sensitivity Curves (Threshold Sweep)
# ==============================================================================
def run_parameter_sweeps(
    signal: np.ndarray,
    fs: int,
    is_n2: np.ndarray,
    yasa_spindles: list[dict],
    freq_range=(11, 16),
    duration=(0.5, 2.5),
    max_dip_sec=0.2,
    min_part_sec=0.05,
    peak_offset_std=0.5,
) -> dict:
    """Sweep detector `std_thresh` (0.75 to 3.0 SD) for Custom & Bridged against YASA.

    Precomputes the 11-16 Hz bandpass signal and Hilbert envelope once, then
    evaluates event-level Precision, Recall, F1, and mean IoU at 0.25 SD steps.
    """
    # Step 1: Precompute the 11-16 Hz sigma signal, Hilbert envelope, and clean-N2 stats once.
    # Filter and compute Hilbert envelope once up front so the sweep loop is fast.
    sos = butter(4, freq_range, btype="bandpass", fs=fs, output="sos")
    sigma = sosfiltfilt(sos, signal)
    envelope = np.abs(hilbert(sigma))
    env_mean = float(np.mean(envelope[is_n2]))
    env_std = float(np.std(envelope[is_n2]))

    # Step 2: Sweep `std_thresh` from 0.75 to 3.00 SD and score both detectors vs. YASA.
    std_grid = np.round(np.arange(0.75, 3.05, 0.25), 2)
    threshold_sweep = []

    for std_val in std_grid:
        std_f = float(std_val)
        high_f = std_f + peak_offset_std
        sp_list = detect_custom_spindles(
            signal,
            fs,
            is_n2,
            freq_range=freq_range,
            std_thresh=std_f,
            duration=duration,
            sigma=sigma,
            envelope=envelope,
            compute_spectral=False,
        )
        b_list = detect_custom_spindles_bridged(
            signal,
            fs,
            is_n2,
            freq_range=freq_range,
            std_thresh=std_f,
            peak_std_thresh=high_f,
            max_dip_sec=max_dip_sec,
            min_part_sec=min_part_sec,
            duration=duration,
            sigma=sigma,
            envelope=envelope,
            compute_spectral=False,
        )
        ev = match_spindle_events(sp_list, yasa_spindles, iou_thresh=0.2)
        ev_b = match_spindle_events(b_list, yasa_spindles, iou_thresh=0.2)

        threshold_sweep.append(
            {
                "std_thresh": std_f,
                "uV_thresh": round(env_mean + std_f * env_std, 2),
                "uV_high_thresh": round(env_mean + high_f * env_std, 2),
                "count": len(sp_list),
                "precision": ev["precision"],
                "recall": ev["recall"],
                "f1": ev["f1"],
                "mean_iou": ev["mean_iou"],
                "bridged_count": len(b_list),
                "bridged_precision": ev_b["precision"],
                "bridged_recall": ev_b["recall"],
                "bridged_f1": ev_b["f1"],
                "bridged_mean_iou": ev_b["mean_iou"],
            }
        )

    return {"threshold_sweep": threshold_sweep}


# ==============================================================================
# Module 6: Spindle Incidence Across Sleep Stages
# ==============================================================================
STAGE_GROUPS = [
    ("N1", (1,)),
    ("N2", (2,)),
    ("N3", (3,)),
    ("N4", (4,)),
    ("REM", (0,)),
]


def compute_stage_comparison(
    signal: np.ndarray,
    fs: int,
    hypnogram: np.ndarray,
    artefacts: np.ndarray,
    art_idx: int,
    std_thresh: float = 1.5,
    iou_thresh: float = 0.2,
) -> dict:
    """Compare Custom, Bridged, and YASA spindle incidence across sleep stages (N1–N4, REM).

    Uses clean N2 as the baseline distribution for Custom/Bridged and analytically
    maps YASA's all-sleep RMS threshold to the same N2 1.5-SD level so stage-by-stage
    densities (spindles/min) are directly comparable.
    """
    # Step 1: Build clean-N2 (baseline) and all-clean-sleep (detection) masks.
    clean = artefacts[:, art_idx] == 0
    is_n2 = clean & (hypnogram == 2)
    all_codes = tuple(c for _, codes in STAGE_GROUPS for c in codes)
    # Detect across all clean sleep stages (N1, N2, N3, N4, REM), not just N2.
    valid = clean & np.isin(hypnogram, all_codes)

    # Step 2: Run Custom and Bridged across all clean sleep using the clean-N2 threshold.
    sos = butter(4, (11, 16), btype="bandpass", fs=fs, output="sos")
    sigma = sosfiltfilt(sos, signal)
    env = np.abs(hilbert(sigma))
    env_mean = float(np.mean(env[is_n2]))
    env_std = float(np.std(env[is_n2]))
    custom_thresh_uv = env_mean + std_thresh * env_std
    custom_high_thresh_uv = env_mean + (std_thresh + 0.5) * env_std

    custom = detect_custom_spindles(
        signal, fs, is_n2, std_thresh=std_thresh, detect_mask=valid, sigma=sigma, envelope=env
    )
    bridged = detect_custom_spindles_bridged(
        signal,
        fs,
        is_n2,
        std_thresh=std_thresh,
        peak_std_thresh=std_thresh + 0.5,
        detect_mask=valid,
        sigma=sigma,
        envelope=env,
    )
    del sigma, env

    # Step 3: Calibrate YASA's RMS threshold to the N2 baseline (same as Custom) so N2 counts match.
    import mne
    from yasa.others import moving_transform, trimbothstd

    # Replicate YASA's internal 11-16 Hz FIR bandpass + 0.3 s sliding RMS transform.
    sig_sigma = mne.filter.filter_data(
        signal.astype(np.float64), fs, 11, 16, l_trans_bandwidth=1.5, h_trans_bandwidth=1.5, method="fir", verbose=0
    )
    _, mrms = moving_transform(x=sig_sigma, sf=fs, window=0.3, step=0.1, method="rms", interp=True)
    # Target RMS cutoff = N2 mean + 1.5 * 10%-trimmed SD of N2 RMS, then express that
    # same µV cutoff in z-units of the all-sleep RMS distribution (`rms_param`).
    t_n2 = mrms[hypnogram == 2].mean() + 1.5 * trimbothstd(mrms[hypnogram == 2], cut=0.10)
    mask_all = np.isin(hypnogram, all_codes)
    rms_param = float((t_n2 - mrms[mask_all].mean()) / trimbothstd(mrms[mask_all], cut=0.10))
    del sig_sigma, mrms

    sp_obj = yasa.spindles_detect(
        signal,
        fs,
        ch_names=["EEG"],
        hypno=hypnogram,
        include=all_codes,
        freq_sp=(11, 16),
        thresh={"rel_pow": 0.2, "corr": 0.65, "rms": rms_param},
    )
    df = sp_obj.summary()
    yasa_sp = []
    if df is not None and len(df) > 0:
        for _, row in df.iterrows():
            s_idx = int(row["Start"] * fs)
            e_idx = int((row["Start"] + row["Duration"]) * fs)
            if np.all(artefacts[s_idx:e_idx, art_idx] == 0):
                yasa_sp.append(
                    {
                        "start": s_idx,
                        "end": e_idx,
                        "dur": float(row["Duration"]),
                        "peak_amp": float(row["Amplitude"]),
                        "freq": float(row["Frequency"]),
                    }
                )

    # Step 4: Match Custom & Bridged against YASA and tabulate per-stage counts, density, and features.
    ev = match_spindle_events(custom, yasa_sp, iou_thresh=iou_thresh)
    matched_c = {m["custom_idx"] for m in ev["matches"]}
    matched_y = {m["yasa_idx"] for m in ev["matches"]}

    ev_b = match_spindle_events(bridged, yasa_sp, iou_thresh=iou_thresh)
    matched_b = {m["custom_idx"] for m in ev_b["matches"]}
    matched_y_b = {m["yasa_idx"] for m in ev_b["matches"]}

    def _mid_stage(sp: dict) -> int:
        """Return the hypnogram stage code at the temporal midpoint of spindle `sp`."""
        return int(hypnogram[(sp["start"] + sp["end"]) // 2])

    c_stage = np.array([_mid_stage(sp) for sp in custom], dtype=int)
    b_stage = np.array([_mid_stage(sp) for sp in bridged], dtype=int)
    y_stage = np.array([_mid_stage(sp) for sp in yasa_sp], dtype=int)

    def _feat_mean(spindles: list[dict], idx: np.ndarray, key: str):
        """Return rounded mean of feature `key` across selected spindle indices `idx`."""
        vals = [spindles[i][key] for i in idx]
        return round(float(np.mean(vals)), 3) if vals else None

    stages = []
    for name, codes in STAGE_GROUPS:
        minutes = float(np.sum(clean & np.isin(hypnogram, codes)) / fs / 60.0)
        c_idx = np.where(np.isin(c_stage, codes))[0]
        b_idx = np.where(np.isin(b_stage, codes))[0]
        y_idx = np.where(np.isin(y_stage, codes))[0]
        n_c, n_b, n_y = len(c_idx), len(b_idx), len(y_idx)
        c_matched = sum(1 for i in c_idx if i in matched_c)
        y_matched = sum(1 for j in y_idx if j in matched_y)
        b_matched = sum(1 for i in b_idx if i in matched_b)
        yb_matched = sum(1 for j in y_idx if j in matched_y_b)
        stages.append(
            {
                "stage": name,
                "clean_minutes": round(minutes, 1),
                "n_custom": n_c,
                "n_bridged": n_b,
                "n_yasa": n_y,
                "custom_density": round(n_c / minutes, 2) if minutes > 0 else 0.0,
                "bridged_density": round(n_b / minutes, 2) if minutes > 0 else 0.0,
                "yasa_density": round(n_y / minutes, 2) if minutes > 0 else 0.0,
                "n_both": y_matched,
                "n_both_bridged": yb_matched,
                "precision": round(c_matched / n_c, 4) if n_c else None,
                "recall": round(y_matched / n_y, 4) if n_y else None,
                "bridged_precision": round(b_matched / n_b, 4) if n_b else None,
                "bridged_recall": round(yb_matched / n_y, 4) if n_y else None,
                "custom_freq": _feat_mean(custom, c_idx, "freq"),
                "bridged_freq": _feat_mean(bridged, b_idx, "freq"),
                "yasa_freq": _feat_mean(yasa_sp, y_idx, "freq"),
                "custom_dur": _feat_mean(custom, c_idx, "dur"),
                "bridged_dur": _feat_mean(bridged, b_idx, "dur"),
                "yasa_dur": _feat_mean(yasa_sp, y_idx, "dur"),
                "custom_amp": _feat_mean(custom, c_idx, "peak_amp"),
                "bridged_amp": _feat_mean(bridged, b_idx, "peak_amp"),
                "yasa_amp": _feat_mean(yasa_sp, y_idx, "peak_amp"),
            }
        )

    return {
        "baseline": "clean N2 baseline for Custom/Bridged; clean sleep (N1–N4, REM) for YASA",
        "custom_thresh_uv": round(custom_thresh_uv, 2),
        "custom_high_thresh_uv": round(custom_high_thresh_uv, 2),
        "n_custom": len(custom),
        "n_bridged": len(bridged),
        "n_yasa": len(yasa_sp),
        "stages": stages,
    }


# ==============================================================================
# Static Comparison Figure (Canonical Agreement vs. Dip-Bridging Recovery)
# ==============================================================================
def plot_spindle_comparison_figure(
    signal: np.ndarray,
    fs: int,
    is_n2: np.ndarray,
    custom_spindles: list[dict],
    bridged_spindles: list[dict],
    yasa_spindles: list[dict],
    event_metrics: dict,
    bridged_event_metrics: dict,
    out_path: Path | None = None,
) -> Path:
    """Render a 2-panel comparison figure: (A) canonical agreement, (B) dip-bridging recovery.

    Each column shows a 5 s clean-N2 window with raw EEG (µV) on top and the
    11–16 Hz Hilbert envelope (µV) + 1.5/2.0 SD thresholds on the bottom.
    """
    # Step 1: Compute the 11-16 Hz Hilbert envelope and 1.5 / 2.0 SD reference thresholds.
    sos = butter(4, (11, 16), btype="bandpass", fs=fs, output="sos")
    sigma = sosfiltfilt(sos, signal)
    envelope = np.abs(hilbert(sigma))
    env_mean = float(np.mean(envelope[is_n2]))
    env_std = float(np.std(envelope[is_n2]))
    thresh_15 = env_mean + 1.5 * env_std
    thresh_20 = env_mean + 2.0 * env_std

    # Step 2: Pick one canonical-agreement event (Panel A) and one dip-bridging recovery event (Panel B).
    # Panel A: high-IoU match shared by Custom, Bridged, and YASA
    matched_y_custom = {m["yasa_idx"]: m for m in event_metrics["matches"]}
    matched_y_bridged = {m["yasa_idx"]: m for m in bridged_event_metrics["matches"]}
    shared_y_idxs = [
        y_idx
        for y_idx in matched_y_custom
        if y_idx in matched_y_bridged and matched_y_custom[y_idx]["iou"] >= 0.75
    ]
    if shared_y_idxs:
        best_y_idx = max(
            shared_y_idxs,
            key=lambda yi: matched_y_custom[yi]["iou"] + 0.01 * matched_y_custom[yi]["yasa"]["peak_amp"],
        )
        m_a = matched_y_custom[best_y_idx]
    else:
        m_a = max(event_metrics["matches"], key=lambda m: m["iou"])

    # Panel B: YASA event matched by Bridged (IoU >= 0.5) that Custom missed or fragmented
    recovery_candidates = [
        m
        for y_idx, m in matched_y_bridged.items()
        if m["iou"] >= 0.5 and y_idx not in matched_y_custom
    ]
    if recovery_candidates:
        m_b = max(recovery_candidates, key=lambda m: (m["iou"], m["yasa"]["dur"]))
    else:
        m_b = min(event_metrics["matches"], key=lambda m: m["iou"])

    # 2.5 s on each side -> 5.0 s total display window around each example spindle.
    half_win = int(2.5 * fs)

    def _window_slice(sp: dict) -> tuple[int, int, np.ndarray]:
        """Return `(start_sample, end_sample, t_rel_sec)` centered on spindle `sp`."""
        mid = (sp["start"] + sp["end"]) // 2
        s0 = max(0, mid - half_win)
        e0 = min(len(signal), mid + half_win)
        t_rel = (np.arange(s0, e0) - s0) / float(fs)
        return s0, e0, t_rel

    def _draw_spans(ax, sp_list, s0, e0, color, edge, ls="-", alpha=0.25, label=None, y_box=None, tag=None):
        """Overlay shaded or dashed-outline spindle intervals falling inside `[s0, e0)`."""
        used_lbl = False
        for sp in sp_list:
            if sp["end"] > s0 and sp["start"] < e0:
                xs = max(0.0, (sp["start"] - s0) / fs)
                xe = min((e0 - s0) / fs, (sp["end"] - s0) / fs)
                lbl = label if (label and not used_lbl) else None
                used_lbl = True
                if ls == "--":
                    ax.axvspan(xs, xe, facecolor="none", edgecolor=edge, linestyle="--", linewidth=1.8, label=lbl, zorder=4)
                else:
                    ax.axvspan(xs, xe, facecolor=color, edgecolor=edge, alpha=alpha, linewidth=1.0, label=lbl, zorder=2)
                if tag is not None and y_box is not None:
                    ax.text(
                        0.5 * (xs + xe),
                        y_box,
                        f"{tag} ({sp['dur']:.2f}s)",
                        ha="center",
                        va="center",
                        fontsize=7.3,
                        fontweight="bold",
                        color=edge,
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor=edge, alpha=0.88),
                        zorder=5,
                    )

    # Step 3: Render the 2x2 figure (top: raw EEG + spans; bottom: Hilbert envelope + thresholds) and save.
    fig = plt.figure(figsize=(14.0, 5.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.12, wspace=0.18)
    ax_a_eeg = fig.add_subplot(gs[0, 0])
    ax_a_env = fig.add_subplot(gs[1, 0], sharex=ax_a_eeg)
    ax_b_eeg = fig.add_subplot(gs[0, 1])
    ax_b_env = fig.add_subplot(gs[1, 1], sharex=ax_b_eeg)

    for (ax_e, ax_v, sp_center, title) in [
        (
            ax_a_eeg,
            ax_a_env,
            m_a["yasa"],
            f"A. Canonical Agreement (t ≈ {0.5 * (m_a['yasa']['start'] + m_a['yasa']['end']) / fs:.1f} s, IoU = {m_a['iou']:.2f})",
        ),
        (
            ax_b_eeg,
            ax_b_env,
            m_b["yasa"],
            f"B. Dip-Bridging Recovery (t ≈ {0.5 * (m_b['yasa']['start'] + m_b['yasa']['end']) / fs:.1f} s, Bridged IoU = {m_b['iou']:.2f})",
        ),
    ]:
        s0, e0, t_rel = _window_slice(sp_center)
        eeg_w = signal[s0:e0]
        env_w = envelope[s0:e0]
        ylim_e = max(45.0, float(np.max(np.abs(eeg_w))) * 1.25)

        ax_e.plot(t_rel, eeg_w, color="#1e293b", lw=0.95, label="Raw C3 EEG", zorder=3)
        _draw_spans(ax_e, custom_spindles, s0, e0, "#f59e0b", "#d97706", alpha=0.28, label="Custom (1.5 SD)")
        _draw_spans(ax_e, bridged_spindles, s0, e0, "#10b981", "#059669", alpha=0.18, label="Bridged (1.5/2.0 SD)")
        _draw_spans(ax_e, yasa_spindles, s0, e0, "none", "#0284c7", ls="--", label="YASA Reference")
        ax_e.set_xlim(0.0, t_rel[-1])
        ax_e.set_ylim(-ylim_e, ylim_e)
        ax_e.set_title(title, fontsize=10.5, fontweight="bold")
        ax_e.grid(True, ls="--", alpha=0.3)
        ax_e.tick_params(labelbottom=False)
        ax_e.legend(loc="upper right", fontsize=7.6, ncol=2, framealpha=0.92)

        ax_v.plot(t_rel, env_w, color="#dc2626", lw=1.35, label="Hilbert Env (11–16 Hz)", zorder=3)
        ax_v.axhline(thresh_15, color="#f59e0b", ls="--", lw=1.1, label=f"1.5 SD ({thresh_15:.1f} µV)")
        ax_v.axhline(thresh_20, color="#059669", ls=":", lw=1.2, label=f"2.0 SD ({thresh_20:.1f} µV)")
        _draw_spans(ax_v, custom_spindles, s0, e0, "#f59e0b", "#d97706", alpha=0.20)
        _draw_spans(ax_v, bridged_spindles, s0, e0, "#10b981", "#059669", alpha=0.15)
        _draw_spans(ax_v, yasa_spindles, s0, e0, "none", "#0284c7", ls="--")
        ax_v.set_ylim(0.0, max(thresh_20 * 1.4, float(np.max(env_w)) * 1.18))
        ax_v.set_xlabel("Time within 5 s Clean N2 Window (s)")
        ax_v.grid(True, ls="--", alpha=0.3)
        ax_v.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    ax_a_eeg.set_ylabel("EEG (µV)")
    ax_a_env.set_ylabel("Envelope (µV)")
    fig.suptitle(
        "BB0008_SP2.edf (C3, Clean N2) — Standard Custom vs. Dip-Bridged vs. YASA",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.88, bottom=0.10)
    target_path = out_path or (SPINDLES_FIG_DIR / "spindle_comparison_yasa.png")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target_path, dpi=150)
    if "--show" in sys.argv:
        plt.show()
    plt.close(fig)
    return target_path


# ==============================================================================
# Full Pipeline Runner
# ==============================================================================
def run_full_modular_comparison(
    edf_name: str = "BB0008_SP2.edf",
    channel: str = "C3",
    iou_thresh: float = 0.2,
    std_thresh: float = 1.5,
) -> dict:
    """Run the complete 6-module benchmark (Custom & Bridged vs. YASA) on one recording.

    Returns a JSON-serializable report dict plus `_plot_context` (raw arrays and
    event lists needed by `plot_spindle_comparison_figure`).
    """
    # Step 1: Load recording, clean-N2 mask, and precompute sigma/envelope once.
    signal, fs, hypnogram, artefacts, art_idx = load_recording(edf_name, channel)
    is_n2 = (hypnogram == 2) & (artefacts[:, art_idx] == 0)
    n2_minutes = float(np.sum(is_n2) / fs / 60.0)

    # Precompute 11-16 Hz sigma trace and Hilbert envelope once for both Custom detectors.
    sos = butter(4, (11, 16), btype="bandpass", fs=fs, output="sos")
    sigma = sosfiltfilt(sos, signal)
    envelope = np.abs(hilbert(sigma))

    # Step 2: Run Custom, Dip-Bridged, and YASA spindle detectors.
    custom_spindles = detect_custom_spindles(
        signal, fs, is_n2, std_thresh=std_thresh, sigma=sigma, envelope=envelope
    )
    bridged_spindles = detect_custom_spindles_bridged(
        signal,
        fs,
        is_n2,
        std_thresh=std_thresh,
        peak_std_thresh=std_thresh + 0.5,
        sigma=sigma,
        envelope=envelope,
    )
    del sigma, envelope

    yasa_spindles = detect_yasa_spindles(signal, fs, hypnogram, artefacts, art_idx)

    # Step 3: Evaluate Modules 1–6 (sample, event IoU, boundary, feature, sweep, and stage breakdown).
    sample_metrics = compute_sample_metrics(custom_spindles, yasa_spindles, is_n2, fs)
    bridged_sample_metrics = compute_sample_metrics(bridged_spindles, yasa_spindles, is_n2, fs)

    event_metrics = match_spindle_events(custom_spindles, yasa_spindles, iou_thresh=iou_thresh)
    bridged_event_metrics = match_spindle_events(bridged_spindles, yasa_spindles, iou_thresh=iou_thresh)

    boundary_metrics = compute_boundary_metrics(event_metrics["matches"], fs)
    bridged_boundary_metrics = compute_boundary_metrics(bridged_event_metrics["matches"], fs)

    feature_metrics = compute_feature_agreement(event_metrics["matches"])
    bridged_feature_metrics = compute_feature_agreement(bridged_event_metrics["matches"])

    sweeps = run_parameter_sweeps(signal, fs, is_n2, yasa_spindles)
    stage_metrics = compute_stage_comparison(
        signal, fs, hypnogram, artefacts, art_idx, std_thresh=std_thresh, iou_thresh=iou_thresh
    )

    def _compact_ev(ev_dict: dict) -> dict:
        """Strip large per-event match lists so the JSON report stays compact."""
        return {
            k: v
            for k, v in ev_dict.items()
            if k not in ("matches", "unmatched_custom", "unmatched_yasa")
        }

    return {
        "metadata": {
            "edf_name": edf_name,
            "channel": channel,
            "fs": fs,
            "clean_n2_minutes": round(n2_minutes, 2),
            "custom_density_per_min": round(len(custom_spindles) / n2_minutes, 2) if n2_minutes > 0 else 0.0,
            "bridged_density_per_min": round(len(bridged_spindles) / n2_minutes, 2) if n2_minutes > 0 else 0.0,
            "yasa_density_per_min": round(len(yasa_spindles) / n2_minutes, 2) if n2_minutes > 0 else 0.0,
        },
        "sample_level": sample_metrics,
        "bridged_sample_level": bridged_sample_metrics,
        "event_level": _compact_ev(event_metrics),
        "bridged_event_level": _compact_ev(bridged_event_metrics),
        "boundary_level": boundary_metrics,
        "bridged_boundary_level": bridged_boundary_metrics,
        "feature_level": feature_metrics,
        "bridged_feature_level": bridged_feature_metrics,
        "sweeps": sweeps,
        "stage_level": stage_metrics,
        "_plot_context": (
            signal,
            fs,
            is_n2,
            custom_spindles,
            bridged_spindles,
            yasa_spindles,
            event_metrics,
            bridged_event_metrics,
        ),
    }


if __name__ == "__main__":
    print("Running full modular comparison on BB0008_SP2.edf (C3)...")
    full = run_full_modular_comparison("BB0008_SP2.edf", "C3")
    plot_ctx = full.pop("_plot_context")
    fig_path = plot_spindle_comparison_figure(*plot_ctx)
    print(f"Saved spindle comparison figure to {fig_path}")

    report = full
    m = report["metadata"]
    s = report["sample_level"]
    sb = report["bridged_sample_level"]
    e = report["event_level"]
    eb = report["bridged_event_level"]
    b = report["boundary_level"]
    bb = report["bridged_boundary_level"]

    print("\n" + "=" * 78)
    print(f" MODULAR SPINDLE BENCHMARK: {m['edf_name']} ({m['channel']}) | Clean N2: {m['clean_n2_minutes']} min")
    print("=" * 78)
    print(" [1] SAMPLE-LEVEL (Point-by-Point on Clean N2 vs. YASA)")
    print(f"     Custom:  Prec: {s['precision']*100:5.1f}% | Rec: {s['recall']*100:5.1f}% | F1: {s['f1']:.3f} | κ: {s['cohen_kappa']:.3f} | MCC: {s['mcc']:.3f}")
    print(f"     Bridged: Prec: {sb['precision']*100:5.1f}% | Rec: {sb['recall']*100:5.1f}% | F1: {sb['f1']:.3f} | κ: {sb['cohen_kappa']:.3f} | MCC: {sb['mcc']:.3f}")
    print("-" * 78)
    print(f" [2] EVENT-LEVEL (1-to-1 Greedy Matching @ IoU >= {e['iou_threshold']})")
    print(f"     Counts:  Custom={e['n_custom']} ({m['custom_density_per_min']}/min) | Bridged={eb['n_custom']} ({m['bridged_density_per_min']}/min) | YASA={e['n_yasa']} ({m['yasa_density_per_min']}/min)")
    print(f"     Custom:  TP={e['tp']:3d} | FP={e['fp']:3d} | FN={e['fn']:3d} | Prec={e['precision']*100:5.1f}% | Rec={e['recall']*100:5.1f}% | F1={e['f1']:.3f} | IoU={e['mean_iou']:.3f}")
    print(f"     Bridged: TP={eb['tp']:3d} | FP={eb['fp']:3d} | FN={eb['fn']:3d} | Prec={eb['precision']*100:5.1f}% | Rec={eb['recall']*100:5.1f}% | F1={eb['f1']:.3f} | IoU={eb['mean_iou']:.3f}")
    print("-" * 78)
    if b and bb:
        print(" [3] BOUNDARY PRECISION (Method - YASA on Matched Spindles)")
        print(f"     Custom  Onset: {b['onset_error']['mean_ms']:+6.1f} ± {b['onset_error']['std_ms']:.1f} ms | Offset: {b['offset_error']['mean_ms']:+6.1f} ± {b['offset_error']['std_ms']:.1f} ms | Dur: {b['duration_error']['mean_ms']:+6.1f} ms")
        print(f"     Bridged Onset: {bb['onset_error']['mean_ms']:+6.1f} ± {bb['onset_error']['std_ms']:.1f} ms | Offset: {bb['offset_error']['mean_ms']:+6.1f} ± {bb['offset_error']['std_ms']:.1f} ms | Dur: {bb['duration_error']['mean_ms']:+6.1f} ms")
        print("-" * 78)
    st = report["stage_level"]
    print(f" [6] SPINDLES PER SLEEP STAGE (Custom = {st['custom_thresh_uv']} µV, Peak = {st['custom_high_thresh_uv']} µV)")
    for row in st["stages"]:
        print(
            f"     {row['stage']:<5} {row['clean_minutes']:6.1f} min | "
            f"Custom {row['n_custom']:4d} ({row['custom_density']:.2f}/min) | "
            f"Bridged {row['n_bridged']:4d} ({row['bridged_density']:.2f}/min) | "
            f"YASA {row['n_yasa']:4d} ({row['yasa_density']:.2f}/min)"
        )
    print("=" * 78)

    reports_dir = REPORTS_DIR
    out_path = (reports_dir / "spindle_comparison_report.json") if reports_dir.exists() else (Path(__file__).resolve().parent / "spindle_comparison_report.json")
    with open(out_path, "w") as fp:
        json.dump(report, fp, indent=2)
    print(f"Saved detailed benchmark data to {out_path}")
