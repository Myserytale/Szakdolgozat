"""
Export Compact Beat-by-Beat ECG Morphology & Duration Features to CSV
=====================================================================
Produces one beat-level CSV per EDF recording in `outputs/ecg_morphology_csv/`
with `R_peak_s` as the single beat-time column, paired with amplitudes/levels
(mV) and durations/intervals (ms) across the complete P-PR-Q-QRS-J-ST-T-U-TP
cardiac cycle.

Key processing steps
--------------------
1. Diagnostic filtering: zero-phase 0.05-40 Hz Butterworth bandpass + 50 Hz
   IIR notch (preserves true Q/R/S/J/ST/T/U morphology without boxcar blurring),
   while NeuroKit2's cleaned signal is used for robust R-peak detection.
2. Physiological polarity alignment: evaluates both +1 and -1 polarities across
   multi-window median beats using upright P-wave, upright early T-wave, and
   Q-vs-S depth asymmetry (preventing polarity flips on equiphasic RS complexes).
3. Hybrid beat delineation:
   - R-peaks refined onto the exact local maximum of the diagnostic signal.
   - Slope-based, physiologically bounded Q-peak, QRS onset, S-peak, and
     J-point (QRS offset) extraction (avoiding NeuroKit2 DWT drift of R_onset
     into the P wave or S_peak into the T wave).
   - NeuroKit2 DWT P-wave and T-wave boundaries with strict physiological
     ordering and duration checks.
   - Custom post-T U-wave detector on a 15 Hz low-passed trace requiring a
     distinct interior local maximum with physiological prominence and width
     (NaN when no clear U wave is present).
   - Beat-to-beat PR segment, TP segment, QT, Bazett QTc, and RR intervals.

Directory structure
-------------------
  outputs/ecg_morphology_csv/
    └── BB0008_SP2.csv ... BB0009_SP8.csv
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import warnings

import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, iirnotch

from initial_edf_parsing.core.constants import ECG_CHANNEL, STAGE_NAMES
from initial_edf_parsing.core.paths import (
    DATA_DIR,
    ECG_MORPHOLOGY_CSV_DIR,
    HYPART_DIR,
    PROJECT_ROOT,
)
from initial_edf_parsing.core.reading_working import (
    edf_files,
    load_hypart,
    read_edf,
)

MORPHOLOGY_CSV_COLUMNS: list[str] = [
    # Beat time anchor & sleep stage
    "R_peak_s",
    "sleep_stage",
    "stage_code",
    # Wave & segment amplitudes / levels (mV)
    "P_mV",
    "PR_mV",
    "Q_mV",
    "R_mV",
    "S_mV",
    "QRS_mV",
    "J_mV",
    "ST_mV",
    "T_mV",
    "U_mV",
    "TP_mV",
    # Intervals & wave/segment durations (ms)
    "RR_ms",
    "P_dur_ms",
    "PR_interval_ms",
    "PR_seg_ms",
    "Q_dur_ms",
    "QRS_dur_ms",
    "ST_dur_ms",
    "T_dur_ms",
    "QT_ms",
    "QTc_ms",
    "U_dur_ms",
    "TP_dur_ms",
]


def filter_ecg_diagnostic(
    ecg_raw: np.ndarray,
    fs: int,
    lowcut_hz: float = 0.05,
    highcut_hz: float = 40.0,
    notch_hz: float = 50.0,
) -> np.ndarray:
    """Zero-phase diagnostic ECG bandpass (0.05-40 Hz) + mains notch (50 Hz)."""
    x = np.asarray(ecg_raw, dtype=np.float64)
    if x.size < 32:
        return x.copy()
    nyq = 0.5 * float(fs)
    b_hp, a_hp = butter(2, lowcut_hz / nyq, btype="high")
    b_lp, a_lp = butter(4, min(highcut_hz, nyq * 0.95) / nyq, btype="low")
    x = filtfilt(b_hp, a_hp, x)
    x = filtfilt(b_lp, a_lp, x)
    if 0.0 < notch_hz < nyq * 0.98:
        b_n, a_n = iirnotch(notch_hz, 30.0, float(fs))
        x = filtfilt(b_n, a_n, x)
    return x


def detect_physiological_polarity(
    ecg_detect: np.ndarray,
    ecg_diag: np.ndarray,
    fs: int,
) -> float:
    """Chooses +1.0 or -1.0 lead polarity using upright P/T and Q-vs-S morphology."""
    n = len(ecg_detect)
    if n < 10 * fs:
        return 1.0

    win = int(60 * fs)
    fracs = (0.12, 0.25, 0.38, 0.50, 0.62, 0.75, 0.88)
    pre = int(round(0.25 * fs))
    post = int(round(0.55 * fs))
    rad = int(round(0.015 * fs))
    t_ms = (np.arange(-pre, post, dtype=np.float64) / float(fs)) * 1000.0

    base_mask = (t_ms >= -240.0) & (t_ms <= -195.0)
    p_mask = (t_ms >= -205.0) & (t_ms <= -75.0)
    q_mask = (t_ms >= -45.0) & (t_ms <= -8.0)
    s_mask = (t_ms >= 8.0) & (t_ms <= 55.0)
    t1_mask = (t_ms >= 150.0) & (t_ms <= 310.0)

    scores: dict[float, float] = {}
    for sign in (1.0, -1.0):
        beats: list[np.ndarray] = []
        for fr in fracs:
            center = int(fr * n)
            s0 = max(0, center - win // 2)
            s1 = min(n, center + win // 2)
            if s1 - s0 < 10 * fs:
                continue
            seg_det = ecg_detect[s0:s1] * sign
            seg_dia = ecg_diag[s0:s1] * sign
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, info = nk.ecg_peaks(seg_det, sampling_rate=fs, method="neurokit")
            rp = np.asarray(info.get("ECG_R_Peaks", []), dtype=np.int64)
            for r in rp:
                if r - pre < rad or r + post >= len(seg_dia) - rad:
                    continue
                r_ref = int(r - rad + np.argmax(seg_dia[r - rad : r + rad + 1]))
                if r_ref - pre >= 0 and r_ref + post < len(seg_dia):
                    beats.append(seg_dia[r_ref - pre : r_ref + post])
        if not beats:
            scores[sign] = -1e9
            continue

        arr = np.asarray(beats, dtype=np.float64)
        r_vals = arr[:, pre]
        lo, hi = np.percentile(r_vals, [15, 85])
        keep = (r_vals >= lo) & (r_vals <= hi)
        med = np.median(arr[keep] if np.any(keep) else arr, axis=0)

        base = float(np.median(med[base_mask]))
        r_amp = max(float(med[pre] - base), 1e-6)
        p_seg = med[p_mask] - base
        p_ext = float(p_seg[int(np.argmax(np.abs(p_seg)))])
        q_depth = max(0.0, base - float(np.min(med[q_mask])))
        s_depth = max(0.0, base - float(np.min(med[s_mask])))
        t1_mean = float(np.mean(med[t1_mask] - base))

        scores[sign] = (
            (p_ext / r_amp)
            + 1.5 * (t1_mean / r_amp)
            + 0.5 * ((s_depth - q_depth) / r_amp)
        )

    return 1.0 if scores[1.0] >= scores[-1.0] else -1.0


def _map_dwt_points_to_beats(
    raw_vals,
    rpeaks_local: np.ndarray,
    side: str,
    max_dist_samp: int,
) -> np.ndarray:
    """Maps NeuroKit2 DWT fiducials to their owning R-peak by timestamp.

    Immune to NeuroKit2's occasional off-by-one list shortening near chunk edges.
    - `side == "before"` (P points): maps each point `x` to the first R-peak strictly
      after `x` within `(0, max_dist_samp]`, keeping the closest point if multiple hit.
    - `side == "after"` (T points): maps each point `x` to the last R-peak strictly
      before `x` within `(0, max_dist_samp]`.
    """
    n_beats = len(rpeaks_local)
    out = np.full(n_beats, np.nan, dtype=np.float64)
    if raw_vals is None or n_beats == 0:
        return out
    arr = np.asarray(raw_vals, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return out

    if side == "before":
        idx = np.searchsorted(rpeaks_local, arr, side="right")
        valid = idx < n_beats
        idx = idx[valid]
        pts = arr[valid]
        dist = rpeaks_local[idx] - pts
        ok = (dist > 0.0) & (dist <= float(max_dist_samp))
        for b_i, pt in zip(idx[ok], pts[ok]):
            # Prefer the point closest to (but before) R if multiple map to same beat
            if np.isnan(out[b_i]) or pt > out[b_i]:
                out[b_i] = pt
    else:
        idx = np.searchsorted(rpeaks_local, arr, side="left") - 1
        valid = idx >= 0
        idx = idx[valid]
        pts = arr[valid]
        dist = pts - rpeaks_local[idx]
        ok = (dist > 0.0) & (dist <= float(max_dist_samp))
        for b_i, pt in zip(idx[ok], pts[ok]):
            if np.isnan(out[b_i]) or pt < out[b_i]:
                out[b_i] = pt
    return out


def extract_ecg_morphology(
    ecg_raw: np.ndarray,
    fs: int,
    hypnogram: np.ndarray,
    dwt_chunk_sec: float = 1800.0,
) -> tuple[pd.DataFrame, float]:
    """Extracts compact beat-by-beat ECG morphology amplitudes and durations.

    Parameters
    ----------
    ecg_raw : np.ndarray
        Raw 1D ECG signal in mV.
    fs : int
        Sampling rate in Hz.
    hypnogram : np.ndarray
        Sample-aligned integer sleep-stage hypnogram.
    dwt_chunk_sec : float, optional
        Duration (seconds) of chunks used for NeuroKit2 DWT P/T delineation
        to keep peak memory modest on full-night recordings (default: 1800 s).

    Returns
    -------
    tuple[pd.DataFrame, float]
        `(morphology_df, polarity)` where `polarity` is +1.0 or -1.0.
    """
    raw = np.asarray(ecg_raw, dtype=np.float64)
    n_samples = len(raw)
    if n_samples < 10 * fs:
        return pd.DataFrame(columns=MORPHOLOGY_CSV_COLUMNS), 1.0

    fs_f = float(fs)
    ms_to_samp = lambda ms: int(round(ms * fs_f / 1000.0))

    ecg_detect = np.asarray(
        nk.ecg_clean(raw, sampling_rate=fs, method="neurokit"), dtype=np.float64
    )
    ecg_diag = filter_ecg_diagnostic(raw, fs)
    polarity = detect_physiological_polarity(ecg_detect, ecg_diag, fs)

    sig_det = ecg_detect * polarity
    sig_dia = ecg_diag * polarity

    # 15 Hz zero-phase low-pass for smooth P/T/U peak & prominence finding
    b_sm, a_sm = butter(3, min(15.0, 0.45 * fs_f) / (0.5 * fs_f), btype="low")
    sig_sm = filtfilt(b_sm, a_sm, sig_dia)
    dy = np.gradient(sig_dia)
    dy_sm = np.gradient(sig_sm)

    # Detect R-peaks on NeuroKit2 cleaned signal and refine to exact apex on sig_dia
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, info = nk.ecg_peaks(sig_det, sampling_rate=fs, method="neurokit")
    rp_raw = np.asarray(info.get("ECG_R_Peaks", []), dtype=np.int64).ravel()
    if rp_raw.size == 0:
        return pd.DataFrame(columns=MORPHOLOGY_CSV_COLUMNS), polarity

    rad = ms_to_samp(15.0)
    rp_refined = np.empty_like(rp_raw)
    for k, r in enumerate(rp_raw):
        lo = max(0, int(r) - rad)
        hi = min(n_samples, int(r) + rad + 1)
        rp_refined[k] = lo + int(np.argmax(sig_dia[lo:hi]))
    rpeaks = np.unique(rp_refined)
    n_beats = len(rpeaks)

    # Delineate P and T boundaries via NeuroKit2 DWT in overlapping chunks to limit RAM
    p_on_nk = np.full(n_beats, np.nan, dtype=np.float64)
    p_pk_nk = np.full(n_beats, np.nan, dtype=np.float64)
    p_off_nk = np.full(n_beats, np.nan, dtype=np.float64)
    t_on_nk = np.full(n_beats, np.nan, dtype=np.float64)
    t_pk_nk = np.full(n_beats, np.nan, dtype=np.float64)
    t_off_nk = np.full(n_beats, np.nan, dtype=np.float64)

    chunk_len = max(int(dwt_chunk_sec * fs_f), 300 * fs)
    pad_len = int(5 * fs)
    edge_margin = int(round(0.8 * fs_f))
    max_p_dist = ms_to_samp(350.0)
    max_t_dist = ms_to_samp(560.0)
    for c_start in range(0, n_samples, chunk_len):
        c_end = min(n_samples, c_start + chunk_len)
        w_start = max(0, c_start - pad_len)
        w_end = min(n_samples, c_end + pad_len)

        # Keep interior beats away from window edges when calling nk.ecg_delineate
        win_lo = w_start + (edge_margin if w_start > 0 else 0)
        win_hi = w_end - (edge_margin if w_end < n_samples else 0)
        in_win = np.flatnonzero((rpeaks >= win_lo) & (rpeaks < win_hi))
        if in_win.size < 4:
            continue
        rp_local = rpeaks[in_win] - w_start
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, waves = nk.ecg_delineate(
                sig_det[w_start:w_end], rp_local, sampling_rate=fs, method="dwt"
            )
        # Keep only beats whose R-peak belongs to the core [c_start, c_end) range
        core_mask = (rpeaks[in_win] >= c_start) & (rpeaks[in_win] < c_end)
        core_global = in_win[core_mask]
        if core_global.size == 0:
            continue
        for dst, key, side, max_d in (
            (p_on_nk, "ECG_P_Onsets", "before", max_p_dist),
            (p_pk_nk, "ECG_P_Peaks", "before", max_p_dist),
            (p_off_nk, "ECG_P_Offsets", "before", max_p_dist),
            (t_on_nk, "ECG_T_Onsets", "after", max_t_dist),
            (t_pk_nk, "ECG_T_Peaks", "after", max_t_dist),
            (t_off_nk, "ECG_T_Offsets", "after", max_t_dist),
        ):
            mapped = _map_dwt_points_to_beats(waves.get(key), rp_local, side, max_d)
            dst[core_global] = mapped[core_mask] + float(w_start)

    # Pre-allocate output arrays
    P_mV = np.full(n_beats, np.nan, dtype=np.float64)
    PR_mV = np.full(n_beats, np.nan, dtype=np.float64)
    Q_mV = np.full(n_beats, np.nan, dtype=np.float64)
    R_mV = np.full(n_beats, np.nan, dtype=np.float64)
    S_mV = np.full(n_beats, np.nan, dtype=np.float64)
    QRS_mV = np.full(n_beats, np.nan, dtype=np.float64)
    J_mV = np.full(n_beats, np.nan, dtype=np.float64)
    ST_mV = np.full(n_beats, np.nan, dtype=np.float64)
    T_mV = np.full(n_beats, np.nan, dtype=np.float64)
    U_mV = np.full(n_beats, np.nan, dtype=np.float64)
    TP_mV = np.full(n_beats, np.nan, dtype=np.float64)

    RR_ms = np.full(n_beats, np.nan, dtype=np.float64)
    if n_beats >= 2:
        RR_ms[1:] = np.diff(rpeaks) / fs_f * 1000.0

    P_dur_ms = np.full(n_beats, np.nan, dtype=np.float64)
    PR_interval_ms = np.full(n_beats, np.nan, dtype=np.float64)
    PR_seg_ms = np.full(n_beats, np.nan, dtype=np.float64)
    Q_dur_ms = np.full(n_beats, np.nan, dtype=np.float64)
    QRS_dur_ms = np.full(n_beats, np.nan, dtype=np.float64)
    ST_dur_ms = np.full(n_beats, np.nan, dtype=np.float64)
    T_dur_ms = np.full(n_beats, np.nan, dtype=np.float64)
    QT_ms = np.full(n_beats, np.nan, dtype=np.float64)
    QTc_ms = np.full(n_beats, np.nan, dtype=np.float64)
    U_dur_ms = np.full(n_beats, np.nan, dtype=np.float64)
    TP_dur_ms = np.full(n_beats, np.nan, dtype=np.float64)

    # Pre-convert frequently used sample offsets
    s_8ms = ms_to_samp(8.0)
    s_12ms = ms_to_samp(12.0)
    s_15ms = ms_to_samp(15.0)
    s_20ms = ms_to_samp(20.0)
    s_25ms = ms_to_samp(25.0)
    s_35ms = ms_to_samp(35.0)
    s_40ms = ms_to_samp(40.0)
    s_45ms = ms_to_samp(45.0)
    s_50ms = ms_to_samp(50.0)
    s_55ms = ms_to_samp(55.0)
    s_60ms = ms_to_samp(60.0)
    s_65ms = ms_to_samp(65.0)
    s_80ms = ms_to_samp(80.0)
    s_85ms = ms_to_samp(85.0)
    s_95ms = ms_to_samp(95.0)
    s_120ms = ms_to_samp(120.0)
    s_150ms = ms_to_samp(150.0)
    s_180ms = ms_to_samp(180.0)
    s_200ms = ms_to_samp(200.0)
    s_220ms = ms_to_samp(220.0)
    s_280ms = ms_to_samp(280.0)
    s_450ms = ms_to_samp(450.0)

    # Store validated per-beat P_onset and T_offset so TP & U can link cleanly across consecutive beats
    valid_p_on = np.full(n_beats, -1, dtype=np.int64)
    valid_t_off = np.full(n_beats, -1, dtype=np.int64)

    for i in range(n_beats):
        r = int(rpeaks[i])
        if r < s_85ms or r + s_95ms >= n_samples:
            continue

        # 1. QRS onset & Q wave (slope-bounded around R upstroke)
        u_lo = max(0, r - s_35ms)
        up_slice = dy[u_lo : r + 1]
        max_up = float(np.max(up_slice)) if up_slice.size else 0.0
        if max_up <= 0.0:
            continue

        peak_up_idx = u_lo + int(np.argmax(up_slice))
        back_lim = max(0, r - s_65ms)
        r_foot = peak_up_idx
        while r_foot > back_lim and dy[r_foot] > 0.08 * max_up:
            r_foot -= 1

        pre_lo = max(0, r - s_85ms)
        pre_hi = max(pre_lo + 1, r - s_50ms)
        pre_base = float(np.median(sig_dia[pre_lo:pre_hi]))
        r_height = float(sig_dia[r] - pre_base)
        if r_height < 0.015:
            # Flatline or severe signal dropout; keep R_peak_s and RR_ms only
            continue

        q_lo = max(1, r - s_55ms)
        q_hi = min(r - s_8ms, r_foot + 3)
        q_idx = -1
        q_dur_val = np.nan
        qrs_on = r_foot

        if q_hi > q_lo + 1:
            q_seg = sig_dia[q_lo : q_hi + 1]
            local_min = q_lo + int(np.argmin(q_seg))
            q_depth = pre_base - float(sig_dia[local_min])
            is_local_trough = (
                local_min > q_lo
                and local_min < q_hi
                and sig_dia[local_min] <= sig_dia[local_min - 1]
                and sig_dia[local_min] <= sig_dia[local_min + 1]
            )
            if is_local_trough and q_depth >= max(0.005, 0.025 * r_height):
                # Walk continuously backward strictly along the Q downstroke (dy <= 0)
                # so QRS_onset never jumps across the PR segment into the P-wave downstroke.
                p_off_bound = (
                    int(round(p_off_nk[i]))
                    if np.isfinite(p_off_nk[i]) and p_off_nk[i] < local_min
                    else 0
                )
                q_back_lim = max(0, max(r - s_65ms, p_off_bound))
                q_on = local_min - 1
                while q_on > q_back_lim and dy[q_on] <= 0.0:
                    q_on -= 1
                # Tighten onset to where downward slope exceeds 10% of Q's own max downstroke
                if q_on < local_min - 1:
                    q_dn = -dy[q_on : local_min + 1]
                    max_q_dn = float(np.max(q_dn))
                    if max_q_dn > 0.0:
                        pk_dn = q_on + int(np.argmax(q_dn))
                        k_on = pk_dn
                        while k_on > q_on and (-dy[k_on]) > 0.10 * max_q_dn:
                            k_on -= 1
                        q_on = k_on
                q_end = local_min
                while q_end < r and sig_dia[q_end] < pre_base:
                    q_end += 1
                q_dur = (q_end - q_on) / fs_f * 1000.0
                if 8.0 <= q_dur <= 65.0:
                    q_idx = local_min
                    qrs_on = q_on
                    q_dur_val = q_dur

        # 2. S peak & J point (QRS offset)
        s_lo = r + s_8ms
        s_hi = min(n_samples - 2, r + s_65ms)
        if s_hi <= s_lo:
            continue
        s_idx = s_lo + int(np.argmin(sig_dia[s_lo : s_hi + 1]))

        j_hi = min(n_samples - 2, min(s_idx + s_55ms, r + s_95ms))
        s_up_hi = min(j_hi, s_idx + s_45ms)
        if s_up_hi <= s_idx + 1:
            continue
        s_up_slopes = dy[s_idx : s_up_hi + 1]
        max_s_up = float(np.max(s_up_slopes))
        if max_s_up <= 0.0:
            continue
        pk_s_up = s_idx + int(np.argmax(s_up_slopes))
        j_idx = pk_s_up
        while j_idx < j_hi and dy[j_idx] > 0.10 * max_s_up:
            j_idx += 1

        qrs_dur = (j_idx - qrs_on) / fs_f * 1000.0
        if not (40.0 <= qrs_dur <= 180.0):
            continue
        QRS_dur_ms[i] = qrs_dur
        if q_idx >= 0:
            Q_dur_ms[i] = q_dur_val

        # 3. Validate P wave from NeuroKit2 DWT
        p_ok = False
        p_on_i = p_pk_i = p_off_i = -1
        if (
            np.isfinite(p_on_nk[i])
            and np.isfinite(p_pk_nk[i])
            and np.isfinite(p_off_nk[i])
        ):
            p_on_i = int(round(p_on_nk[i]))
            p_pk_i = int(round(p_pk_nk[i]))
            p_off_i = int(round(p_off_nk[i]))
            if p_on_i >= 0 and p_off_i < n_samples:
                if p_off_i > qrs_on and p_off_i <= qrs_on + s_15ms:
                    p_off_i = qrs_on
                pl = max(p_on_i, p_pk_i - s_15ms)
                ph = min(p_off_i, p_pk_i + s_15ms)
                if ph > pl:
                    p_pk_i = pl + int(np.argmax(sig_sm[pl : ph + 1]))
                p_dur = (p_off_i - p_on_i) / fs_f * 1000.0
                pr_int = (qrs_on - p_on_i) / fs_f * 1000.0
                pr_seg = (qrs_on - p_off_i) / fs_f * 1000.0
                if (
                    p_on_i < p_pk_i < p_off_i <= qrs_on
                    and 30.0 <= p_dur <= 180.0
                    and 65.0 <= pr_int <= 320.0
                    and 0.0 <= pr_seg <= 180.0
                ):
                    p_ok = True
                    valid_p_on[i] = p_on_i
                    P_dur_ms[i] = p_dur
                    PR_interval_ms[i] = pr_int
                    PR_seg_ms[i] = pr_seg

        # 4. Beat isoelectric baseline (PR segment if >= 12 ms, else pre-QRS window)
        if p_ok and (qrs_on - p_off_i) >= s_12ms:
            base = float(np.median(sig_dia[p_off_i : qrs_on + 1]))
            PR_mV[i] = base
        else:
            b_lo = max(0, qrs_on - s_25ms)
            base = float(np.median(sig_dia[b_lo : qrs_on + 1]))
            if p_ok:
                PR_mV[i] = float(np.median(sig_dia[p_off_i : qrs_on + 1]))

        r_amp = float(sig_dia[r] - base)
        s_amp = float(sig_dia[s_idx] - base)
        R_mV[i] = r_amp
        S_mV[i] = s_amp
        if q_idx >= 0:
            q_amp = float(sig_dia[q_idx] - base)
            Q_mV[i] = q_amp
            min_qs = min(q_amp, s_amp)
        else:
            min_qs = min(0.0, s_amp)
        QRS_mV[i] = r_amp - min_qs
        J_mV[i] = float(sig_dia[j_idx] - base)

        if p_ok:
            p_base = 0.5 * (float(sig_dia[p_on_i]) + float(sig_dia[p_off_i]))
            P_mV[i] = float(sig_dia[p_pk_i] - p_base)

        # 5. Validate ST segment & T wave from NeuroKit2 DWT, with smooth-signal fallback
        t_valid = False
        t_on_i = t_pk_i = t_off_i = -1
        if (
            np.isfinite(t_on_nk[i])
            and np.isfinite(t_pk_nk[i])
            and np.isfinite(t_off_nk[i])
        ):
            cand_on = int(round(t_on_nk[i]))
            cand_pk = int(round(t_pk_nk[i]))
            cand_off = int(round(t_off_nk[i]))
            if cand_on >= 0 and cand_off < n_samples:
                if cand_on < j_idx and cand_on >= j_idx - s_15ms:
                    cand_on = j_idx
                tl = max(cand_on, cand_pk - s_20ms)
                th = min(cand_off, cand_pk + s_20ms)
                if th > tl:
                    cand_pk = tl + int(np.argmax(sig_sm[tl : th + 1]))

                st_dur = (cand_on - j_idx) / fs_f * 1000.0
                t_dur = (cand_off - cand_on) / fs_f * 1000.0
                qt = (cand_off - qrs_on) / fs_f * 1000.0
                if (
                    j_idx <= cand_on < cand_pk < cand_off
                    and cand_pk >= r + s_150ms
                    and 0.0 <= st_dur <= 250.0
                    and 80.0 <= t_dur <= 320.0
                    and 220.0 <= qt <= 620.0
                ):
                    t_valid = True
                    t_on_i, t_pk_i, t_off_i = cand_on, cand_pk, cand_off

        if not t_valid:
            # Fallback T-wave detector on 15 Hz smoothed diagnostic ECG when DWT latches
            # onto an ST-segment shoulder or drops a low-amplitude positional T wave.
            next_r_lim = (
                int(rpeaks[i + 1]) - s_180ms
                if i + 1 < n_beats
                else n_samples - 2
            )
            t_srch_lo = max(j_idx + s_80ms, r + s_150ms)
            t_srch_hi = min(r + s_450ms, next_r_lim, n_samples - s_60ms)
            if t_srch_hi > t_srch_lo + s_40ms:
                cand_pk = t_srch_lo + int(np.argmax(sig_sm[t_srch_lo:t_srch_hi]))
                # Find T_offset on the downstroke after cand_pk
                dn_hi = min(cand_pk + s_200ms, next_r_lim + s_60ms, n_samples - 2)
                if dn_hi > cand_pk + s_40ms:
                    dn_slopes = -dy_sm[cand_pk:dn_hi]
                    max_dn = float(np.max(dn_slopes))
                    t_drop = float(sig_sm[cand_pk] - np.min(sig_sm[cand_pk:dn_hi]))
                    if max_dn > 0.0 and t_drop >= 0.020:
                        pk_dn = cand_pk + int(np.argmax(dn_slopes))
                        cand_off = pk_dn
                        while cand_off < dn_hi - 1 and (-dy_sm[cand_off]) > 0.12 * max_dn:
                            cand_off += 1
                        # Find T_onset before cand_pk (between j_idx and cand_pk - 20ms)
                        up_lo = j_idx + s_20ms
                        up_hi = cand_pk - s_20ms
                        if up_hi > up_lo:
                            up_slopes = dy_sm[up_lo:cand_pk]
                            max_t_up = float(np.max(up_slopes))
                            if max_t_up > 0.0:
                                pk_up = up_lo + int(np.argmax(up_slopes))
                                cand_on = pk_up
                                while cand_on > up_lo and dy_sm[cand_on] > 0.15 * max_t_up:
                                    cand_on -= 1
                            else:
                                cand_on = up_lo + int(np.argmin(sig_sm[up_lo:up_hi]))
                            st_dur = (cand_on - j_idx) / fs_f * 1000.0
                            t_dur = (cand_off - cand_on) / fs_f * 1000.0
                            qt = (cand_off - qrs_on) / fs_f * 1000.0
                            if (
                                j_idx <= cand_on < cand_pk < cand_off
                                and 0.0 <= st_dur <= 250.0
                                and 80.0 <= t_dur <= 320.0
                                and 220.0 <= qt <= 620.0
                            ):
                                t_valid = True
                                t_on_i, t_pk_i, t_off_i = cand_on, cand_pk, cand_off

        if t_valid:
            valid_t_off[i] = t_off_i
            ST_dur_ms[i] = (t_on_i - j_idx) / fs_f * 1000.0
            T_dur_ms[i] = (t_off_i - t_on_i) / fs_f * 1000.0
            qt = (t_off_i - qrs_on) / fs_f * 1000.0
            QT_ms[i] = qt
            if np.isfinite(RR_ms[i]) and 300.0 <= RR_ms[i] <= 2000.0:
                qtc = qt / np.sqrt(RR_ms[i] / 1000.0)
                if 250.0 <= qtc <= 650.0:
                    QTc_ms[i] = qtc
            T_mV[i] = float(sig_dia[t_pk_i] - base)
            # ST level at J+60 ms (or midpoint of [J, T_onset] if ST < 60 ms)
            if (t_on_i - j_idx) >= s_60ms:
                st_pt = j_idx + s_60ms
            else:
                st_pt = (j_idx + t_on_i) // 2
            ST_mV[i] = float(sig_dia[st_pt] - base)

    # 6. Second pass: TP segment & post-T U wave (linking beat i T_offset -> beat i+1 P_onset)
    for i in range(n_beats - 1):
        t_off_i = int(valid_t_off[i])
        next_p_on = int(valid_p_on[i + 1])
        if t_off_i < 0 or next_p_on < 0:
            continue
        rr_next = (rpeaks[i + 1] - rpeaks[i]) / fs_f * 1000.0
        if not (300.0 <= rr_next <= 2000.0):
            continue
        if next_p_on < t_off_i or next_p_on >= rpeaks[i + 1]:
            continue

        tp_dur = (next_p_on - t_off_i) / fs_f * 1000.0
        TP_dur_ms[i] = tp_dur

        span = next_p_on - t_off_i
        if span >= 4:
            pad = int(0.2 * span)
            TP_mV[i] = float(
                np.median(sig_dia[t_off_i + pad : max(t_off_i + pad + 1, next_p_on - pad)])
            )

        # Custom post-T U-wave detector on 15 Hz smoothed signal
        u_lo = t_off_i + s_20ms
        u_hi = min(t_off_i + s_280ms, next_p_on - s_15ms)
        if u_hi - u_lo >= s_80ms:
            u_win = sig_sm[u_lo:u_hi]
            t_ref = max(abs(T_mV[i]) if np.isfinite(T_mV[i]) else 0.05, 0.03)
            min_prom = max(0.015, 0.08 * t_ref)
            max_prom = 0.60 * t_ref
            pks, props = find_peaks(
                u_win,
                prominence=(min_prom, max_prom),
                width=(s_35ms, s_220ms),
            )
            if pks.size > 0:
                best_k = int(np.argmax(props["prominences"]))
                u_pk = u_lo + int(pks[best_k])
                u_on = u_lo + int(props["left_bases"][best_k])
                u_off = u_lo + int(props["right_bases"][best_k])
                u_dur = (u_off - u_on) / fs_f * 1000.0
                if 40.0 <= u_dur <= 260.0:
                    U_dur_ms[i] = u_dur
                    u_base = 0.5 * (float(sig_sm[u_on]) + float(sig_sm[u_off]))
                    U_mV[i] = float(sig_sm[u_pk] - u_base)

    hyp_idx = np.clip(rpeaks, 0, len(hypnogram) - 1)
    stage_codes = hypnogram[hyp_idx].astype(np.int16)
    stage_labels = [STAGE_NAMES.get(int(c), str(int(c))) for c in stage_codes]

    df = pd.DataFrame(
        {
            "R_peak_s": np.round(rpeaks / fs_f, 6),
            "sleep_stage": stage_labels,
            "stage_code": stage_codes,
            "P_mV": np.round(P_mV, 5),
            "PR_mV": np.round(PR_mV, 5),
            "Q_mV": np.round(Q_mV, 5),
            "R_mV": np.round(R_mV, 5),
            "S_mV": np.round(S_mV, 5),
            "QRS_mV": np.round(QRS_mV, 5),
            "J_mV": np.round(J_mV, 5),
            "ST_mV": np.round(ST_mV, 5),
            "T_mV": np.round(T_mV, 5),
            "U_mV": np.round(U_mV, 5),
            "TP_mV": np.round(TP_mV, 5),
            "RR_ms": np.round(RR_ms, 2),
            "P_dur_ms": np.round(P_dur_ms, 2),
            "PR_interval_ms": np.round(PR_interval_ms, 2),
            "PR_seg_ms": np.round(PR_seg_ms, 2),
            "Q_dur_ms": np.round(Q_dur_ms, 2),
            "QRS_dur_ms": np.round(QRS_dur_ms, 2),
            "ST_dur_ms": np.round(ST_dur_ms, 2),
            "T_dur_ms": np.round(T_dur_ms, 2),
            "QT_ms": np.round(QT_ms, 2),
            "QTc_ms": np.round(QTc_ms, 2),
            "U_dur_ms": np.round(U_dur_ms, 2),
            "TP_dur_ms": np.round(TP_dur_ms, 2),
        },
        columns=MORPHOLOGY_CSV_COLUMNS,
    )
    return df, polarity


def export_ecg_morphology_for_recording(
    edf_name: str,
    channel: str = ECG_CHANNEL,
    overwrite: bool = True,
    quiet: bool = False,
) -> tuple[Path, int, float]:
    """Exports beat-level ECG morphology CSV for one EDF recording."""
    stem = Path(edf_name).stem
    ECG_MORPHOLOGY_CSV_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = ECG_MORPHOLOGY_CSV_DIR / f"{stem}.csv"
    if not overwrite and out_csv.exists():
        with open(out_csv, "r", encoding="utf-8") as f:
            n_beats = max(0, sum(1 for _ in f) - 1)
        return out_csv, n_beats, float("nan")

    edf_data = read_edf(DATA_DIR / edf_name, channels=[channel])
    ecg_raw = np.asarray(edf_data["signals"][channel], dtype=np.float64)
    fs = int(edf_data["sample_rates"][0])
    hypnogram, _, _ = load_hypart(HYPART_DIR / f"{stem}.hypart")

    df, polarity = extract_ecg_morphology(ecg_raw=ecg_raw, fs=fs, hypnogram=hypnogram)
    df.to_csv(out_csv, index=False)
    if not quiet:
        print(
            f"Saved {len(df):6d} beats (polarity={polarity:+.0f}) from {edf_name} "
            f"-> {out_csv.relative_to(PROJECT_ROOT)}"
        )
    return out_csv, len(df), polarity


def _export_worker(task: tuple[str, str, bool]) -> tuple[str, Path, int, float]:
    edf_name, channel, overwrite = task
    out_csv, n_beats, polarity = export_ecg_morphology_for_recording(
        edf_name, channel=channel, overwrite=overwrite, quiet=True
    )
    return edf_name, out_csv, n_beats, polarity


def export_all_recordings(
    files: list[str] | None = None,
    channel: str = ECG_CHANNEL,
    overwrite: bool = True,
    workers: int | None = None,
) -> None:
    """Exports beat-level ECG morphology CSVs across all (or selected) EDFs."""
    if files:
        target_names = [f if f.endswith(".edf") else f"{f}.edf" for f in files]
    else:
        target_names = [p.name for p in edf_files]

    n_workers = (
        min(3, os.cpu_count() or 1) if workers is None else max(1, int(workers))
    )
    if n_workers <= 1 or len(target_names) <= 1:
        for edf_name in target_names:
            export_ecg_morphology_for_recording(
                edf_name, channel=channel, overwrite=overwrite
            )
        return

    tasks = [(edf_name, channel, overwrite) for edf_name in target_names]
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for edf_name, out_csv, n_beats, polarity in pool.map(_export_worker, tasks):
            pol_str = f"{polarity:+.0f}" if np.isfinite(polarity) else "skip"
            print(
                f"Saved {n_beats:6d} beats (polarity={pol_str}) from {edf_name} "
                f"-> {out_csv.relative_to(PROJECT_ROOT)}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export compact beat-by-beat ECG morphology & duration CSVs "
            "(R_peak_s + P, PR, Q, QRS, J, ST, T, U, TP amplitudes & durations)."
        )
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=None,
        help="Optional subset of EDF filenames or stems (default: all EDFs in Guildford/).",
    )
    parser.add_argument(
        "--channel",
        default=ECG_CHANNEL,
        help=f"ECG channel label in EDF files (default: '{ECG_CHANNEL}').",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Skip CSV files that already exist on disk.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(3, os.cpu_count() or 1),
        help="Parallel worker processes across EDFs (default: min(3, CPU count); 1 = sequential).",
    )
    args = parser.parse_args()

    export_all_recordings(
        files=args.files,
        channel=args.channel,
        overwrite=not args.no_overwrite,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
