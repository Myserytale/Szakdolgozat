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
from dataclasses import dataclass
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
    """Apply zero-phase diagnostic ECG bandpass (0.05–40 Hz) and mains notch (50 Hz).

    Preserves true ST-segment levels and Q/R/S/T/U wave morphology without
    boxcar blurring.

    Args:
        ecg_raw: 1D raw ECG signal in mV.
        fs: Sampling rate in Hz.
        lowcut_hz: 2nd-order Butterworth high-pass cutoff (Hz, default 0.05 Hz).
        highcut_hz: 4th-order Butterworth low-pass cutoff (Hz, default 40.0 Hz).
        notch_hz: 50 Hz mains powerline IIR notch frequency (Hz; skipped if >= Nyquist).

    Returns:
        1D float64 filtered ECG array in mV.
    """
    x = np.asarray(ecg_raw, dtype=np.float64)
    if x.size < 32:
        return x.copy()
    nyq = 0.5 * float(fs)
    # 0.05 Hz high-pass removes baseline wander without distorting ST-segment elevation
    b_hp, a_hp = butter(2, lowcut_hz / nyq, btype="high")
    # 40 Hz low-pass removes high-frequency EMG/muscle noise while keeping sharp QRS peaks
    b_lp, a_lp = butter(4, min(highcut_hz, nyq * 0.95) / nyq, btype="low")
    x = filtfilt(b_hp, a_hp, x)
    x = filtfilt(b_lp, a_lp, x)
    # 50 Hz narrow notch (quality factor Q=30) removes European mains hum
    if 0.0 < notch_hz < nyq * 0.98:
        b_n, a_n = iirnotch(notch_hz, 30.0, float(fs))
        x = filtfilt(b_n, a_n, x)
    return x


def detect_physiological_polarity(
    ecg_detect: np.ndarray,
    ecg_diag: np.ndarray,
    fs: int,
) -> float:
    """Choose +1.0 or -1.0 lead polarity from multi-window median beat morphology.

    Evaluates both signs across seven 60 s windows spanning the night, scoring
    upright P-wave, upright early T-wave, and Q-vs-S depth asymmetry so that
    equiphasic RS leads are not accidentally inverted.

    Args:
        ecg_detect: NeuroKit2-cleaned 1D ECG array (for R-peak detection).
        ecg_diag: Diagnostic 0.05–40 Hz filtered 1D ECG array (for morphology).
        fs: Sampling rate in Hz.

    Returns:
        ``+1.0`` or ``-1.0`` multiplier to orient R/P/T waves upright.
    """
    # Step 1: Define 60 s sampling windows and beat-aligned physiological masks
    n = len(ecg_detect)
    if n < 10 * fs:
        return 1.0

    # Sample seven 60 s windows across 12%..88% of the recording
    win = int(60 * fs)
    fracs = (0.12, 0.25, 0.38, 0.50, 0.62, 0.75, 0.88)
    pre = int(round(0.25 * fs))
    post = int(round(0.55 * fs))
    rad = int(round(0.015 * fs))
    # Beat-aligned time axis in ms relative to R-peak (0 ms)
    t_ms = (np.arange(-pre, post, dtype=np.float64) / float(fs)) * 1000.0

    # Physiological time windows around R=0 ms for baseline, P, Q, S, and early T
    base_mask = (t_ms >= -240.0) & (t_ms <= -195.0)
    p_mask = (t_ms >= -205.0) & (t_ms <= -75.0)
    q_mask = (t_ms >= -45.0) & (t_ms <= -8.0)
    s_mask = (t_ms >= 8.0) & (t_ms <= 55.0)
    t1_mask = (t_ms >= 150.0) & (t_ms <= 310.0)

    # Step 2: Build median beat for +1 and -1 polarities and score upright P, T, and Q-vs-S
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
                # Snap R-peak to exact local maximum within ±15 ms on diagnostic trace
                r_ref = int(r - rad + np.argmax(seg_dia[r - rad : r + rad + 1]))
                if r_ref - pre >= 0 and r_ref + post < len(seg_dia):
                    beats.append(seg_dia[r_ref - pre : r_ref + post])
        if not beats:
            scores[sign] = -1e9
            continue

        arr = np.asarray(beats, dtype=np.float64)
        # Trim extreme 15% R-amplitude outliers (ectopic/noisy beats) before taking median beat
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

        # Upright P + upright early T (1.5x weight) + deeper S than Q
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


@dataclass(frozen=True)
class _QRSBounds:
    """Slope-bounded QRS complex fiducials (sample indices) and durations (ms)."""

    q_idx: int
    q_dur_ms: float
    qrs_on: int
    s_idx: int
    j_idx: int
    qrs_dur_ms: float


@dataclass(frozen=True)
class _PWaveResult:
    """Validated P-wave boundaries (sample indices) and P/PR durations (ms)."""

    p_on: int
    p_pk: int
    p_off: int
    p_dur_ms: float
    pr_interval_ms: float
    pr_seg_ms: float


@dataclass(frozen=True)
class _TWaveResult:
    """Validated T-wave onset, peak, and offset sample indices."""

    t_on: int
    t_pk: int
    t_off: int


@dataclass(frozen=True)
class ExportSummary:
    """Result summary for one exported ECG morphology CSV.

    Attributes:
        edf_name: Source EDF filename.
        out_csv: Path to the written beat-level morphology CSV.
        n_beats: Number of exported beats (rows).
        polarity: Selected lead polarity multiplier (``+1.0`` or ``-1.0``).
    """

    edf_name: str
    out_csv: Path
    n_beats: int
    polarity: float


def _find_qrs_bounds(
    sig_dia: np.ndarray,
    dy: np.ndarray,
    r: int,
    p_off_nk_val: float,
    fs_f: float,
) -> _QRSBounds | None:
    """Locate slope-bounded Q-wave, QRS onset, S-peak, and J-point around R-peak ``r``.

    Args:
        sig_dia: Polarity-aligned diagnostic ECG (mV).
        dy: First derivative ``np.gradient(sig_dia)`` (mV/sample).
        r: Refined R-peak sample index.
        p_off_nk_val: NeuroKit2 DWT P-offset sample index (or NaN) used to bound Q onset.
        fs_f: Sampling rate in Hz.

    Returns:
        ``_QRSBounds`` if a valid 40–180 ms QRS complex is found, else ``None``.
    """
    # Step 1: Find R-wave foot by walking backward from peak upstroke slope
    ms_to_samp = lambda ms: int(round(ms * fs_f / 1000.0))
    n_samples = len(sig_dia)
    s_8ms = ms_to_samp(8.0)
    s_35ms = ms_to_samp(35.0)
    s_45ms = ms_to_samp(45.0)
    s_50ms = ms_to_samp(50.0)
    s_55ms = ms_to_samp(55.0)
    s_65ms = ms_to_samp(65.0)
    s_85ms = ms_to_samp(85.0)
    s_95ms = ms_to_samp(95.0)

    # Walk backward from peak R upstroke slope until slope drops to <= 8% of max upstroke
    u_lo = max(0, r - s_35ms)
    up_slice = dy[u_lo : r + 1]
    max_up = float(np.max(up_slice)) if up_slice.size else 0.0
    if max_up <= 0.0:
        return None

    peak_up_idx = u_lo + int(np.argmax(up_slice))
    back_lim = max(0, r - s_65ms)
    r_foot = peak_up_idx
    while r_foot > back_lim and dy[r_foot] > 0.08 * max_up:
        r_foot -= 1

    # Estimate local pre-QRS isoelectric baseline (-85 to -50 ms) and check R-wave height >= 15 uV
    pre_lo = max(0, r - s_85ms)
    pre_hi = max(pre_lo + 1, r - s_50ms)
    pre_base = float(np.median(sig_dia[pre_lo:pre_hi]))
    r_height = float(sig_dia[r] - pre_base)
    if r_height < 0.015:
        return None

    # Step 2: Check optional Q-wave trough and walk backward to Q onset
    # Optional Q-wave trough check in [-55 ms, r_foot] requiring depth >= max(5 uV, 2.5% of R)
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
            q_lo < local_min < q_hi
            and sig_dia[local_min] <= sig_dia[local_min - 1]
            and sig_dia[local_min] <= sig_dia[local_min + 1]
        )
        if is_local_trough and q_depth >= max(0.005, 0.025 * r_height):
            p_off_bound = (
                int(round(p_off_nk_val))
                if np.isfinite(p_off_nk_val) and p_off_nk_val < local_min
                else 0
            )
            q_back_lim = max(0, max(r - s_65ms, p_off_bound))
            q_on = local_min - 1
            # Walk backward to Q onset (10% of max Q downstroke) and forward to baseline crossing
            while q_on > q_back_lim and dy[q_on] <= 0.0:
                q_on -= 1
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

    # Step 3: Locate S-peak and walk forward along S upstroke to find J-point (QRS offset)
    # S-peak: minimum in [+8, +65] ms after R; J-point: walk forward until S-upstroke <= 10% max
    s_lo = r + s_8ms
    s_hi = min(n_samples - 2, r + s_65ms)
    if s_hi <= s_lo:
        return None
    s_idx = s_lo + int(np.argmin(sig_dia[s_lo : s_hi + 1]))

    j_hi = min(n_samples - 2, min(s_idx + s_55ms, r + s_95ms))
    s_up_hi = min(j_hi, s_idx + s_45ms)
    if s_up_hi <= s_idx + 1:
        return None
    s_up_slopes = dy[s_idx : s_up_hi + 1]
    max_s_up = float(np.max(s_up_slopes))
    if max_s_up <= 0.0:
        return None
    pk_s_up = s_idx + int(np.argmax(s_up_slopes))
    j_idx = pk_s_up
    while j_idx < j_hi and dy[j_idx] > 0.10 * max_s_up:
        j_idx += 1

    qrs_dur = (j_idx - qrs_on) / fs_f * 1000.0
    if not (40.0 <= qrs_dur <= 180.0):
        return None
    return _QRSBounds(
        q_idx=q_idx,
        q_dur_ms=q_dur_val,
        qrs_on=qrs_on,
        s_idx=s_idx,
        j_idx=j_idx,
        qrs_dur_ms=qrs_dur,
    )


def _find_p_wave(
    sig_sm: np.ndarray,
    p_on_nk_val: float,
    p_pk_nk_val: float,
    p_off_nk_val: float,
    qrs_on: int,
    fs_f: float,
) -> _PWaveResult | None:
    """Validate NeuroKit2 DWT P-wave boundaries and refine P peak on 15 Hz smoothed ECG.

    Enforces strict ordering ``p_on < p_pk < p_off <= qrs_on`` and physiological
    duration limits (P: 30–180 ms, PR interval: 65–320 ms, PR segment: 0–180 ms).
    """
    if not (np.isfinite(p_on_nk_val) and np.isfinite(p_pk_nk_val) and np.isfinite(p_off_nk_val)):
        return None
    p_on_i = int(round(p_on_nk_val))
    p_pk_i = int(round(p_pk_nk_val))
    p_off_i = int(round(p_off_nk_val))
    n_samples = len(sig_sm)
    s_15ms = int(round(15.0 * fs_f / 1000.0))

    if p_on_i < 0 or p_off_i >= n_samples:
        return None
    # Clamp slight DWT P-offset overshoot into QRS onset (<= 15 ms)
    if qrs_on < p_off_i <= qrs_on + s_15ms:
        p_off_i = qrs_on
    # Re-center P peak to local maximum within ±15 ms on the 15 Hz smoothed signal
    pl = max(p_on_i, p_pk_i - s_15ms)
    ph = min(p_off_i, p_pk_i + s_15ms)
    if ph > pl:
        p_pk_i = pl + int(np.argmax(sig_sm[pl : ph + 1]))

    p_dur = (p_off_i - p_on_i) / fs_f * 1000.0
    pr_int = (qrs_on - p_on_i) / fs_f * 1000.0
    pr_seg = (qrs_on - p_off_i) / fs_f * 1000.0
    if not (
        p_on_i < p_pk_i < p_off_i <= qrs_on
        and 30.0 <= p_dur <= 180.0
        and 65.0 <= pr_int <= 320.0
        and 0.0 <= pr_seg <= 180.0
    ):
        return None
    return _PWaveResult(
        p_on=p_on_i,
        p_pk=p_pk_i,
        p_off=p_off_i,
        p_dur_ms=p_dur,
        pr_interval_ms=pr_int,
        pr_seg_ms=pr_seg,
    )


def _find_t_wave(
    sig_sm: np.ndarray,
    dy_sm: np.ndarray,
    t_on_nk_val: float,
    t_pk_nk_val: float,
    t_off_nk_val: float,
    r: int,
    j_idx: int,
    qrs_on: int,
    next_r: int | None,
    fs_f: float,
) -> _TWaveResult | None:
    """Validate DWT T-wave boundaries with 15 Hz smoothed-signal fallback."""
    # Step 1: Validate NeuroKit2 DWT T-wave boundaries when available and physiological
    ms_to_samp = lambda ms: int(round(ms * fs_f / 1000.0))
    n_samples = len(sig_sm)
    s_15ms = ms_to_samp(15.0)
    s_20ms = ms_to_samp(20.0)
    s_40ms = ms_to_samp(40.0)
    s_60ms = ms_to_samp(60.0)
    s_80ms = ms_to_samp(80.0)
    s_150ms = ms_to_samp(150.0)
    s_180ms = ms_to_samp(180.0)
    s_200ms = ms_to_samp(200.0)
    s_450ms = ms_to_samp(450.0)

    if np.isfinite(t_on_nk_val) and np.isfinite(t_pk_nk_val) and np.isfinite(t_off_nk_val):
        cand_on = int(round(t_on_nk_val))
        cand_pk = int(round(t_pk_nk_val))
        cand_off = int(round(t_off_nk_val))
        if cand_on >= 0 and cand_off < n_samples:
            if j_idx - s_15ms <= cand_on < j_idx:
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
                return _TWaveResult(t_on=cand_on, t_pk=cand_pk, t_off=cand_off)

    # Step 2: Fallback to 15 Hz smoothed-signal peak & slope walking when DWT T-wave fails
    next_r_lim = (next_r - s_180ms) if next_r is not None else (n_samples - 2)
    t_srch_lo = max(j_idx + s_80ms, r + s_150ms)
    t_srch_hi = min(r + s_450ms, next_r_lim, n_samples - s_60ms)
    if t_srch_hi <= t_srch_lo + s_40ms:
        return None

    cand_pk = t_srch_lo + int(np.argmax(sig_sm[t_srch_lo:t_srch_hi]))
    dn_hi = min(cand_pk + s_200ms, next_r_lim + s_60ms, n_samples - 2)
    if dn_hi <= cand_pk + s_40ms:
        return None

    dn_slopes = -dy_sm[cand_pk:dn_hi]
    max_dn = float(np.max(dn_slopes))
    t_drop = float(sig_sm[cand_pk] - np.min(sig_sm[cand_pk:dn_hi]))
    if max_dn <= 0.0 or t_drop < 0.020:
        return None

    cand_off = cand_pk + int(np.argmax(dn_slopes))
    while cand_off < dn_hi - 1 and (-dy_sm[cand_off]) > 0.12 * max_dn:
        cand_off += 1

    up_lo = j_idx + s_20ms
    up_hi = cand_pk - s_20ms
    if up_hi <= up_lo:
        return None

    up_slopes = dy_sm[up_lo:cand_pk]
    max_t_up = float(np.max(up_slopes))
    if max_t_up > 0.0:
        cand_on = up_lo + int(np.argmax(up_slopes))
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
        return _TWaveResult(t_on=cand_on, t_pk=cand_pk, t_off=cand_off)
    return None


def _find_tp_and_u(
    sig_dia: np.ndarray,
    sig_sm: np.ndarray,
    rpeaks: np.ndarray,
    valid_t_off: np.ndarray,
    valid_p_on: np.ndarray,
    T_mV: np.ndarray,
    fs_f: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract TP segment and post-T U-wave amplitudes/durations across consecutive beats.

    Args:
        sig_dia: Polarity-aligned diagnostic ECG (mV).
        sig_sm: 15 Hz low-passed diagnostic ECG (mV) for smooth U-wave peak detection.
        rpeaks: 1D int64 array of R-peak sample indices.
        valid_t_off: 1D int64 array of T-offset indices (``-1`` if invalid).
        valid_p_on: 1D int64 array of P-onset indices (``-1`` if invalid).
        T_mV: 1D float64 array of T-wave amplitudes (mV) used for U prominence scaling.
        fs_f: Sampling rate in Hz.

    Returns:
        ``(TP_mV, TP_dur_ms, U_mV, U_dur_ms)`` arrays of length ``len(rpeaks)``.
    """
    # Step 1: Initialize TP and U-wave arrays across consecutive beat pairs
    ms_to_samp = lambda ms: int(round(ms * fs_f / 1000.0))
    n_beats = len(rpeaks)
    TP_mV = np.full(n_beats, np.nan, dtype=np.float64)
    TP_dur_ms = np.full(n_beats, np.nan, dtype=np.float64)
    U_mV = np.full(n_beats, np.nan, dtype=np.float64)
    U_dur_ms = np.full(n_beats, np.nan, dtype=np.float64)

    s_15ms, s_20ms, s_35ms = ms_to_samp(15.0), ms_to_samp(20.0), ms_to_samp(35.0)
    s_80ms, s_220ms, s_280ms = ms_to_samp(80.0), ms_to_samp(220.0), ms_to_samp(280.0)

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

        # Step 2: Measure TP duration and middle-60% median isoelectric level
        # TP segment spans from T_off of beat i to P_on of beat i+1
        TP_dur_ms[i] = (next_p_on - t_off_i) / fs_f * 1000.0
        span = next_p_on - t_off_i
        if span >= 4:
            # Trim 20% from each end to avoid T-wave tail and P-wave foot contamination
            pad = int(0.2 * span)
            TP_mV[i] = float(
                np.median(sig_dia[t_off_i + pad : max(t_off_i + pad + 1, next_p_on - pad)])
            )

        # Step 3: Detect post-T U-wave peak by prominence & width on 15 Hz smoothed ECG
        # Search for an interior U-wave peak 20–280 ms after T_off (before next P_on - 15 ms)
        u_lo = t_off_i + s_20ms
        u_hi = min(t_off_i + s_280ms, next_p_on - s_15ms)
        if u_hi - u_lo >= s_80ms:
            u_win = sig_sm[u_lo:u_hi]
            t_ref = max(abs(T_mV[i]) if np.isfinite(T_mV[i]) else 0.05, 0.03)
            # Require prominence 8%..60% of T-wave height (and >=15 uV) and width 35–220 ms
            pks, props = find_peaks(
                u_win,
                prominence=(max(0.015, 0.08 * t_ref), 0.60 * t_ref),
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

    return TP_mV, TP_dur_ms, U_mV, U_dur_ms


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
    # Step 1: Filter ECG (NeuroKit2 detection + 0.05–40 Hz diagnostic) and align polarity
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

    # Step 2: Detect R-peaks and refine each peak to the exact apex on diagnostic ECG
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

    # Step 3: Delineate P and T waves via NeuroKit2 DWT in overlapping 30-min chunks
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

    # Step 4: Loop over beats to extract QRS, P, T, ST, QT/QTc, and TP/U morphology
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

    s_12ms = ms_to_samp(12.0)
    s_25ms = ms_to_samp(25.0)
    s_60ms = ms_to_samp(60.0)
    s_85ms = ms_to_samp(85.0)
    s_95ms = ms_to_samp(95.0)

    valid_p_on = np.full(n_beats, -1, dtype=np.int64)
    valid_t_off = np.full(n_beats, -1, dtype=np.int64)

    for i in range(n_beats):
        r = int(rpeaks[i])
        if r < s_85ms or r + s_95ms >= n_samples:
            continue

        qrs = _find_qrs_bounds(sig_dia, dy, r, p_off_nk[i], fs_f)
        if qrs is None:
            continue
        QRS_dur_ms[i] = qrs.qrs_dur_ms
        if qrs.q_idx >= 0:
            Q_dur_ms[i] = qrs.q_dur_ms

        p_wave = _find_p_wave(sig_sm, p_on_nk[i], p_pk_nk[i], p_off_nk[i], qrs.qrs_on, fs_f)
        if p_wave is not None:
            valid_p_on[i] = p_wave.p_on
            P_dur_ms[i] = p_wave.p_dur_ms
            PR_interval_ms[i] = p_wave.pr_interval_ms
            PR_seg_ms[i] = p_wave.pr_seg_ms

        if p_wave is not None and (qrs.qrs_on - p_wave.p_off) >= s_12ms:
            # Prefer PR-segment median as the beat's isoelectric baseline when >= 12 ms wide
            base = float(np.median(sig_dia[p_wave.p_off : qrs.qrs_on + 1]))
            PR_mV[i] = base
        else:
            # Fallback: 25 ms pre-QRS window when P-wave is missing or PR segment is very short
            b_lo = max(0, qrs.qrs_on - s_25ms)
            base = float(np.median(sig_dia[b_lo : qrs.qrs_on + 1]))
            if p_wave is not None:
                PR_mV[i] = float(np.median(sig_dia[p_wave.p_off : qrs.qrs_on + 1]))

        # Wave amplitudes in mV relative to the beat's isoelectric baseline
        r_amp = float(sig_dia[r] - base)
        s_amp = float(sig_dia[qrs.s_idx] - base)
        R_mV[i] = r_amp
        S_mV[i] = s_amp
        if qrs.q_idx >= 0:
            q_amp = float(sig_dia[qrs.q_idx] - base)
            Q_mV[i] = q_amp
            min_qs = min(q_amp, s_amp)
        else:
            min_qs = min(0.0, s_amp)
        # Peak-to-trough QRS amplitude (R minus deeper of Q/S)
        QRS_mV[i] = r_amp - min_qs
        J_mV[i] = float(sig_dia[qrs.j_idx] - base)

        if p_wave is not None:
            p_base = 0.5 * (float(sig_dia[p_wave.p_on]) + float(sig_dia[p_wave.p_off]))
            P_mV[i] = float(sig_dia[p_wave.p_pk] - p_base)

        next_r = int(rpeaks[i + 1]) if i + 1 < n_beats else None
        t_wave = _find_t_wave(
            sig_sm, dy_sm, t_on_nk[i], t_pk_nk[i], t_off_nk[i],
            r, qrs.j_idx, qrs.qrs_on, next_r, fs_f,
        )
        if t_wave is not None:
            valid_t_off[i] = t_wave.t_off
            ST_dur_ms[i] = (t_wave.t_on - qrs.j_idx) / fs_f * 1000.0
            T_dur_ms[i] = (t_wave.t_off - t_wave.t_on) / fs_f * 1000.0
            qt = (t_wave.t_off - qrs.qrs_on) / fs_f * 1000.0
            QT_ms[i] = qt
            # Bazett rate-corrected QT: QTc = QT / sqrt(RR_seconds)
            if np.isfinite(RR_ms[i]) and 300.0 <= RR_ms[i] <= 2000.0:
                qtc = qt / np.sqrt(RR_ms[i] / 1000.0)
                if 250.0 <= qtc <= 650.0:
                    QTc_ms[i] = qtc
            T_mV[i] = float(sig_dia[t_wave.t_pk] - base)
            # Standard ST level measured at J + 60 ms (or ST midpoint if ST < 60 ms)
            st_pt = (
                qrs.j_idx + s_60ms
                if (t_wave.t_on - qrs.j_idx) >= s_60ms
                else (qrs.j_idx + t_wave.t_on) // 2
            )
            ST_mV[i] = float(sig_dia[st_pt] - base)

    TP_mV, TP_dur_ms, U_mV, U_dur_ms = _find_tp_and_u(
        sig_dia, sig_sm, rpeaks, valid_t_off, valid_p_on, T_mV, fs_f
    )

    # Step 5: Attach hypnogram sleep stage at each R-peak and assemble output DataFrame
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


def _export_worker(task: tuple[str, str, bool]) -> ExportSummary:
    """ProcessPoolExecutor worker wrapper for ``export_ecg_morphology_for_recording``."""
    edf_name, channel, overwrite = task
    out_csv, n_beats, polarity = export_ecg_morphology_for_recording(
        edf_name, channel=channel, overwrite=overwrite, quiet=True
    )
    return ExportSummary(edf_name=edf_name, out_csv=out_csv, n_beats=n_beats, polarity=polarity)


def export_all_recordings(
    files: list[str] | None = None,
    channel: str = ECG_CHANNEL,
    overwrite: bool = True,
    workers: int | None = None,
) -> None:
    """Export beat-level ECG morphology CSVs across all (or selected) EDFs.

    Args:
        files: Optional list of EDF filenames or stems (defaults to all ``edf_files``).
        channel: ECG channel label in the EDFs (default ``ECG_CHANNEL``).
        overwrite: If False, skip recordings whose output CSV already exists.
        workers: Number of parallel worker processes (capped at 3 to limit RAM).
    """
    if files:
        by_stem = {p.stem: p.name for p in edf_files}
        target_names = [by_stem.get(Path(f).stem, f) for f in files]
    else:
        target_names = [p.name for p in sorted(edf_files)]

    tasks = [(edf_name, channel, overwrite) for edf_name in target_names]
    n_workers = min(workers if workers is not None else (os.cpu_count() or 1), 3, max(len(tasks), 1))
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            summaries = list(pool.map(_export_worker, tasks))
    else:
        summaries = [_export_worker(t) for t in tasks]

    for summary in summaries:
        pol_str = f"{summary.polarity:+.0f}" if np.isfinite(summary.polarity) else "skip"
        print(
            f"Saved {summary.n_beats:6d} beats (polarity={pol_str}) from {summary.edf_name} "
            f"-> {summary.out_csv.relative_to(PROJECT_ROOT)}"
        )


def main() -> None:
    """Parse CLI arguments and run batch ECG morphology CSV export."""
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
