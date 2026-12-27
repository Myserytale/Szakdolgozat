"""
Build Linked Multi-Scale PSG Coupling Dataset (Beats, Events & Uniform Grids)
=============================================================================
Constructs the three-time-base relational CSV dataset for sleep-spindle,
slow-wave (SO), and cardiac/autonomic/infraslow coupling analyses across all
EDF recordings in `Guildford/`.

Outputs (under `outputs/coupling_dataset/`)
-------------------------------------------
Both combined multi-recording tables and per-recording CSVs:
  outputs/coupling_dataset/
    ├── beats.csv               (R-peak-indexed rhythm, 12 ECG durations, local cardiac state)
    ├── spindles.csv            (All 12 scalp EEG channels, YASA 11-16 Hz + SO coupling)
    ├── slow_waves.csv          (All 12 scalp EEG channels, YASA 0.3-1.5 Hz + slope inflections)
    ├── timeseries_1s.csv       (1 s uniform grid: C3 EEG + HR, dHR/dt, HF-HRV, ISO & ULF phase)
    ├── timeseries_5s.csv       (5 s uniform grid aggregated from 1 s grid)
    ├── timeseries_10s.csv      (10 s uniform grid aggregated from 1 s grid)
    └── per_recording/
        ├── beats/<recording_id>.csv
        ├── spindles/<recording_id>.csv
        ├── slow_waves/<recording_id>.csv
        ├── timeseries_1s/<recording_id>.csv
        ├── timeseries_5s/<recording_id>.csv
        └── timeseries_10s/<recording_id>.csv

Notes on signal processing & alignment
--------------------------------------
- All tables share `subject_id`, `recording_id`, and EDF-relative timestamps (`*_s`).
- `beats.csv` reuses the exact `R_peak_s` and 12 ECG duration/interval columns
  from `outputs/ecg_morphology_csv/<recording_id>.csv`, keeping exact key parity
  with the separate waveform-morphology tables.
- EEG channels are checked for EDF negative-up polarity (`physical_max < physical_min`)
  and inverted to positive-up so slow-wave down-states (`neg_peak_s`) are negative
  and up-states (`pos_peak_s`, SO phase 0 rad) are positive.
- YASA spindle detection uses `freq_broad=(4.0, 30.0)` so co-occurring 0.3-1.5 Hz
  slow waves do not veto slow-wave-coupled spindles in relative-power/correlation checks.
- Discrete SO-spindle coupling follows Staresina et al. (2015): a spindle is coupled
  to the nearest slow wave on the same channel when its `peak_s` lies within +-1.2 s
  of `neg_peak_s` or inside `[start_s, end_s]`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import argparse
import os
from pathlib import Path
import warnings

import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import hilbert
import yasa

from initial_edf_parsing.core.constants import (
    DEFAULT_NREM_STAGES,
    ECG_CHANNEL,
    EEG_CHANNELS,
    STAGE_NAMES,
)
from initial_edf_parsing.core.paths import (
    COUPLING_DATASET_DIR,
    COUPLING_PER_RECORDING_DIR as PER_RECORDING_DIR,
    DATA_DIR,
    PROJECT_ROOT,
)
from initial_edf_parsing.core.reading_working import (
    edf_files,
    load_multichannel_recording,
)
from initial_edf_parsing.core.signals import (
    bandpass_sos as _bandpass_sos,
    get_edf_inverted_channels as _get_edf_inverted_channels,
    interpolate_short_nan_gaps_1d as _interpolate_short_gaps,
)
from initial_edf_parsing.ecg.ecg import extract_tachogram_from_beats
from initial_edf_parsing.ecg.export_ecg_morphology_csv import (
    ECG_MORPHOLOGY_CSV_DIR,
    export_ecg_morphology_for_recording,
)

SO_BAND_HZ: tuple[float, float] = (0.3, 1.5)
SIGMA_BAND_HZ: tuple[float, float] = (11.0, 16.0)
SPINDLE_BROAD_HZ: tuple[float, float] = (4.0, 30.0)
HF_HRV_BAND_HZ: tuple[float, float] = (0.15, 0.40)
ISO_BAND_HZ: tuple[float, float] = (0.01, 0.04)  # ~0.02 Hz (50 s period)
ULF_BAND_HZ: tuple[float, float] = (0.0003, 0.003)  # 0.3-3 mHz (~5.5-55 min period)
COUPLING_HALF_WIN_S: float = 1.2  # Staresina et al. (2015)

ECG_DURATION_COLS: tuple[str, ...] = (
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
)

BEATS_COLUMNS: list[str] = [
    "subject_id",
    "recording_id",
    "R_peak_s",
    "sleep_stage",
    "stage_code",
    "RR_ms",
    "hr_bpm",
    "dRR_ms",
    "is_valid",
    *ECG_DURATION_COLS,
    "hrv_hf_1m",
    "hrv_hf_2_5m",
    "infraslow_phase_rad",
]

SLOW_WAVES_COLUMNS: list[str] = [
    "subject_id",
    "recording_id",
    "sw_id",
    "channel",
    "start_s",
    "neg_peak_s",
    "pos_peak_s",
    "end_s",
    "neg_amp_uv",
    "pos_amp_uv",
    "max_neg_slope_s",
    "max_pos_slope_s",
    "max_neg_slope_uv_s",
    "max_pos_slope_uv_s",
    "sleep_stage",
    "stage_code",
]

SPINDLES_COLUMNS: list[str] = [
    "subject_id",
    "recording_id",
    "spindle_id",
    "channel",
    "start_s",
    "peak_s",
    "end_s",
    "duration_s",
    "freq_hz",
    "amp_uv",
    "sleep_stage",
    "stage_code",
    "is_sw_coupled",
    "sw_id",
    "sw_phase_at_peak_rad",
    "sw_state",
]

TIMESERIES_COLUMNS: list[str] = [
    "subject_id",
    "recording_id",
    "t_start_s",
    "t_end_s",
    "sleep_stage",
    "stage_code",
    "has_spindle",
    "has_coupled_spindle",
    "spindle_prob",
    "sigma_power_uv2",
    "sw_count",
    "hr_bpm",
    "dHR_dt",
    "hrv_hf_1m",
    "hrv_hf_2_5m",
    "infraslow_power",
    "infraslow_phase_rad",
    "ulf_phase_rad",
]

TABLE_NAMES: tuple[str, ...] = (
    "beats",
    "spindles",
    "slow_waves",
    "timeseries_1s",
    "timeseries_5s",
    "timeseries_10s",
)


def _parse_subject_id(recording_id: str) -> str:
    """Extract subject prefix (e.g., `'BB0008'`) from `'BB0008_SP2'`."""
    return recording_id.split("_")[0]


def _sliding_window_power(
    bp_sig: np.ndarray,
    valid_mask: np.ndarray,
    win_samples: int,
    min_valid_frac: float = 0.80,
) -> np.ndarray:
    """Compute centered sliding-window mean squared power with valid-fraction gating.

    Parameters
    ----------
    bp_sig : np.ndarray
        1D bandpass-filtered signal (e.g., 0.15–0.40 Hz RR series in ms).
    valid_mask : np.ndarray
        1D boolean array indicating finite, artifact-free samples.
    win_samples : int
        Window width in samples (e.g., 240 samples = 60 s at 4 Hz).
    min_valid_frac : float, optional
        Minimum fraction of valid samples required in the window (default: 0.80).

    Returns
    -------
    np.ndarray
        1D float64 power array (units: squared units of `bp_sig`), NaN where valid_frac < threshold.
    """
    p_raw = np.where(valid_mask, bp_sig * bp_sig, 0.0)
    v_flt = valid_mask.astype(np.float64)
    # uniform_filter1d computes the window mean; dividing sum_p by frac_v normalizes by valid count only
    sum_p = uniform_filter1d(p_raw, size=win_samples, mode="constant", cval=0.0)
    frac_v = uniform_filter1d(v_flt, size=win_samples, mode="constant", cval=0.0)
    out = np.full(len(bp_sig), np.nan, dtype=np.float64)
    ok = frac_v >= min_valid_frac
    out[ok] = sum_p[ok] / frac_v[ok]
    return out


def _detect_channel_events(
    signal: np.ndarray,
    fs: int,
    hypnogram: np.ndarray,
    art_col: np.ndarray,
    subject_id: str,
    recording_id: str,
    channel: str,
    stages: tuple[int, ...] = DEFAULT_NREM_STAGES,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray | None]:
    """Detect clean slow waves, spindles, and SO–spindle coupling on one EEG channel.

    Parameters
    ----------
    signal : np.ndarray
        1D positive-up EEG signal in uV (shape `(n_samples,)`, float64).
    fs : int
        Sampling rate in Hz (e.g., 256).
    hypnogram : np.ndarray
        1D sample-aligned integer sleep-stage hypnogram.
    art_col : np.ndarray
        1D artifact flag array for `channel` (`0` = clean, nonzero = artifact).
    subject_id : str
        Subject ID (e.g., `"BB0008"`).
    recording_id : str
        Recording ID (e.g., `"BB0008_SP2"`).
    channel : str
        Scalp EEG channel name (e.g., `"C3"`).
    stages : tuple[int, ...], optional
        Sleep stage codes to include in YASA detection (default: `(2, 3, 4)`).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, np.ndarray | None]
        `(slow_waves_df, spindles_df, so_sig)` matching `SLOW_WAVES_COLUMNS` and `SPINDLES_COLUMNS`.
    """
    n_samples = len(signal)
    fs_f = float(fs)
    clean_hypno = np.asarray(hypnogram, dtype=np.int16).copy()
    clean_hypno[art_col != 0] = -1

    # Step 1: Compute 0.3–1.5 Hz slow-oscillation bandpass, slope (uV/s), and Hilbert phase (rad)
    so_sig = _bandpass_sos(signal, fs_f, SO_BAND_HZ, order=4)
    so_slope = np.gradient(so_sig, 1.0 / fs_f)
    so_phase = np.angle(hilbert(so_sig))

    # Step 2: Detect clean YASA slow waves and extract steepest negative/positive slopes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sw_res = yasa.sw_detect(
            signal,
            sf=fs,
            ch_names=[channel],
            hypno=clean_hypno,
            include=stages,
            freq_sw=SO_BAND_HZ,
        )
    sw_raw = sw_res.summary() if sw_res is not None else None

    sw_rows: list[dict[str, object]] = []
    if sw_raw is not None and not sw_raw.empty:
        sw_counter = 0
        for _, row in sw_raw.iterrows():
            s_t = float(row["Start"])
            neg_t = float(row["NegPeak"])
            pos_t = float(row["PosPeak"])
            e_t = float(row["End"])
            s_i = max(0, int(round(s_t * fs_f)))
            e_i = min(n_samples, int(round(e_t * fs_f)))
            if e_i <= s_i or not np.all(art_col[s_i:e_i] == 0):
                continue

            neg_i = int(np.clip(round(neg_t * fs_f), s_i, max(s_i, e_i - 1)))
            pos_i = int(np.clip(round(pos_t * fs_f), neg_i, max(neg_i, e_i - 1)))

            # Down-state onset inflection point: steepest negative slope in [Start, NegPeak]
            if neg_i > s_i:
                neg_sl_idx = s_i + int(np.argmin(so_slope[s_i : neg_i + 1]))
            else:
                neg_sl_idx = s_i
            # Down-to-up transition inflection point: steepest positive slope in [NegPeak, PosPeak]
            if pos_i > neg_i:
                pos_sl_idx = neg_i + int(np.argmax(so_slope[neg_i : pos_i + 1]))
            else:
                pos_sl_idx = neg_i

            st_code = int(row["Stage"]) if "Stage" in row and np.isfinite(row["Stage"]) else int(hypnogram[neg_i])
            sw_counter += 1
            sw_rows.append(
                {
                    "subject_id": subject_id,
                    "recording_id": recording_id,
                    "sw_id": f"{recording_id}_{channel}_SW{sw_counter:04d}",
                    "channel": channel,
                    "start_s": round(s_t, 6),
                    "neg_peak_s": round(neg_t, 6),
                    "pos_peak_s": round(pos_t, 6),
                    "end_s": round(e_t, 6),
                    "neg_amp_uv": round(float(row["ValNegPeak"]), 3),
                    "pos_amp_uv": round(float(row["ValPosPeak"]), 3),
                    "max_neg_slope_s": round(neg_sl_idx / fs_f, 6),
                    "max_pos_slope_s": round(pos_sl_idx / fs_f, 6),
                    "max_neg_slope_uv_s": round(float(so_slope[neg_sl_idx]), 3),
                    "max_pos_slope_uv_s": round(float(so_slope[pos_sl_idx]), 3),
                    "sleep_stage": STAGE_NAMES.get(st_code, str(st_code)),
                    "stage_code": st_code,
                }
            )

    sw_df = pd.DataFrame(sw_rows, columns=SLOW_WAVES_COLUMNS)

    # Step 3: Detect YASA spindles (freq_broad=(4, 30)) and match to overlapping slow waves
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp_res = yasa.spindles_detect(
            signal,
            sf=fs,
            ch_names=[channel],
            hypno=clean_hypno,
            include=stages,
            freq_sp=SIGMA_BAND_HZ,
            freq_broad=SPINDLE_BROAD_HZ,
        )
    sp_raw = sp_res.summary() if sp_res is not None else None

    sw_starts = sw_df["start_s"].to_numpy(dtype=np.float64) if not sw_df.empty else np.empty(0)
    sw_ends = sw_df["end_s"].to_numpy(dtype=np.float64) if not sw_df.empty else np.empty(0)
    sw_negs = sw_df["neg_peak_s"].to_numpy(dtype=np.float64) if not sw_df.empty else np.empty(0)
    sw_ids = sw_df["sw_id"].to_numpy(dtype=object) if not sw_df.empty else np.empty(0, dtype=object)

    sp_rows: list[dict[str, object]] = []
    if sp_raw is not None and not sp_raw.empty:
        sp_counter = 0
        for _, row in sp_raw.iterrows():
            s_t = float(row["Start"])
            pk_t = float(row["Peak"])
            e_t = float(row["End"])
            dur_t = float(row["Duration"])
            s_i = max(0, int(round(s_t * fs_f)))
            e_i = min(n_samples, int(round(e_t * fs_f)))
            if e_i <= s_i or not np.all(art_col[s_i:e_i] == 0):
                continue

            pk_i = int(np.clip(round(pk_t * fs_f), 0, n_samples - 1))
            ph_rad = float(so_phase[pk_i])
            sw_state = "upstate" if np.cos(ph_rad) >= 0.0 else "downstate"

            # Link to discrete slow wave on same channel (Staresina +-1.2 s around NegPeak or inside [Start, End])
            is_coupled = False
            matched_sw_id = ""
            if sw_negs.size > 0:
                dt_neg = np.abs(sw_negs - pk_t)
                cand_mask = (dt_neg <= COUPLING_HALF_WIN_S) | (
                    (sw_starts <= pk_t) & (pk_t <= sw_ends)
                )
                if np.any(cand_mask):
                    cand_idx = np.flatnonzero(cand_mask)
                    best_k = cand_idx[int(np.argmin(dt_neg[cand_idx]))]
                    is_coupled = True
                    matched_sw_id = str(sw_ids[best_k])

            st_code = int(row["Stage"]) if "Stage" in row and np.isfinite(row["Stage"]) else int(hypnogram[pk_i])
            sp_counter += 1
            sp_rows.append(
                {
                    "subject_id": subject_id,
                    "recording_id": recording_id,
                    "spindle_id": f"{recording_id}_{channel}_SP{sp_counter:04d}",
                    "channel": channel,
                    "start_s": round(s_t, 6),
                    "peak_s": round(pk_t, 6),
                    "end_s": round(e_t, 6),
                    "duration_s": round(dur_t, 4),
                    "freq_hz": round(float(row["Frequency"]), 3),
                    "amp_uv": round(float(row["Amplitude"]), 3),
                    "sleep_stage": STAGE_NAMES.get(st_code, str(st_code)),
                    "stage_code": st_code,
                    "is_sw_coupled": is_coupled,
                    "sw_id": matched_sw_id,
                    "sw_phase_at_peak_rad": round(ph_rad, 5),
                    "sw_state": sw_state,
                }
            )

    sp_df = pd.DataFrame(sp_rows, columns=SPINDLES_COLUMNS)
    return sw_df, sp_df, so_sig


def _build_cardiac_timeseries_1s(
    beats_morph_df: pd.DataFrame,
    duration_s: float,
    fs_ecg: float = 256.0,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Compute 1 s cardiac/HRV/infraslow/ULF arrays and per-beat Kubios validity mask.

    Parameters
    ----------
    beats_morph_df : pd.DataFrame
        Beat table with `R_peak_s` (s) and `RR_ms` (ms).
    duration_s : float
        Total recording duration in seconds.
    fs_ecg : float, optional
        ECG sampling rate in Hz (default: 256.0).

    Returns
    -------
    tuple[dict[str, np.ndarray], np.ndarray]
        `(cardiac_1s, is_valid)` where `cardiac_1s` maps feature names (`hr_bpm`, `dHR_dt`,
        `hrv_hf_1m`, `hrv_hf_2_5m`, `infraslow_power`, `infraslow_phase_rad`, `ulf_phase_rad`)
        to 1 Hz arrays of length `floor(duration_s)`, and `is_valid` is a per-beat bool mask.
    """
    n_sec = int(np.floor(duration_s))
    r_peak_s = beats_morph_df["R_peak_s"].to_numpy(dtype=np.float64)
    rr_ms = beats_morph_df["RR_ms"].to_numpy(dtype=np.float64)
    n_beats = len(r_peak_s)

    # Step 1: Flag physiologically implausible or Kubios-ectopic/missed/extra beats as invalid
    is_valid = np.isfinite(rr_ms) & (rr_ms >= 300.0) & (rr_ms <= 2000.0)
    if n_beats >= 5:
        peaks_samp = np.rint(r_peak_s * fs_ecg).astype(np.int64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            artifacts, _ = nk.signal_fixpeaks(
                peaks_samp, sampling_rate=fs_ecg, iterative=False, method="Kubios"
            )
        if isinstance(artifacts, dict):
            bad_idx: set[int] = set()
            for key in ("ectopic", "missed", "extra", "longshort"):
                for idx_val in artifacts.get(key, ()):
                    if 0 <= int(idx_val) < n_beats:
                        bad_idx.add(int(idx_val))
            if bad_idx:
                is_valid[list(bad_idx)] = False

    # Step 2: Build clean 4 Hz HR/RR tachogram via iterative Kubios peak correction
    fs_grid = 4.0
    tach = extract_tachogram_from_beats(
        beats_morph_df[["R_peak_s"]],
        duration_s=float(n_sec),
        fs_grid=fs_grid,
        rr_bounds=(300.0, 2000.0),
        max_gap_s=5.0,
        fixpeaks_method="Kubios",
        interpolation_method="linear",
    )
    ihr_4hz = tach["ihr_bpm"]
    rr_4hz = tach["rr_ms"]
    valid_4hz = tach["valid_grid_mask"]

    # Step 3: Compute 0.15–0.40 Hz HF-HRV power (60 s and 150 s windows) on 4 Hz RR series
    rr_filled, rr_valid_filt = _interpolate_short_gaps(rr_4hz, max_gap_samples=int(5 * fs_grid))
    rr_hf_bp = _bandpass_sos(rr_filled, fs_grid, HF_HRV_BAND_HZ, order=4)
    hf_1m_4hz = _sliding_window_power(rr_hf_bp, rr_valid_filt, win_samples=int(60 * fs_grid))
    hf_2_5m_4hz = _sliding_window_power(rr_hf_bp, rr_valid_filt, win_samples=int(150 * fs_grid))

    # Step 4: Average 4 Hz HR and HF-HRV arrays down into 1-second bins [t, t+1)
    n4 = n_sec * int(fs_grid)
    ihr_4hz = ihr_4hz[:n4].reshape(n_sec, int(fs_grid))
    hf_1m_4hz = hf_1m_4hz[:n4].reshape(n_sec, int(fs_grid))
    hf_2_5m_4hz = hf_2_5m_4hz[:n4].reshape(n_sec, int(fs_grid))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        hr_1s = np.nanmean(ihr_4hz, axis=1)
        hf_1m_1s = np.nanmean(hf_1m_4hz, axis=1)
        hf_2_5m_1s = np.nanmean(hf_2_5m_4hz, axis=1)

    # Step 5: Compute 1 s HR derivative (dHR/dt in bpm/s) over contiguous valid runs
    dhr_dt_1s = np.full(n_sec, np.nan, dtype=np.float64)
    hr_finite = np.isfinite(hr_1s)
    if np.sum(hr_finite) >= 2:
        padded = np.concatenate(([False], hr_finite, [False]))
        diff = np.diff(padded.astype(np.int8))
        for s, e in zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)):
            if e - s >= 2:
                dhr_dt_1s[s:e] = np.gradient(hr_1s[s:e], 1.0)

    # Step 6: Extract Hilbert phase & power for ~50 s ISO (0.01–0.04 Hz) and 5–55 min ULF (0.3–3 mHz)
    iso_power_1s = np.full(n_sec, np.nan, dtype=np.float64)
    iso_phase_1s = np.full(n_sec, np.nan, dtype=np.float64)
    ulf_phase_1s = np.full(n_sec, np.nan, dtype=np.float64)

    hr_filled_iso, hr_valid_iso = _interpolate_short_gaps(hr_1s, max_gap_samples=15)
    if n_sec >= 120 and np.any(hr_valid_iso):
        hr_iso = _bandpass_sos(hr_filled_iso - np.mean(hr_filled_iso), 1.0, ISO_BAND_HZ, order=4)
        z_iso = hilbert(hr_iso)
        iso_power_1s = np.where(hr_valid_iso, 0.5 * (np.abs(z_iso) ** 2), np.nan)
        iso_phase_1s = np.where(hr_valid_iso, np.angle(z_iso), np.nan)

    hr_filled_ulf, hr_valid_ulf = _interpolate_short_gaps(hr_1s, max_gap_samples=60)
    if n_sec >= 600 and np.any(hr_valid_ulf):
        # Linearly detrend before 0.3-3 mHz bandpass to prevent DC edge transients
        t_idx = np.arange(n_sec, dtype=np.float64)
        slope, intercept = np.polyfit(t_idx, hr_filled_ulf, 1)
        hr_detr = hr_filled_ulf - (slope * t_idx + intercept)
        hr_ulf = _bandpass_sos(hr_detr, 1.0, ULF_BAND_HZ, order=2)
        z_ulf = hilbert(hr_ulf)
        ulf_phase_1s = np.where(hr_valid_ulf, np.angle(z_ulf), np.nan)

    cardiac_1s = {
        "hr_bpm": hr_1s,
        "dHR_dt": dhr_dt_1s,
        "hrv_hf_1m": hf_1m_1s,
        "hrv_hf_2_5m": hf_2_5m_1s,
        "infraslow_power": iso_power_1s,
        "infraslow_phase_rad": iso_phase_1s,
        "ulf_phase_rad": ulf_phase_1s,
    }
    return cardiac_1s, is_valid


def _build_timeseries_1s_df(
    c3_sig: np.ndarray,
    fs: int,
    hypnogram: np.ndarray,
    c3_art: np.ndarray,
    c3_spindles_df: pd.DataFrame,
    c3_sw_df: pd.DataFrame,
    cardiac_1s: dict[str, np.ndarray],
    subject_id: str,
    recording_id: str,
) -> pd.DataFrame:
    """Constructs the 1 s uniform table combining C3 EEG and cardiac/infraslow features."""
    n_sec = len(cardiac_1s["hr_bpm"])
    n_samp = n_sec * fs
    sig = np.asarray(c3_sig[:n_samp], dtype=np.float64)
    hyp = np.asarray(hypnogram[:n_samp], dtype=np.int16)
    art = np.asarray(c3_art[:n_samp], dtype=np.int8)

    # Step 1: Sample sleep stage at the midpoint of each 1-second bin
    center_idx = np.arange(n_sec, dtype=np.int64) * fs + (fs // 2)
    stage_codes = hyp[center_idx]
    stage_labels = [STAGE_NAMES.get(int(c), str(int(c))) for c in stage_codes]

    # Step 2: Compute 1 s C3 sigma band power (11–16 Hz, uV^2) and logistic spindle probability (0..1)
    sigma_bp = _bandpass_sos(sig, float(fs), SIGMA_BAND_HZ, order=4)
    sigma_env = np.abs(hilbert(sigma_bp))
    art_bin = np.any(art.reshape(n_sec, fs) != 0, axis=1)

    sigma_pow_1s = np.mean((sigma_bp * sigma_bp).reshape(n_sec, fs), axis=1)
    sigma_pow_1s[art_bin] = np.nan

    # Standardized clean-N2 (fallback N2-N4) sigma envelope logistic score:
    # anchored at 1.5 SD so threshold crossing maps to p = 0.50
    ref_mask = (hyp == 2) & (art == 0)
    if np.sum(ref_mask) < 60 * fs:
        ref_mask = np.isin(hyp, DEFAULT_NREM_STAGES) & (art == 0)
    if np.any(ref_mask):
        mu = float(np.mean(sigma_env[ref_mask]))
        sd = max(float(np.std(sigma_env[ref_mask])), 1e-6)
        env_1s = np.mean(sigma_env.reshape(n_sec, fs), axis=1)
        z_1s = np.clip((env_1s - mu) / sd, -10.0, 10.0)
        spindle_prob_1s = 1.0 / (1.0 + np.exp(-(z_1s - 1.5)))
        spindle_prob_1s[art_bin] = np.nan
    else:
        spindle_prob_1s = np.full(n_sec, np.nan, dtype=np.float64)

    # Step 3: Mark 1 s bins overlapped by discrete spindles (`has_spindle`) and coupled spindles
    has_sp = np.zeros(n_sec, dtype=np.int8)
    has_cpl = np.zeros(n_sec, dtype=np.int8)
    if not c3_spindles_df.empty:
        starts = c3_spindles_df["start_s"].to_numpy(dtype=np.float64)
        ends = c3_spindles_df["end_s"].to_numpy(dtype=np.float64)
        coupled = c3_spindles_df["is_sw_coupled"].to_numpy(dtype=bool)
        for s_t, e_t, cpl in zip(starts, ends, coupled):
            b0 = max(0, int(np.floor(s_t)))
            b1 = min(n_sec, int(np.ceil(e_t)))
            if b1 > b0:
                has_sp[b0:b1] = 1
                if cpl:
                    has_cpl[b0:b1] = 1

    # Step 4: Count slow-wave negative peaks falling in each 1 s bin
    sw_count_1s = np.zeros(n_sec, dtype=np.int16)
    if not c3_sw_df.empty:
        neg_bins = np.floor(c3_sw_df["neg_peak_s"].to_numpy(dtype=np.float64)).astype(np.int64)
        neg_bins = neg_bins[(neg_bins >= 0) & (neg_bins < n_sec)]
        if neg_bins.size > 0:
            counts = np.bincount(neg_bins, minlength=n_sec)
            sw_count_1s = counts[:n_sec].astype(np.int16)

    t_start = np.arange(n_sec, dtype=np.int32)
    t_end = t_start + 1

    return pd.DataFrame(
        {
            "subject_id": subject_id,
            "recording_id": recording_id,
            "t_start_s": t_start,
            "t_end_s": t_end,
            "sleep_stage": stage_labels,
            "stage_code": stage_codes,
            "has_spindle": has_sp,
            "has_coupled_spindle": has_cpl,
            "spindle_prob": np.round(spindle_prob_1s, 5),
            "sigma_power_uv2": np.round(sigma_pow_1s, 4),
            "sw_count": sw_count_1s,
            "hr_bpm": np.round(cardiac_1s["hr_bpm"], 3),
            "dHR_dt": np.round(cardiac_1s["dHR_dt"], 4),
            "hrv_hf_1m": np.round(cardiac_1s["hrv_hf_1m"], 3),
            "hrv_hf_2_5m": np.round(cardiac_1s["hrv_hf_2_5m"], 3),
            "infraslow_power": np.round(cardiac_1s["infraslow_power"], 4),
            "infraslow_phase_rad": np.round(cardiac_1s["infraslow_phase_rad"], 5),
            "ulf_phase_rad": np.round(cardiac_1s["ulf_phase_rad"], 5),
        },
        columns=TIMESERIES_COLUMNS,
    )


def _circular_mean_bins(arr: np.ndarray, bin_sec: int) -> np.ndarray:
    """Computes circular mean angle per `bin_sec` block (ignoring NaNs)."""
    n_bins = len(arr) // bin_sec
    blk = arr[: n_bins * bin_sec].reshape(n_bins, bin_sec)
    valid = np.isfinite(blk)
    has_any = np.any(valid, axis=1)
    sin_s = np.sum(np.where(valid, np.sin(blk), 0.0), axis=1)
    cos_s = np.sum(np.where(valid, np.cos(blk), 0.0), axis=1)
    out = np.full(n_bins, np.nan, dtype=np.float64)
    out[has_any] = np.arctan2(sin_s[has_any], cos_s[has_any])
    return out


def _aggregate_timeseries(ts_1s: pd.DataFrame, bin_sec: int) -> pd.DataFrame:
    """Aggregates 1 s uniform grid into `bin_sec` bins (circular mean for phases)."""
    n_bins = len(ts_1s) // bin_sec
    if n_bins == 0:
        return pd.DataFrame(columns=TIMESERIES_COLUMNS)
    n_use = n_bins * bin_sec

    def _mean_col(col: str) -> np.ndarray:
        blk = ts_1s[col].to_numpy(dtype=np.float64)[:n_use].reshape(n_bins, bin_sec)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(blk, axis=1)

    # Stage at bin center
    mid_rows = np.arange(n_bins, dtype=np.int64) * bin_sec + (bin_sec // 2)
    stage_codes = ts_1s["stage_code"].to_numpy(dtype=np.int16)[mid_rows]
    stage_labels = [STAGE_NAMES.get(int(c), str(int(c))) for c in stage_codes]

    has_sp = ts_1s["has_spindle"].to_numpy(dtype=np.int8)[:n_use].reshape(n_bins, bin_sec).max(axis=1)
    has_cpl = (
        ts_1s["has_coupled_spindle"].to_numpy(dtype=np.int8)[:n_use].reshape(n_bins, bin_sec).max(axis=1)
    )
    sw_cnt = ts_1s["sw_count"].to_numpy(dtype=np.int16)[:n_use].reshape(n_bins, bin_sec).sum(axis=1)

    t_start = np.arange(n_bins, dtype=np.int32) * bin_sec
    t_end = t_start + bin_sec

    return pd.DataFrame(
        {
            "subject_id": ts_1s["subject_id"].iloc[0],
            "recording_id": ts_1s["recording_id"].iloc[0],
            "t_start_s": t_start,
            "t_end_s": t_end,
            "sleep_stage": stage_labels,
            "stage_code": stage_codes,
            "has_spindle": has_sp,
            "has_coupled_spindle": has_cpl,
            "spindle_prob": np.round(_mean_col("spindle_prob"), 5),
            "sigma_power_uv2": np.round(_mean_col("sigma_power_uv2"), 4),
            "sw_count": sw_cnt,
            "hr_bpm": np.round(_mean_col("hr_bpm"), 3),
            "dHR_dt": np.round(_mean_col("dHR_dt"), 4),
            "hrv_hf_1m": np.round(_mean_col("hrv_hf_1m"), 3),
            "hrv_hf_2_5m": np.round(_mean_col("hrv_hf_2_5m"), 3),
            "infraslow_power": np.round(_mean_col("infraslow_power"), 4),
            "infraslow_phase_rad": np.round(
                _circular_mean_bins(ts_1s["infraslow_phase_rad"].to_numpy(dtype=np.float64), bin_sec), 5
            ),
            "ulf_phase_rad": np.round(
                _circular_mean_bins(ts_1s["ulf_phase_rad"].to_numpy(dtype=np.float64), bin_sec), 5
            ),
        },
        columns=TIMESERIES_COLUMNS,
    )


def _build_beats_df(
    beats_morph_df: pd.DataFrame,
    is_valid: np.ndarray,
    cardiac_1s: dict[str, np.ndarray],
    subject_id: str,
    recording_id: str,
) -> pd.DataFrame:
    """Builds the slimmed beat-indexed table retaining the 12 ECG durations + local cardiac state."""
    r_peak_s = beats_morph_df["R_peak_s"].to_numpy(dtype=np.float64)
    rr_ms = beats_morph_df["RR_ms"].to_numpy(dtype=np.float64)

    hr_bpm = np.where(np.isfinite(rr_ms) & (rr_ms > 0.0), 60000.0 / rr_ms, np.nan)
    drr_ms = np.full(len(rr_ms), np.nan, dtype=np.float64)
    if len(rr_ms) >= 2:
        drr_ms[1:] = np.diff(rr_ms)

    # Join local cardiac state from 1 s grid at each beat's floor(R_peak_s) bin
    n_sec = len(cardiac_1s["hrv_hf_1m"])
    sec_idx = np.floor(r_peak_s).astype(np.int64)
    in_bounds = (sec_idx >= 0) & (sec_idx < n_sec)
    sec_clipped = np.clip(sec_idx, 0, max(0, n_sec - 1))

    hf_1m = np.where(in_bounds, cardiac_1s["hrv_hf_1m"][sec_clipped], np.nan)
    hf_2_5m = np.where(in_bounds, cardiac_1s["hrv_hf_2_5m"][sec_clipped], np.nan)
    iso_ph = np.where(in_bounds, cardiac_1s["infraslow_phase_rad"][sec_clipped], np.nan)

    data: dict[str, object] = {
        "subject_id": subject_id,
        "recording_id": recording_id,
        "R_peak_s": beats_morph_df["R_peak_s"].to_numpy(),
        "sleep_stage": beats_morph_df["sleep_stage"].to_numpy(),
        "stage_code": beats_morph_df["stage_code"].to_numpy(),
        "RR_ms": np.round(rr_ms, 2),
        "hr_bpm": np.round(hr_bpm, 3),
        "dRR_ms": np.round(drr_ms, 2),
        "is_valid": is_valid.astype(bool),
    }
    for col in ECG_DURATION_COLS:
        data[col] = beats_morph_df[col].to_numpy()
    data["hrv_hf_1m"] = np.round(hf_1m, 3)
    data["hrv_hf_2_5m"] = np.round(hf_2_5m, 3)
    data["infraslow_phase_rad"] = np.round(iso_ph, 5)

    return pd.DataFrame(data, columns=BEATS_COLUMNS)


def build_for_recording(
    edf_name: str,
    channels: list[str] | None = None,
    ts_channel: str = "C3",
    stages: tuple[int, ...] = DEFAULT_NREM_STAGES,
    overwrite: bool = True,
    quiet: bool = False,
) -> dict[str, object]:
    """Builds and saves all 6 per-recording CSVs for one EDF recording."""
    recording_id = Path(edf_name).stem
    subject_id = _parse_subject_id(recording_id)
    ch_list = list(channels) if channels is not None else list(EEG_CHANNELS)
    if ts_channel not in ch_list:
        ch_list.append(ts_channel)

    for tname in TABLE_NAMES:
        (PER_RECORDING_DIR / tname).mkdir(parents=True, exist_ok=True)

    out_paths = {t: PER_RECORDING_DIR / t / f"{recording_id}.csv" for t in TABLE_NAMES}
    if not overwrite and all(p.exists() for p in out_paths.values()):
        return {"recording_id": recording_id, "skipped": True}

    # Step 1: Load beat morphology CSV (R_peak_s + 12 ECG durations)
    morph_csv = ECG_MORPHOLOGY_CSV_DIR / f"{recording_id}.csv"
    if not morph_csv.exists():
        export_ecg_morphology_for_recording(edf_name, overwrite=True, quiet=True)
    morph_usecols = ["R_peak_s", "sleep_stage", "stage_code", "RR_ms", *ECG_DURATION_COLS]
    beats_morph_df = pd.read_csv(morph_csv, usecols=morph_usecols)

    # Step 2: Load all target EEG channels + hypnogram/artifacts and fix negative-up EDF polarity
    signals, fs, hypnogram, artefacts, art_idx_map = load_multichannel_recording(
        edf_name, channels=ch_list
    )
    inverted = _get_edf_inverted_channels(DATA_DIR / edf_name, ch_list)
    for ch in ch_list:
        sig_arr = np.asarray(signals[ch], dtype=np.float64)
        signals[ch] = -sig_arr if ch in inverted else sig_arr

    # Step 3: Detect slow waves, spindles, and SO-spindle coupling across all 12 EEG channels
    sw_dfs: list[pd.DataFrame] = []
    sp_dfs: list[pd.DataFrame] = []
    c3_sw_df = pd.DataFrame(columns=SLOW_WAVES_COLUMNS)
    c3_sp_df = pd.DataFrame(columns=SPINDLES_COLUMNS)

    for ch in ch_list:
        sw_ch, sp_ch, _ = _detect_channel_events(
            signal=signals[ch],
            fs=fs,
            hypnogram=hypnogram,
            art_col=artefacts[:, art_idx_map[ch]],
            subject_id=subject_id,
            recording_id=recording_id,
            channel=ch,
            stages=stages,
        )
        sw_dfs.append(sw_ch)
        sp_dfs.append(sp_ch)
        if ch == ts_channel:
            c3_sw_df = sw_ch
            c3_sp_df = sp_ch

    all_sw_df = (
        pd.concat([d for d in sw_dfs if not d.empty], ignore_index=True)
        if any(not d.empty for d in sw_dfs)
        else pd.DataFrame(columns=SLOW_WAVES_COLUMNS)
    )
    all_sp_df = (
        pd.concat([d for d in sp_dfs if not d.empty], ignore_index=True)
        if any(not d.empty for d in sp_dfs)
        else pd.DataFrame(columns=SPINDLES_COLUMNS)
    )

    # Step 4: Build 1 s, 5 s, and 10 s cardiac + C3 EEG uniform timeseries grids
    duration_s = len(hypnogram) / float(fs)
    cardiac_1s, is_valid = _build_cardiac_timeseries_1s(
        beats_morph_df=beats_morph_df,
        duration_s=duration_s,
        fs_ecg=float(fs),
    )
    ts_1s_df = _build_timeseries_1s_df(
        c3_sig=signals[ts_channel],
        fs=fs,
        hypnogram=hypnogram,
        c3_art=artefacts[:, art_idx_map[ts_channel]],
        c3_spindles_df=c3_sp_df,
        c3_sw_df=c3_sw_df,
        cardiac_1s=cardiac_1s,
        subject_id=subject_id,
        recording_id=recording_id,
    )
    ts_5s_df = _aggregate_timeseries(ts_1s_df, bin_sec=5)
    ts_10s_df = _aggregate_timeseries(ts_1s_df, bin_sec=10)

    # Step 5: Build slimmed beats table and write all 6 per-recording CSVs
    beats_df = _build_beats_df(
        beats_morph_df=beats_morph_df,
        is_valid=is_valid,
        cardiac_1s=cardiac_1s,
        subject_id=subject_id,
        recording_id=recording_id,
    )

    # Save all 6 per-recording CSVs
    beats_df.to_csv(out_paths["beats"], index=False)
    all_sp_df.to_csv(out_paths["spindles"], index=False)
    all_sw_df.to_csv(out_paths["slow_waves"], index=False)
    ts_1s_df.to_csv(out_paths["timeseries_1s"], index=False)
    ts_5s_df.to_csv(out_paths["timeseries_5s"], index=False)
    ts_10s_df.to_csv(out_paths["timeseries_10s"], index=False)

    n_cpl = int(all_sp_df["is_sw_coupled"].sum()) if not all_sp_df.empty else 0
    summary = {
        "recording_id": recording_id,
        "skipped": False,
        "beats": len(beats_df),
        "spindles": len(all_sp_df),
        "coupled_spindles": n_cpl,
        "slow_waves": len(all_sw_df),
        "ts_1s": len(ts_1s_df),
        "ts_5s": len(ts_5s_df),
        "ts_10s": len(ts_10s_df),
    }
    if not quiet:
        print(
            f"{recording_id:10s} | beats={summary['beats']:6d} | "
            f"spindles={summary['spindles']:5d} (coupled={n_cpl:4d}) | "
            f"sw={summary['slow_waves']:5d} | ts_1s={summary['ts_1s']:5d}"
        )
    return summary


def _worker(task: tuple) -> dict[str, object]:
    """ProcessPoolExecutor worker unpacking `(edf_name, channels, ts_channel, stages, overwrite)`."""
    edf_name, channels, ts_channel, stages, overwrite = task
    return build_for_recording(
        edf_name,
        channels=channels,
        ts_channel=ts_channel,
        stages=stages,
        overwrite=overwrite,
        quiet=True,
    )


def combine_per_recording_tables(recording_ids: list[str] | None = None) -> dict[str, int]:
    """Concatenate per-recording CSVs into combined tables in `outputs/coupling_dataset/`.

    Parameters
    ----------
    recording_ids : list[str] | None, optional
        Subset of recording stems to combine; if None, combines all CSVs found.

    Returns
    -------
    dict[str, int]
        Mapping from table name to total combined row count.
    """
    COUPLING_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    row_counts: dict[str, int] = {}
    for tname in TABLE_NAMES:
        src_dir = PER_RECORDING_DIR / tname
        if recording_ids is not None:
            csv_paths = [src_dir / f"{rid}.csv" for rid in recording_ids if (src_dir / f"{rid}.csv").exists()]
        else:
            csv_paths = sorted(src_dir.glob("*.csv"))
        out_path = COUPLING_DATASET_DIR / f"{tname}.csv"
        total = 0
        with open(out_path, "w", encoding="utf-8", newline="") as out_f:
            header_written = False
            for p in csv_paths:
                with open(p, "r", encoding="utf-8", newline="") as in_f:
                    header = in_f.readline()
                    if not header:
                        continue
                    if not header_written:
                        out_f.write(header)
                        header_written = True
                    for line in in_f:
                        out_f.write(line)
                        total += 1
        row_counts[tname] = total
        print(f"Combined {tname:14s}: {total:8,d} rows -> {out_path.relative_to(PROJECT_ROOT)}")
    return row_counts


def build_all(
    files: list[str] | None = None,
    channels: list[str] | None = None,
    ts_channel: str = "C3",
    stages: tuple[int, ...] = DEFAULT_NREM_STAGES,
    overwrite: bool = True,
    workers: int | None = None,
    combine: bool = True,
) -> None:
    """Runs the coupling dataset builder across all (or selected) EDF recordings."""
    if files:
        by_stem = {p.stem: p.name for p in edf_files}
        target_names = [by_stem.get(Path(f).stem, f) for f in files]
    else:
        target_names = [p.name for p in sorted(edf_files)]

    tasks = [(fn, channels, ts_channel, stages, overwrite) for fn in target_names]
    n_workers = min(workers if workers is not None else (os.cpu_count() or 1), 4, max(len(tasks), 1))
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            summaries = list(pool.map(_worker, tasks))
    else:
        summaries = [_worker(t) for t in tasks]

    for s in summaries:
        if s.get("skipped"):
            print(f"{s['recording_id']:10s} | skipped (exists)")
        else:
            print(
                f"{s['recording_id']:10s} | beats={s['beats']:6d} | "
                f"spindles={s['spindles']:5d} (coupled={s['coupled_spindles']:4d}) | "
                f"sw={s['slow_waves']:5d} | ts_1s={s['ts_1s']:5d}"
            )

    if combine:
        rec_ids = [Path(fn).stem for fn in target_names] if files else None
        combine_per_recording_tables(recording_ids=rec_ids)


def main() -> None:
    """CLI entrypoint for building per-recording and combined coupling CSV tables."""
    parser = argparse.ArgumentParser(
        description=(
            "Build linked beat-, event-, and uniform-grid CSV tables for "
            "slow-wave, sleep-spindle, and autonomic/infraslow HRV coupling."
        )
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=None,
        help="Optional subset of EDF filenames or stems (default: all EDFs in Guildford/).",
    )
    parser.add_argument(
        "--channels",
        nargs="+",
        default=None,
        help="EEG channels for spindle/SW event tables (default: all 12 scalp EEG channels).",
    )
    parser.add_argument(
        "--ts-channel",
        default="C3",
        help="Primary EEG channel for uniform timeseries grids (default: C3).",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Skip recordings whose per-recording CSVs already exist.",
    )
    parser.add_argument(
        "--no-combine",
        action="store_true",
        help="Do not write combined multi-recording CSVs.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Parallel worker processes across recordings (default: min(4, CPU count)).",
    )
    args = parser.parse_args()

    build_all(
        files=args.files,
        channels=args.channels,
        ts_channel=args.ts_channel,
        overwrite=not args.no_overwrite,
        workers=args.workers,
        combine=not args.no_combine,
    )


if __name__ == "__main__":
    main()
