"""Core EDF/hypart I/O, NeuroKit2 ECG R-peak extraction, sleep-window parsing, and hypnogram plotting.

Inputs:
    Raw `.edf` polysomnography recordings in `Guildford/` (256 Hz EEG in uV, ECG in mV),
    run-length encoded `.hypart` stage/artifact files in `Guildford/hypart/`,
    and `Bed-Wake_times_25MAY2010_final.csv` for Lights-Off / Lights-On timestamps.
Outputs:
    In-memory NumPy signal arrays, integer hypnogram/artifact masks, R-peak sample indices,
    sleep-window boundaries in seconds, and standardized Matplotlib hypnogram axes.
"""

from datetime import datetime
from pathlib import Path
import warnings
import neurokit2 as nk
import numpy as np
import pyedflib

from initial_edf_parsing.core.constants import (
    ECG_CHANNEL,
    EEG_CHANNELS,
    HYP_Y_LABELS,
    STAGE_COLORS,
    STAGE_NAMES,
    STAGE_SHORT,
    STAGE_TO_HYP_Y,
)
from initial_edf_parsing.core.paths import (
    BED_WAKE_CSV,
    DATA_DIR,
    HYPART_DIR,
    PROJECT_ROOT,
)
from initial_edf_parsing.core.signals import (
    contiguous_runs,
    interpolate_short_gaps,
    rolling_nanmean,
)

# Sorted list of all raw EDF paths available in `Guildford/`
edf_files = sorted(DATA_DIR.glob("*.edf"))
# In-memory cache of parsed Lights-Off / Lights-On windows keyed by resolved CSV path
_BED_WAKE_CACHE: dict[Path, dict[str, tuple[float, float]]] = {}


def read_edf(file_path: Path | str, channels: list[str] | None = None) -> dict:
    """Reads an EDF file and returns signals, sampling rates, and channel labels.

    Parameters
    ----------
    file_path : Path | str
        Path to the .edf file.
    channels : list[str] | None, optional
        Specific channel labels to read (e.g. ['C3', 'A2']).
        If None, reads all available channels.

    Returns
    -------
    dict with keys:
        - 'filename': str
        - 'labels': list of loaded channel labels
        - 'sample_rates': list of sampling rates (one per label)
        - 'signals': dict mapping label -> 1D numpy array
        - 'fs': dict mapping label -> sample rate (convenient lookup)
    """
    # Step 1: Resolve path and open EDF header/signal reader
    file_path = Path(file_path)

    with pyedflib.EdfReader(str(file_path)) as edf:
        all_labels = edf.getSignalLabels()
        target_labels = channels if channels is not None else all_labels

        signals = {}
        sample_rates = []
        loaded_labels = []

        # Step 2: Read each requested channel into a 1D float64 array and record its sampling rate (Hz)
        for label in target_labels:
            if label not in all_labels:
                raise ValueError(
                    f"Channel '{label}' not found in {file_path.name}. "
                    f"Available channels: {all_labels}"
                )
            idx = all_labels.index(label)
            signals[label] = edf.readSignal(idx)
            fs = edf.getSampleFrequency(idx)
            sample_rates.append(fs)
            loaded_labels.append(label)

    return {
        "filename": file_path.name,
        "labels": loaded_labels,
        "sample_rates": sample_rates,
        "signals": signals,
        "fs": dict(zip(loaded_labels, sample_rates)),
    }


def load_hypart(file_path: Path | str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Loads hypnogram and artifact matrix from a .hypart file using vectorized RLE decoding.

    Parameters
    ----------
    file_path : Path | str
        Path to the .hypart file.

    Returns
    -------
    hypnogram : np.ndarray (shape: [n_samples,], dtype: int8)
        Sleep stage per sample (0: REM, 1: N1, 2: N2, 3: N3, 4: N4, 5: Wake, 6: Movement, 9: Unscored).
    artefacts : np.ndarray (shape: [n_samples, n_art_channels], dtype: int8)
        Artifact flags matrix (0 = clean).
    art_channels : list[str]
        Names of the artifact channels corresponding to columns in `artefacts`.
    """
    file_path = Path(file_path)

    with open(file_path, "r") as f:
        lines = f.readlines()

    # Step 1: Decode Hypnogram: line 0 is "Hypno,stage0,dur0,stage1,dur1,..."
    # Reshape pairs into (n_runs, 2) and expand each stage code by its sample duration
    raw_hyp = lines[0].strip().split(",")
    dur_col_hyp = np.array(raw_hyp[1:], dtype=np.int32).reshape(-1, 2)
    hypnogram = np.repeat(dur_col_hyp[:, 0], dur_col_hyp[:, 1]).astype(np.int8)

    # Step 2: Decode Artifact channels: each remaining line is "<chan_label>,flag0,dur0,flag1,dur1,..."
    art_channels = []
    art_list = []

    for line in lines[1:]:
        parts = line.strip().split(",")
        art_channels.append(parts[0])
        enart = np.array(parts[1:], dtype=np.int32).reshape(-1, 2)
        art_list.append(np.repeat(enart[:, 0], enart[:, 1]).astype(np.int8))

    # Step 3: Stack 1D artifact arrays column-wise into shape (n_samples, n_art_channels)
    artefacts = np.column_stack(art_list)
    return hypnogram, artefacts, art_channels


def load_recording(edf_name: str, channel: str):
    """Loads one EEG channel together with its hypnogram and artifact flags.

    Parameters
    ----------
    edf_name : str
        File name inside DATA_DIR, e.g. "BB0008_SP2.edf".
    channel : str
        EEG channel label, e.g. "C3" or "P3".

    Returns
    -------
    signal : np.ndarray
        The EEG signal of the channel.
    fs : int
        Sampling rate in Hz.
    hypnogram : np.ndarray
        Sleep stage per sample.
    artefacts : np.ndarray
        Artifact flag matrix (0 = clean).
    art_idx : int
        Column of `artefacts` belonging to this channel (e.g. "ArtiFFT C3-A2").
    """
    # Step 1: Resolve matching .edf and .hypart paths
    edf_path = DATA_DIR / edf_name
    hypart_path = HYPART_DIR / f"{edf_path.stem}.hypart"

    # Step 2: Load the requested EEG channel (uV) and its sampling rate (Hz)
    edf_data = read_edf(edf_path, channels=[channel])
    signal = edf_data["signals"][channel]
    fs = int(edf_data["sample_rates"][0])

    # Step 3: Load sleep-stage hypnogram and artifact matrix, then match channel's artifact column
    hypnogram, artefacts, art_channels = load_hypart(hypart_path)

    # Left channels are referenced to A2, right channels to A1 (e.g. "ArtiFFT C4-A1")
    matches = [i for i, name in enumerate(art_channels) if name.startswith(f"ArtiFFT {channel}-")]
    if not matches:
        raise ValueError(f"No artifact channel for '{channel}'. Available: {art_channels}")
    art_idx = matches[0]

    return signal, fs, hypnogram, artefacts, art_idx


def load_multichannel_recording(
    edf_name: str, channels: list[str] | tuple[str, ...] | None = None
) -> tuple[dict[str, np.ndarray], int, np.ndarray, np.ndarray, dict[str, int]]:
    """Loads multiple EEG channels (defaults to all 12 scalp channels) with hypnogram and artifact indices.

    Parameters
    ----------
    edf_name : str
        File name inside DATA_DIR, e.g. "BB0008_SP3.edf".
    channels : list[str] | tuple[str, ...] | None, optional
        EEG channel labels to load. Defaults to `EEG_CHANNELS` (all 12 scalp channels).

    Returns
    -------
    signals : dict[str, np.ndarray]
        Mapping of channel label -> 1D signal array.
    fs : int
        Sampling rate in Hz.
    hypnogram : np.ndarray
        Sleep stage per sample.
    artefacts : np.ndarray
        Artifact flag matrix (0 = clean).
    art_idx_map : dict[str, int]
        Mapping of channel label -> column index in `artefacts`.
    """
    target_channels = list(channels) if channels is not None else list(EEG_CHANNELS)
    edf_path = DATA_DIR / edf_name
    hypart_path = HYPART_DIR / f"{edf_path.stem}.hypart"

    edf_data = read_edf(edf_path, channels=target_channels)
    signals = edf_data["signals"]
    fs = int(edf_data["sample_rates"][0])

    hypnogram, artefacts, art_channels = load_hypart(hypart_path)

    art_idx_map: dict[str, int] = {}
    for ch in target_channels:
        matches = [
            i for i, name in enumerate(art_channels) if name.startswith(f"ArtiFFT {ch}-")
        ]
        if not matches:
            raise ValueError(f"No artifact channel for '{ch}'. Available: {art_channels}")
        art_idx_map[ch] = matches[0]

    return signals, fs, hypnogram, artefacts, art_idx_map


def detect_ecg_rpeaks(
    ecg_raw: np.ndarray,
    fs: int,
    clean_method: str = "neurokit",
    peaks_method: str = "neurokit",
    correct_artifacts: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Cleans an ECG trace and detects R-peaks using NeuroKit2.

    Parameters
    ----------
    ecg_raw : np.ndarray
        Raw 1D ECG signal array (mV).
    fs : int
        Sampling rate in Hz.
    clean_method : str, optional
        Cleaning method passed to `nk.ecg_clean`. Defaults to "neurokit".
    peaks_method : str, optional
        Peak detection method passed to `nk.ecg_peaks`. Defaults to "neurokit".
    correct_artifacts : bool, optional
        Whether to apply NeuroKit2 artifact correction in `nk.ecg_peaks`.
        Defaults to False.

    Returns
    -------
    ecg_clean : np.ndarray
        Cleaned ECG signal in original polarity (mV).
    rpeaks : np.ndarray
        Sorted unique integer sample indices of detected R-peaks.
    polarity : float
        Detected dominant QRS polarity (+1.0 or -1.0).
    """
    # Step 1: Clean raw ECG (high-pass / powerline removal) using NeuroKit2
    ecg_arr = np.asarray(ecg_raw, dtype=np.float64)
    if ecg_arr.size == 0:
        return ecg_arr, np.array([], dtype=int), 1.0

    ecg_clean = np.asarray(
        nk.ecg_clean(ecg_arr, sampling_rate=fs, method=clean_method),
        dtype=np.float64,
    )

    # Step 2: Detect lead polarity with NeuroKit2 on a representative subset (<= 3 min)
    # because nk.ecg_invert's rolling window scales super-linearly on full-night traces.
    win_len = int(60 * fs)
    if ecg_clean.size > 3 * win_len:
        # Sample 1-min windows at 25%, 50%, and 75% of the recording
        centers = (ecg_clean.size // 4, ecg_clean.size // 2, (3 * ecg_clean.size) // 4)
        half = win_len // 2
        polarity_probe = np.concatenate(
            [ecg_clean[c - half : c + half] for c in centers]
        )
    else:
        polarity_probe = ecg_clean

    _, is_inverted = nk.ecg_invert(polarity_probe, sampling_rate=fs)
    polarity = -1.0 if is_inverted else 1.0
    # Step 3: Orient R-peaks upward and detect R-peak sample indices
    ecg_oriented = ecg_clean * polarity

    _, info = nk.ecg_peaks(
        ecg_oriented,
        sampling_rate=fs,
        method=peaks_method,
        correct_artifacts=correct_artifacts,
    )
    rpeaks_raw = np.asarray(info.get("ECG_R_Peaks", []), dtype=int)
    # Ensure strictly ascending, deduplicated integer sample indices
    rpeaks = np.unique(rpeaks_raw).astype(int)
    return ecg_clean, rpeaks, polarity


def load_ecg(
    edf_name: str,
    channel: str = ECG_CHANNEL,
    clean_method: str = "neurokit",
    peaks_method: str = "neurokit",
    correct_artifacts: bool = False,
) -> dict:
    """Loads the ECG channel from an EDF recording and extracts cleaned signal and R-peaks.

    Parameters
    ----------
    edf_name : str
        File name inside DATA_DIR, e.g. "BB0008_SP3.edf".
    channel : str, optional
        ECG channel label in the EDF file. Defaults to `ECG_CHANNEL` ("ECG1 ECG2").
    clean_method : str, optional
        Cleaning method passed to `detect_ecg_rpeaks`. Defaults to "neurokit".
    peaks_method : str, optional
        Peak detection method passed to `detect_ecg_rpeaks`. Defaults to "neurokit".
    correct_artifacts : bool, optional
        Whether to apply NeuroKit2 artifact correction. Defaults to False.

    Returns
    -------
    dict with keys:
        - 'ecg_raw': 1D numpy array (mV)
        - 'ecg_clean': 1D numpy array (NeuroKit2 cleaned, mV)
        - 'fs': int sampling rate in Hz
        - 'rpeaks': 1D integer numpy array of R-peak sample indices
        - 'polarity': float (+1.0 or -1.0)
        - 'y_lim_mv': float recommended symmetric y-axis limit in mV
    """
    edf_path = DATA_DIR / edf_name
    edf_data = read_edf(edf_path, channels=[channel])
    ecg_raw = np.asarray(edf_data["signals"][channel], dtype=np.float64)
    fs = int(edf_data["sample_rates"][0])

    ecg_clean, rpeaks, polarity = detect_ecg_rpeaks(
        ecg_raw,
        fs,
        clean_method=clean_method,
        peaks_method=peaks_method,
        correct_artifacts=correct_artifacts,
    )
    p998 = float(np.percentile(np.abs(ecg_clean), 99.8)) if len(ecg_clean) > 0 else 0.5
    y_lim_mv = float(np.clip(np.ceil(p998 * 1.35 * 20.0) / 20.0, 0.20, 2.0))

    return {
        "ecg_raw": ecg_raw,
        "ecg_clean": ecg_clean,
        "fs": fs,
        "rpeaks": rpeaks,
        "polarity": polarity,
        "y_lim_mv": y_lim_mv,
    }


def compute_epoch_ecg_stats(
    rpeaks: np.ndarray, start: int, end: int, fs: int
) -> dict:
    """Computes beat count, heart rate, and time-domain HRV stats via NeuroKit2 (`hrv_time`).

    Parameters
    ----------
    rpeaks : np.ndarray
        Sorted integer array of R-peak sample indices for the recording.
    start : int
        Epoch start sample index (inclusive).
    end : int
        Epoch end sample index (exclusive).
    fs : int
        Sampling rate in Hz.

    Returns
    -------
    dict with keys 'rpeaks', 'n_beats', 'hr_bpm', 'mean_rr_ms', 'sdnn_ms', 'rmssd_ms'.
    """
    # Step 1: Select R-peaks falling inside [start, end); need >= 2 beats for an R-R interval
    ep_peaks = rpeaks[(rpeaks >= start) & (rpeaks < end)]
    n_beats = int(len(ep_peaks))
    if n_beats < 2:
        return {
            "rpeaks": ep_peaks,
            "n_beats": n_beats,
            "hr_bpm": float("nan"),
            "mean_rr_ms": float("nan"),
            "sdnn_ms": float("nan"),
            "rmssd_ms": float("nan"),
        }

    # Step 2: Compute time-domain HRV (MeanNN, SDNN, RMSSD in ms) and instantaneous HR (bpm)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hrv_df = nk.hrv_time(ep_peaks, sampling_rate=fs)
        rate = np.asarray(
            nk.ecg_rate(ep_peaks, sampling_rate=fs, interpolation_method="linear"),
            dtype=np.float64,
        )

    # Step 3: Extract summary scalars with fallback to 60000 / mean_rr_ms if rate is empty
    mean_rr_ms = float(hrv_df["HRV_MeanNN"].iloc[0]) if "HRV_MeanNN" in hrv_df else float("nan")
    sdnn_ms = float(hrv_df["HRV_SDNN"].iloc[0]) if "HRV_SDNN" in hrv_df else float("nan")
    rmssd_ms = float(hrv_df["HRV_RMSSD"].iloc[0]) if "HRV_RMSSD" in hrv_df else float("nan")
    if np.any(np.isfinite(rate)):
        hr_bpm = float(np.nanmean(rate))
    elif np.isfinite(mean_rr_ms) and mean_rr_ms > 0:
        hr_bpm = float(60000.0 / mean_rr_ms)
    else:
        hr_bpm = float("nan")
    return {
        "rpeaks": ep_peaks,
        "n_beats": n_beats,
        "hr_bpm": hr_bpm,
        "mean_rr_ms": mean_rr_ms,
        "sdnn_ms": sdnn_ms,
        "rmssd_ms": rmssd_ms,
    }


def _parse_bed_wake_dt(date_str: str, time_str: str) -> datetime:
    """Parses semicolon-separated Guildford bed/wake date and time strings into a `datetime`."""
    text = f"{date_str.strip()} {time_str.strip()}"
    for fmt in ("%d-%b-%y %H:%M:%S", "%d-%b-%y %H:%M"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            pass
    raise ValueError(f"Unrecognized date/time format: {text!r}")


def load_bed_wake_windows(csv_path: Path = BED_WAKE_CSV) -> dict[str, tuple[float, float]]:
    """Parses Lights-Off and Lights-On offsets (seconds from EDF start) per recording, with caching.

    Args:
        csv_path: Path to `Bed-Wake_times_25MAY2010_final.csv` (semicolon-delimited).

    Returns:
        Dict mapping recording stem (e.g. `'BB0008_SP2'`) -> `(lights_off_sec, lights_on_sec)`.
    """
    resolved = Path(csv_path).resolve()
    if resolved in _BED_WAKE_CACHE:
        return dict(_BED_WAKE_CACHE[resolved])

    windows: dict[str, tuple[float, float]] = {}
    for line in resolved.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split(";")
        if len(parts) < 8:
            continue
        subj = parts[0].strip()
        night = parts[1].strip()
        # Columns: subject; night; edf_start_date; edf_start_time; lights_off_date; lights_off_time; lights_on_date; lights_on_time
        t_start = _parse_bed_wake_dt(parts[2], parts[3])
        t_off = _parse_bed_wake_dt(parts[4], parts[5])
        t_on = _parse_bed_wake_dt(parts[6], parts[7])
        windows[f"{subj}_SP{night}"] = (
            (t_off - t_start).total_seconds(),
            (t_on - t_start).total_seconds(),
        )
    _BED_WAKE_CACHE[resolved] = windows
    return dict(windows)


def get_sleep_window_sec(stem_or_name: str, csv_path: Path = BED_WAKE_CSV) -> tuple[float, float]:
    """Returns `(lights_off_sec, lights_on_sec)` relative to EDF start for one recording."""
    stem = Path(stem_or_name).stem
    windows = load_bed_wake_windows(csv_path)
    if stem not in windows:
        raise ValueError(f"{stem} not found in {csv_path}")
    return windows[stem]


def plot_hypnogram_step(
    ax,
    t_x: np.ndarray,
    hyp_codes: np.ndarray,
    *,
    xlim: tuple[float, float] | None = None,
    mid_x: float | None = None,
) -> None:
    """Plots a standardized inverted sleep-stage hypnogram (Wake=top down to N4=bottom).

    Args:
        ax: Matplotlib `Axes` to draw onto.
        t_x: 1D time-axis array (hours or seconds) aligned with `hyp_codes`.
        hyp_codes: 1D array of integer R&K stage codes (codes outside `STAGE_TO_HYP_Y` plot as gaps).
        xlim: Optional `(xmin, xmax)` x-axis limits.
        mid_x: Optional x-coordinate for a vertical dashed mid-sleep reference line.
    """
    codes = np.asarray(hyp_codes)
    hyp_plot = np.full(len(codes), np.nan, dtype=float)
    for code, y_val in STAGE_TO_HYP_Y.items():
        hyp_plot[codes == code] = y_val
    # `where='post'` holds each epoch's stage flat until the next epoch boundary
    ax.step(t_x, hyp_plot, where="post", color="#222222", linewidth=1.2, zorder=2)
    if mid_x is not None:
        ax.axvline(mid_x, color="#555555", linestyle="--", linewidth=1.1, alpha=0.8)
    ax.set_yticks(range(len(HYP_Y_LABELS)))
    ax.set_yticklabels(HYP_Y_LABELS, fontsize=8.5)
    ax.set_ylim(-0.4, 5.4)
    # Invert y-axis so Wake (y=0) sits at the top and deep sleep N4 (y=5) sits at the bottom
    ax.invert_yaxis()
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.set_ylabel("Stage")
    ax.grid(True, linestyle="--", alpha=0.3)
