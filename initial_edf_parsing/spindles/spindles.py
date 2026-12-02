"""
Sleep Spindle Detection & CSV I/O Utilities
===========================================
Contains clean implementations of:
1. detect_custom_spindles: Fast SciPy bandpass (11-16 Hz) + Hilbert envelope.
2. detect_custom_spindles_bridged: Dip-tolerant Hilbert detector that bridges short dips
   below threshold when surrounding segments peak well above threshold.
3. detect_yasa_spindles: Standard YASA detector (Lacourse et al., 2019).
4. detect_yasa_spindles_multichannel: Per-channel YASA detection with channel-specific masks.
5. save_spindles_csv / load_spindles_csv / load_yasa_spindles_csv: Standardized
   YASA spindle CSV serialization and loading utilities.
"""

import csv
from pathlib import Path
import sys
import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt
import yasa

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from initial_edf_parsing.core.reading_working import STAGE_NAMES, contiguous_runs

SPINDLES_CSV_DIR = (
    PROJECT_ROOT / "outputs" / "spindles_csv"
    if (PROJECT_ROOT / "outputs" / "spindles_csv").exists()
    else Path(__file__).resolve().parent / "spindles_csv"
)

CSV_COLUMNS = [
    "start_s",
    "end_s",
    "length_s",
    "sleep_stage",
    "amplitude_uV",
    "frequency_Hz",
    "n_channels",
]


def detect_custom_spindles_bridged(
    signal: np.ndarray,
    fs: int,
    is_n2: np.ndarray,
    freq_range=(11, 16),
    std_thresh=1.5,
    peak_std_thresh=2.0,
    max_dip_sec=0.2,
    min_part_sec=0.05,
    duration=(0.5, 2.5),
    detect_mask: np.ndarray | None = None,
    sigma: np.ndarray | None = None,
    envelope: np.ndarray | None = None,
    compute_spectral: bool = True,
) -> list[dict]:
    """Detects sleep spindles via 11-16 Hz bandpass + Hilbert envelope thresholding,
    optionally bridging brief dips below `std_thresh` when surrounding peaks exceed
    `peak_std_thresh` (set `max_dip_sec=0.0, min_part_sec=0.0` for standard detection).
    """
    if detect_mask is None:
        detect_mask = is_n2

    if sigma is None:
        sos = butter(4, freq_range, btype="bandpass", fs=fs, output="sos")
        sigma = sosfiltfilt(sos, signal)
    if envelope is None:
        envelope = np.abs(hilbert(sigma))

    env_mean = float(np.mean(envelope[is_n2]))
    env_std = float(np.std(envelope[is_n2]))
    thresh = env_mean + std_thresh * env_std
    high_thresh = env_mean + peak_std_thresh * env_std

    min_part_samples = int(min_part_sec * fs)
    max_dip_samples = int(max_dip_sec * fs)
    min_samples = int(duration[0] * fs)
    max_samples = int(duration[1] * fs)

    raw_segments = contiguous_runs(
        (envelope > thresh) & detect_mask, min_len=max(1, min_part_samples)
    )

    if max_dip_samples > 0:
        merged_segments: list[tuple[int, int]] = []
        for s, e in raw_segments:
            if merged_segments:
                prev_s, prev_e = merged_segments[-1]
                if (s - prev_e) <= max_dip_samples and np.all(detect_mask[prev_e:s]):
                    combined_peak = max(
                        float(np.max(envelope[prev_s:prev_e])),
                        float(np.max(envelope[s:e])),
                    )
                    if combined_peak >= high_thresh:
                        merged_segments[-1] = (prev_s, e)
                        continue
            merged_segments.append((s, e))
    else:
        merged_segments = raw_segments

    if compute_spectral:
        nfft = 4 * fs
        fft_freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
        f_mask = (fft_freqs >= freq_range[0]) & (fft_freqs <= freq_range[1])

    spindles = []
    for s, e in merged_segments:
        if min_samples <= (e - s) <= max_samples:
            ev = {
                "start": int(s),
                "end": int(e),
                "dur": float((e - s) / fs),
            }
            if compute_spectral:
                seg = sigma[s:e] * np.hanning(e - s)
                psd = np.abs(np.fft.rfft(seg, n=nfft)) ** 2
                ev["peak_amp"] = float(np.max(np.abs(signal[s:e])))
                ev["freq"] = float(fft_freqs[f_mask][np.argmax(psd[f_mask])])
            spindles.append(ev)
    return spindles


def detect_custom_spindles(
    signal: np.ndarray,
    fs: int,
    is_n2: np.ndarray,
    freq_range=(11, 16),
    std_thresh=1.5,
    duration=(0.5, 2.5),
    detect_mask: np.ndarray | None = None,
    sigma: np.ndarray | None = None,
    envelope: np.ndarray | None = None,
    compute_spectral: bool = True,
) -> list[dict]:
    """Detects sleep spindles using 11-16 Hz bandpass filtering and Hilbert envelope thresholding."""
    return detect_custom_spindles_bridged(
        signal,
        fs,
        is_n2,
        freq_range=freq_range,
        std_thresh=std_thresh,
        peak_std_thresh=std_thresh,
        max_dip_sec=0.0,
        min_part_sec=0.0,
        duration=duration,
        detect_mask=detect_mask,
        sigma=sigma,
        envelope=envelope,
        compute_spectral=compute_spectral,
    )


def detect_yasa_spindles(
    signal: np.ndarray,
    fs: int,
    hypnogram: np.ndarray,
    artefacts: np.ndarray,
    art_idx: int,
    stage_code: int | tuple[int, ...] = 2,
    freq_sp=(11, 16),
) -> list[dict]:
    """Detects sleep spindles using YASA (Lacourse et al., 2019) on artifact-masked epochs."""
    include = (stage_code,) if isinstance(stage_code, int) else tuple(stage_code)
    clean_hypno = np.asarray(hypnogram, dtype=np.int16).copy()
    clean_hypno[artefacts[:, art_idx] != 0] = -1

    sp = yasa.spindles_detect(
        signal,
        fs,
        ch_names=["EEG"],
        hypno=clean_hypno,
        include=include,
        freq_sp=freq_sp,
    )
    df = sp.summary() if sp is not None else None

    spindles = []
    if df is not None and len(df) > 0:
        for _, row in df.iterrows():
            s_idx = int(row["Start"] * fs)
            e_idx = int((row["Start"] + row["Duration"]) * fs)
            if np.all(artefacts[s_idx:e_idx, art_idx] == 0):
                spindles.append(
                    {
                        "start": s_idx,
                        "end": e_idx,
                        "dur": float(row["Duration"]),
                        "peak_amp": float(row["Amplitude"]),
                        "freq": float(row["Frequency"]),
                    }
                )
    return spindles


def detect_yasa_spindles_multichannel(
    signals: dict[str, np.ndarray],
    fs: int,
    hypnogram: np.ndarray,
    artefacts: np.ndarray,
    art_idx_map: dict[str, int],
    stage_code: int | tuple[int, ...] = 2,
    freq_sp=(11, 16),
) -> dict[str, list[dict]]:
    """Detects YASA spindles per channel using each channel's own artifact-masked baseline."""
    return {
        ch: detect_yasa_spindles(
            signals[ch],
            fs,
            hypnogram,
            artefacts,
            art_idx_map[ch],
            stage_code=stage_code,
            freq_sp=freq_sp,
        )
        for ch in signals
    }


def detect_all_spindles(
    signal: np.ndarray,
    fs: int,
    hypnogram: np.ndarray,
    artefacts: np.ndarray,
    art_idx: int,
) -> tuple[list[dict], list[dict]]:
    """Runs both Custom and YASA detectors on clean N2 sleep."""
    is_n2 = (hypnogram == 2) & (artefacts[:, art_idx] == 0)
    custom = detect_custom_spindles(signal, fs, is_n2)
    yasa_sp = detect_yasa_spindles(signal, fs, hypnogram, artefacts, art_idx)
    return custom, yasa_sp


def create_spindle_mask(
    n_samples: int,
    spindles: list[dict],
    as_int: bool = False,
) -> np.ndarray:
    """Constructs a 1D boolean (or 0/1 integer) array where 1 (True) indicates a spindle."""
    mask = np.zeros(n_samples, dtype=np.int8 if as_int else bool)
    for sp in spindles:
        mask[sp["start"] : sp["end"]] = 1 if as_int else True
    return mask


# ==============================================================================
# Multi-Channel Coincidence & Overlap Filtering
# ==============================================================================
def compute_coincidence_mask(
    spindles_by_channel: dict[str, list[dict]],
    n_samples: int,
) -> np.ndarray:
    """Sums binary spindle masks across all channels -> shape (n_samples,) with values 0..N."""
    coincidence_count = np.zeros(n_samples, dtype=np.int8)
    for sp_list in spindles_by_channel.values():
        coincidence_count += create_spindle_mask(n_samples, sp_list, as_int=True)
    return coincidence_count


def annotate_multichannel_coincidence(
    target_spindles: list[dict],
    spindles_by_channel: dict[str, list[dict]],
    n_samples: int,
) -> list[dict]:
    """Annotates each spindle in `target_spindles` with `n_channels` (peak simultaneous active channels)."""
    coincidence_count = compute_coincidence_mask(spindles_by_channel, n_samples)
    annotated = []
    for sp in target_spindles:
        s, e = sp["start"], sp["end"]
        n_ch = int(np.max(coincidence_count[s:e])) if e > s else 1
        annotated.append({**sp, "n_channels": max(1, n_ch)})
    return annotated


def filter_spindles_min_coincidence(
    target_spindles: list[dict],
    spindles_by_channel: dict[str, list[dict]] | None = None,
    n_samples: int | None = None,
    min_channels: int = 5,
) -> list[dict]:
    """Keeps only spindles where at least `min_channels` EEG channels are simultaneously active."""
    if spindles_by_channel is not None and n_samples is not None:
        target_spindles = annotate_multichannel_coincidence(
            target_spindles, spindles_by_channel, n_samples
        )
    return [
        sp for sp in target_spindles if int(sp.get("n_channels", 1)) >= min_channels
    ]


# ==============================================================================
# CSV Serialization & Loading Utilities (YASA)
# ==============================================================================
def get_spindle_csv_path(
    edf_name: str,
    base_dir: Path = SPINDLES_CSV_DIR,
) -> Path:
    """Returns the canonical YASA CSV path `spindles_csv/yasa/<recording_stem>.csv`."""
    stem = Path(edf_name).stem
    return base_dir / "yasa" / f"{stem}.csv"


def save_spindles_csv(
    csv_path: Path | str,
    spindles: list[dict],
    fs: int,
    hypnogram: np.ndarray,
) -> Path:
    """Writes detected spindles to a standardized CSV file."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        for sp in spindles:
            stage_code = int(hypnogram[sp["start"]])
            writer.writerow(
                [
                    f"{sp['start'] / fs:.2f}",
                    f"{sp['end'] / fs:.2f}",
                    f"{sp['dur']:.2f}",
                    STAGE_NAMES.get(stage_code, str(stage_code)),
                    f"{sp['peak_amp']:.2f}",
                    f"{sp['freq']:.2f}",
                    int(sp.get("n_channels", 1)),
                ]
            )
    return csv_path


def load_spindles_csv(
    csv_path: Path | str,
    fs: int,
    allowed_stages: set[str] | tuple[str, ...] | None = None,
    min_channels: int = 1,
) -> list[dict]:
    """Loads spindles from a CSV file and converts timestamps to sample indices at rate `fs`."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return []

    stage_filter = set(allowed_stages) if allowed_stages is not None else None
    spindles: list[dict] = []

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            stage_str = row.get("sleep_stage", "").strip()
            if stage_filter is not None and stage_str not in stage_filter:
                continue
            n_ch_raw = row.get("n_channels")
            n_channels = (
                int(n_ch_raw) if (n_ch_raw is not None and n_ch_raw != "") else 1
            )
            if n_channels < min_channels:
                continue

            start_s = float(row["start_s"])
            end_s = float(row["end_s"])
            dur_s = float(row.get("length_s", end_s - start_s))
            amp_uv = float(row.get("amplitude_uV", 0.0))
            freq_hz = float(row.get("frequency_Hz", 0.0))

            spindles.append(
                {
                    "start": int(round(start_s * fs)),
                    "end": int(round(end_s * fs)),
                    "dur": dur_s,
                    "peak_amp": amp_uv,
                    "freq": freq_hz,
                    "stage": stage_str,
                    "n_channels": n_channels,
                }
            )
    return spindles


def load_yasa_spindles_csv(
    edf_name: str,
    fs: int,
    allowed_stages: set[str] | tuple[str, ...] | None = None,
    min_channels: int = 1,
    base_dir: Path = SPINDLES_CSV_DIR,
) -> list[dict]:
    """Loads pre-exported YASA CSV spindles for a recording."""
    stem = Path(edf_name).stem
    csv_path = get_spindle_csv_path(edf_name, base_dir=base_dir)
    if not csv_path.exists():
        legacy_path = base_dir / f"{stem}.csv"
        if legacy_path.exists():
            csv_path = legacy_path
    return load_spindles_csv(
        csv_path, fs, allowed_stages=allowed_stages, min_channels=min_channels
    )
