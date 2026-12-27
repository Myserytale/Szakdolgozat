"""
Sleep Spindle Detection & CSV I/O Utilities
===========================================
Core signal-processing and serialization module for sleep spindle analysis.

Inputs (typical):
    - `signal`: 1D EEG voltage trace in microvolts (µV), shape `(n_samples,)`,
      sampled at `fs` Hz (typically 256 Hz).
    - `hypnogram`: 1D integer sleep-stage array, shape `(n_samples,)`, at `fs` Hz
      (codes: 0=REM, 1=N1, 2=N2, 3=N3, 4=N4, 5=Wake, -1=unknown/excluded).
    - `artefacts`: 2D integer/boolean artifact matrix, shape `(n_samples, n_channels)`,
      where non-zero means artifacted.

Outputs:
    - Lists of spindle event dictionaries (`start`, `end` in sample indices;
      `dur` in seconds; `peak_amp` in µV; `freq` in Hz; optional `n_channels`, `stage`).
    - Standardized YASA spindle CSV files under `outputs/spindles_csv/yasa/<stem>.csv`.

Contains:
1. `detect_custom_spindles`: Fast SciPy bandpass (11-16 Hz) + Hilbert envelope.
2. `detect_custom_spindles_bridged`: Dip-tolerant Hilbert detector that bridges short dips
   below threshold when surrounding segments peak well above threshold.
3. `detect_yasa_spindles`: Standard YASA detector (Lacourse et al., 2019).
4. `detect_yasa_spindles_multichannel`: Per-channel YASA detection with channel-specific masks.
5. `save_spindles_csv` / `load_spindles_csv` / `load_yasa_spindles_csv`: Standardized
   YASA spindle CSV serialization and loading utilities.
"""

import csv
from pathlib import Path
import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt
import yasa

from initial_edf_parsing.core.constants import STAGE_NAMES
from initial_edf_parsing.core.paths import SPINDLES_CSV_DIR as _DEFAULT_SPINDLES_CSV_DIR
from initial_edf_parsing.core.reading_working import contiguous_runs

# Use the project-wide outputs/spindles_csv directory if it exists; otherwise fall
# back to a local folder next to this script so standalone runs still work.
SPINDLES_CSV_DIR = (
    _DEFAULT_SPINDLES_CSV_DIR
    if _DEFAULT_SPINDLES_CSV_DIR.exists()
    else Path(__file__).resolve().parent / "spindles_csv"
)

# Canonical column order for exported YASA spindle CSV files.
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
    """Detect sleep spindles via 11-16 Hz bandpass + Hilbert envelope thresholding.

    Optionally bridges brief envelope dips below `std_thresh` when surrounding
    segments peak above `peak_std_thresh` (set `max_dip_sec=0.0, min_part_sec=0.0`
    for standard non-bridged detection).

    Parameters
    ----------
    signal : np.ndarray
        1D EEG signal in µV, shape `(n_samples,)`.
    fs : int
        Sampling rate in Hz (e.g., 256).
    is_n2 : np.ndarray
        1D boolean mask, shape `(n_samples,)`, True on clean N2 samples used to
        compute the baseline envelope mean and standard deviation.
    freq_range : tuple[float, float]
        Sigma passband in Hz (default `(11, 16)`).
    std_thresh : float
        Entry/exit threshold in SDs above the clean-N2 envelope mean (default 1.5).
    peak_std_thresh : float
        Higher peak threshold in SDs required to bridge a dip between two nearby
        above-threshold segments (default 2.0).
    max_dip_sec : float
        Maximum gap duration in seconds allowed when bridging two segments (0 disables).
    min_part_sec : float
        Minimum duration in seconds of each raw above-threshold island before bridging.
    duration : tuple[float, float]
        Allowed final spindle duration `(min_sec, max_sec)` in seconds.
    detect_mask : np.ndarray | None
        Optional 1D boolean mask `(n_samples,)` restricting where spindles can be
        detected (defaults to `is_n2`).
    sigma : np.ndarray | None
        Optional precomputed 11-16 Hz bandpass-filtered signal in µV, `(n_samples,)`.
    envelope : np.ndarray | None
        Optional precomputed Hilbert amplitude envelope in µV, `(n_samples,)`.
    compute_spectral : bool
        If True, compute `peak_amp` (µV) and dominant `freq` (Hz) for each event.

    Returns
    -------
    list[dict]
        Spindle event dicts with keys `start` (int sample), `end` (int sample,
        exclusive), `dur` (float s), and (if `compute_spectral`) `peak_amp` (µV)
        and `freq` (Hz).
    """
    # Step 1: Choose which samples are eligible for spindle detection (defaults to clean N2).
    if detect_mask is None:
        detect_mask = is_n2

    # Step 2: Bandpass-filter the EEG to the 11-16 Hz spindle band and compute its amplitude envelope.
    # 4th-order Butterworth bandpass in second-order sections (SOS) for numerical
    # stability, applied forward-backward (`sosfiltfilt`) for zero phase distortion.
    if sigma is None:
        sos = butter(4, freq_range, btype="bandpass", fs=fs, output="sos")
        sigma = sosfiltfilt(sos, signal)
    # Analytic signal via Hilbert transform; taking |z| gives the instantaneous
    # amplitude envelope (in µV) of the 11-16 Hz sigma oscillation.
    if envelope is None:
        envelope = np.abs(hilbert(sigma))

    # Step 3: Compute baseline envelope mean/SD on clean N2 and set entry + peak thresholds.
    # Compute baseline statistics strictly on clean N2 samples so wake/artifact
    # bursts do not bias the spindle threshold.
    env_mean = float(np.mean(envelope[is_n2]))
    env_std = float(np.std(envelope[is_n2]))
    thresh = env_mean + std_thresh * env_std
    high_thresh = env_mean + peak_std_thresh * env_std

    # Convert time-domain parameters (seconds) into integer sample counts.
    min_part_samples = int(min_part_sec * fs)
    max_dip_samples = int(max_dip_sec * fs)
    min_samples = int(duration[0] * fs)
    max_samples = int(duration[1] * fs)

    # Step 4: Find contiguous islands where the envelope stays above the base threshold.
    # Discard tiny noise spikes shorter than `min_part_samples`.
    raw_segments = contiguous_runs(
        (envelope > thresh) & detect_mask, min_len=max(1, min_part_samples)
    )

    # Step 5: Bridge brief sub-threshold dips when at least one side has a strong peak.
    # Merge adjacent islands separated by <= max_dip_samples if the gap stays inside
    # `detect_mask` and either side reaches the stricter `high_thresh` peak criterion.
    if max_dip_samples > 0:
        merged_segments: list[tuple[int, int]] = []
        for span in raw_segments:
            if merged_segments:
                prev_s, prev_e = merged_segments[-1]
                if (span.start - prev_e) <= max_dip_samples and np.all(detect_mask[prev_e : span.start]):
                    combined_peak = max(
                        float(np.max(envelope[prev_s:prev_e])),
                        float(np.max(envelope[span.start : span.end])),
                    )
                    if combined_peak >= high_thresh:
                        # Extend the previous segment across the dip to the end of `span`.
                        merged_segments[-1] = (prev_s, span.end)
                        continue
            merged_segments.append((span.start, span.end))
    else:
        merged_segments = [(span.start, span.end) for span in raw_segments]

    # Step 6: Filter by allowed duration (0.5-2.5 s) and measure peak amplitude & frequency.
    # Precompute FFT frequency grid (4 s zero-padded -> 0.25 Hz bin spacing) and
    # boolean mask restricting peak-frequency search to `freq_range`.
    if compute_spectral:
        nfft = 4 * fs
        fft_freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
        f_mask = (fft_freqs >= freq_range[0]) & (fft_freqs <= freq_range[1])

    spindles = []
    for s, e in merged_segments:
        # Keep only events whose duration falls within [min_samples, max_samples].
        if min_samples <= (e - s) <= max_samples:
            ev = {
                "start": int(s),
                "end": int(e),
                "dur": float((e - s) / fs),
            }
            if compute_spectral:
                # Apply a Hann taper to reduce spectral leakage before zero-padded rFFT.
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
    """Detect sleep spindles using 11-16 Hz bandpass + Hilbert envelope thresholding.

    This is the standard (non-bridged) detector: it delegates to
    `detect_custom_spindles_bridged` with `max_dip_sec=0.0` and `min_part_sec=0.0`.
    See `detect_custom_spindles_bridged` for parameter shapes, units, and return schema.
    """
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
    """Detect sleep spindles using YASA (Lacourse et al., 2019) on artifact-masked epochs.

    Parameters
    ----------
    signal : np.ndarray
        1D EEG signal in µV, shape `(n_samples,)`.
    fs : int
        Sampling rate in Hz (e.g., 256).
    hypnogram : np.ndarray
        1D integer sleep-stage array, shape `(n_samples,)`.
    artefacts : np.ndarray
        2D artifact flag matrix, shape `(n_samples, n_channels)` (0 = clean).
    art_idx : int
        Column index in `artefacts` corresponding to this EEG channel.
    stage_code : int | tuple[int, ...]
        Sleep stage code(s) to include in YASA detection (default `2` for N2).
    freq_sp : tuple[float, float]
        Spindle frequency band in Hz passed to YASA (default `(11, 16)`).

    Returns
    -------
    list[dict]
        List of spindle dicts with keys `start` (int sample), `end` (int sample),
        `dur` (float s), `peak_amp` (float µV), and `freq` (float Hz).
    """
    # Step 1: Build an artifact-masked hypnogram (-1 tells YASA to ignore those samples).
    # YASA expects `include` as a tuple of integer stage codes.
    include = (stage_code,) if isinstance(stage_code, int) else tuple(stage_code)
    # Copy hypnogram and mark artifacted samples as -1 so YASA ignores them when
    # computing its per-channel baseline statistics and detections.
    clean_hypno = np.asarray(hypnogram, dtype=np.int16).copy()
    clean_hypno[artefacts[:, art_idx] != 0] = -1

    # Step 2: Run YASA's built-in spindle detector and extract the summary table.
    sp = yasa.spindles_detect(
        signal,
        fs,
        ch_names=["EEG"],
        hypno=clean_hypno,
        include=include,
        freq_sp=freq_sp,
    )
    df = sp.summary() if sp is not None else None

    # Step 3: Convert each YASA row from seconds to sample indices and double-check for artifacts.
    spindles = []
    if df is not None and len(df) > 0:
        for _, row in df.iterrows():
            # Convert YASA timestamps (seconds) to sample indices.
            s_idx = int(row["Start"] * fs)
            e_idx = int((row["Start"] + row["Duration"]) * fs)
            # Guard against events that partially overlap an artifacted sample.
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
    """Detect YASA spindles independently per channel with per-channel artifact masks.

    Parameters
    ----------
    signals : dict[str, np.ndarray]
        Mapping `{channel_name: 1D EEG signal in µV}` of shape `(n_samples,)`.
    fs : int
        Sampling rate in Hz.
    hypnogram : np.ndarray
        1D integer sleep-stage array, shape `(n_samples,)`.
    artefacts : np.ndarray
        2D artifact flag matrix, shape `(n_samples, n_channels)`.
    art_idx_map : dict[str, int]
        Mapping `{channel_name: column_index_in_artefacts}`.
    stage_code : int | tuple[int, ...]
        Sleep stage code(s) to include (default `2` for N2).
    freq_sp : tuple[float, float]
        Spindle passband in Hz (default `(11, 16)`).

    Returns
    -------
    dict[str, list[dict]]
        Mapping `{channel_name: list_of_spindle_dicts}`.
    """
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


def create_spindle_mask(
    n_samples: int,
    spindles: list[dict],
    as_int: bool = False,
) -> np.ndarray:
    """Construct a 1D binary mask where True (or 1) marks samples inside any spindle.

    Parameters
    ----------
    n_samples : int
        Total recording length in samples.
    spindles : list[dict]
        List of spindle dicts containing integer `start` and `end` sample indices.
    as_int : bool
        If True, return `np.int8` (0/1) instead of `bool` (useful for summing across
        channels without boolean overflow).

    Returns
    -------
    np.ndarray
        1D mask of shape `(n_samples,)`, dtype `int8` or `bool`.
    """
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
    """Count how many EEG channels have an active spindle at each sample.

    Parameters
    ----------
    spindles_by_channel : dict[str, list[dict]]
        Per-channel spindle lists `{ch_name: [spindle_dicts]}`.
    n_samples : int
        Recording length in samples.

    Returns
    -------
    np.ndarray
        1D `int8` array of shape `(n_samples,)` with values `0..N_channels`.
    """
    coincidence_count = np.zeros(n_samples, dtype=np.int8)
    # Accumulate each channel's 0/1 spindle mask sample-by-sample.
    for sp_list in spindles_by_channel.values():
        coincidence_count += create_spindle_mask(n_samples, sp_list, as_int=True)
    return coincidence_count


def annotate_multichannel_coincidence(
    target_spindles: list[dict],
    spindles_by_channel: dict[str, list[dict]],
    n_samples: int,
) -> list[dict]:
    """Annotate each target spindle with `n_channels` (peak simultaneous channels).

    Parameters
    ----------
    target_spindles : list[dict]
        Spindles on the reference channel (e.g., C3) to annotate.
    spindles_by_channel : dict[str, list[dict]]
        Per-channel spindle detections across all scalp channels.
    n_samples : int
        Recording length in samples.

    Returns
    -------
    list[dict]
        Shallow copies of `target_spindles` with added `"n_channels": int` field.
    """
    # Step 1: Build a sample-by-sample count of how many channels have an active spindle.
    coincidence_count = compute_coincidence_mask(spindles_by_channel, n_samples)
    # Step 2: For each target spindle, record the peak simultaneous channel count in [s, e).
    annotated = []
    for sp in target_spindles:
        s, e = sp["start"], sp["end"]
        # Peak coincidence count anywhere within the spindle's [start, end) window.
        n_ch = int(np.max(coincidence_count[s:e])) if e > s else 1
        annotated.append({**sp, "n_channels": max(1, n_ch)})
    return annotated


def filter_spindles_min_coincidence(
    target_spindles: list[dict],
    spindles_by_channel: dict[str, list[dict]] | None = None,
    n_samples: int | None = None,
    min_channels: int = 5,
) -> list[dict]:
    """Keep only spindles active in at least `min_channels` simultaneous EEG channels.

    If `spindles_by_channel` and `n_samples` are provided, `n_channels` is computed
    first; otherwise existing `sp["n_channels"]` annotations are used.
    """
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
    """Return the canonical YASA CSV path `spindles_csv/yasa/<recording_stem>.csv`."""
    stem = Path(edf_name).stem
    return base_dir / "yasa" / f"{stem}.csv"


def save_spindles_csv(
    csv_path: Path | str,
    spindles: list[dict],
    fs: int,
    hypnogram: np.ndarray,
) -> Path:
    """Write detected spindles to a standardized CSV file.

    Converts sample indices `start` / `end` to seconds (`start / fs`, `end / fs`)
    and looks up the sleep stage label at spindle onset (`hypnogram[sp["start"]]`).
    """
    # Step 1: Ensure the output folder exists before writing.
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Step 2: Write header and convert each spindle's sample indices to seconds + stage label.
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
    """Load spindles from CSV and convert timestamps (s) back to sample indices at `fs`.

    Parameters
    ----------
    csv_path : Path | str
        Path to the spindle CSV file.
    fs : int
        Target sampling rate in Hz used to convert `start_s`/`end_s` into samples.
    allowed_stages : set[str] | tuple[str, ...] | None
        Optional stage-name filter (e.g., `{"N2", "N3"}`).
    min_channels : int
        Minimum `n_channels` coincidence required to keep a row (default 1).

    Returns
    -------
    list[dict]
        Spindle dicts with `start`, `end` (int samples), `dur` (s), `peak_amp` (µV),
        `freq` (Hz), `stage` (str), and `n_channels` (int).
    """
    # Step 1: Return early if the CSV file does not exist on disk.
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return []

    stage_filter = set(allowed_stages) if allowed_stages is not None else None
    spindles: list[dict] = []

    # Step 2: Stream CSV rows, filter by sleep stage and minimum channel count, and convert s -> samples.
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
                    # Round seconds * fs to nearest integer sample index.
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
    """Load pre-exported YASA CSV spindles for a recording (with legacy path fallback)."""
    stem = Path(edf_name).stem
    csv_path = get_spindle_csv_path(edf_name, base_dir=base_dir)
    # Backward compatibility: check older flat `<base_dir>/<stem>.csv` layout if needed.
    if not csv_path.exists():
        legacy_path = base_dir / f"{stem}.csv"
        if legacy_path.exists():
            csv_path = legacy_path
    return load_spindles_csv(
        csv_path, fs, allowed_stages=allowed_stages, min_channels=min_channels
    )
