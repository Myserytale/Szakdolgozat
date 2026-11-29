"""ECG preprocessing, tachogram extraction, and sleep-spindle linking utilities."""

try:
    from .ecg import (
        BAND_COLORS,
        FAST_CUTOFF_HZ,
        OUT_FIG_DIR,
        STAGE_MAP,
        SUBJECT_COLORS,
        align_ecg_segments_with_spindles,
        compute_edr_spindle_and_swa,
        compute_micro_and_infraslow,
        extract_clean_tachogram,
        extract_edr_from_ecg,
        safe_zscore,
    )
except ImportError:
    from ecg import (
        BAND_COLORS,
        FAST_CUTOFF_HZ,
        OUT_FIG_DIR,
        STAGE_MAP,
        SUBJECT_COLORS,
        align_ecg_segments_with_spindles,
        compute_edr_spindle_and_swa,
        compute_micro_and_infraslow,
        extract_clean_tachogram,
        extract_edr_from_ecg,
        safe_zscore,
    )

__all__ = [
    "STAGE_MAP",
    "OUT_FIG_DIR",
    "SUBJECT_COLORS",
    "FAST_CUTOFF_HZ",
    "BAND_COLORS",
    "safe_zscore",
    "extract_clean_tachogram",
    "extract_edr_from_ecg",
    "align_ecg_segments_with_spindles",
    "compute_micro_and_infraslow",
    "compute_edr_spindle_and_swa",
]
