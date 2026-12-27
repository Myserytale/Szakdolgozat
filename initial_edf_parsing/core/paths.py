"""Centralized filesystem paths for raw Guildford data, derived CSVs, reports, and figures."""

from pathlib import Path

# Repository root (Szakdolg/)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Raw polysomnography inputs (git-ignored)
DATA_DIR = PROJECT_ROOT / "Guildford"
HYPART_DIR = DATA_DIR / "hypart"
BED_WAKE_CSV = DATA_DIR / "Bed-Wake_times_25MAY2010_final.csv"

# Output roots
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Figure subdirectories
PSD_FIG_DIR = FIGURES_DIR / "psd"
NIGHT_EVOL_FIG_DIR = FIGURES_DIR / "night_evolution"
SPINDLES_FIG_DIR = FIGURES_DIR / "spindles"
SPINDLE_BEATMAPS_FIG_DIR = FIGURES_DIR / "spindle_beatmaps"
INFRASLOW_FIG_DIR = FIGURES_DIR / "infraslow"
ECG_FIG_DIR = FIGURES_DIR / "ecg"
COUPLING_FIG_DIR = FIGURES_DIR / "coupling"

# Derived CSV & event-cache directories
SPINDLES_CSV_DIR = OUTPUTS_DIR / "spindles_csv"
SPINDLE_BEATMAP_EVENTS_DIR = OUTPUTS_DIR / "spindle_beatmap_events"
SLOW_WAVES_CSV_DIR = OUTPUTS_DIR / "slow_waves_csv"
ECG_CSV_DIR = OUTPUTS_DIR / "ecg_csv"
ECG_BEATS_CSV_DIR = OUTPUTS_DIR / "ecg_beats_csv"
ECG_MORPHOLOGY_CSV_DIR = OUTPUTS_DIR / "ecg_morphology_csv"
COUPLING_DATASET_DIR = OUTPUTS_DIR / "coupling_dataset"
COUPLING_PER_RECORDING_DIR = COUPLING_DATASET_DIR / "per_recording"

# Canonical summary CSVs & analysis configs
ECG_HYP_CSV = ECG_CSV_DIR / "ecg_analysis_hypno_only_0b_kubios_like.csv"
ECG_HYP_34_CSV = ECG_CSV_DIR / "ecg_analysis_hypno_only_0b_kubios_like_34.csv"
DEFAULT_ECG_ANALYSIS_CONFIG = PROJECT_ROOT / "analysis" / "ecg_analysis_20min.json"
