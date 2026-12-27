"""Centralized filesystem paths for raw Guildford PSG data, derived CSVs, reports, and figures.

Inputs:
    None at import time; computes `Path` constants relative to the repository root.
Outputs:
    Module-level `pathlib.Path` constants used across all analysis, export, and plotting scripts.
"""

from pathlib import Path

# Repository root (Szakdolg/), resolved as two parent levels above `initial_edf_parsing/core/paths.py`
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Raw polysomnography inputs (git-ignored): .edf signal files, .hypart stage/artifact files, and sleep-window table
DATA_DIR = PROJECT_ROOT / "Guildford"
HYPART_DIR = DATA_DIR / "hypart"
BED_WAKE_CSV = DATA_DIR / "Bed-Wake_times_25MAY2010_final.csv"

# Top-level derived output directories
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Subdirectories for thesis and diagnostic PNG figures grouped by analysis domain
PSD_FIG_DIR = FIGURES_DIR / "psd"
NIGHT_EVOL_FIG_DIR = FIGURES_DIR / "night_evolution"
SPINDLES_FIG_DIR = FIGURES_DIR / "spindles"
SPINDLE_BEATMAPS_FIG_DIR = FIGURES_DIR / "spindle_beatmaps"
INFRASLOW_FIG_DIR = FIGURES_DIR / "infraslow"
ECG_FIG_DIR = FIGURES_DIR / "ecg"
COUPLING_FIG_DIR = FIGURES_DIR / "coupling"

# Directories storing pre-extracted event tables (CSV / compressed NPZ) to avoid re-reading raw EDFs
SPINDLES_CSV_DIR = OUTPUTS_DIR / "spindles_csv"
SPINDLE_BEATMAP_EVENTS_DIR = OUTPUTS_DIR / "spindle_beatmap_events"
SLOW_WAVES_CSV_DIR = OUTPUTS_DIR / "slow_waves_csv"
ECG_CSV_DIR = OUTPUTS_DIR / "ecg_csv"
ECG_MORPHOLOGY_CSV_DIR = OUTPUTS_DIR / "ecg_morphology_csv"
COUPLING_DATASET_DIR = OUTPUTS_DIR / "coupling_dataset"
COUPLING_PER_RECORDING_DIR = COUPLING_DATASET_DIR / "per_recording"

# Canonical summary CSVs (legacy 2-subject and 34-subject HRV tables) & default JSON config
ECG_HYP_CSV = ECG_CSV_DIR / "ecg_analysis_hypno_only_0b_kubios_like.csv"
ECG_HYP_34_CSV = ECG_CSV_DIR / "ecg_analysis_hypno_only_0b_kubios_like_34.csv"
DEFAULT_ECG_ANALYSIS_CONFIG = PROJECT_ROOT / "analysis" / "ecg_analysis_20min.json"
