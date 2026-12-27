"""Shared EDF channel labels, Rechtschaffen & Kales (R&K) sleep-stage mappings, and figure colors.

Inputs:
    None; pure configuration constants for 256 Hz Guildford polysomnography (PSG) recordings.
Outputs:
    Channel lists, stage-code lookup dictionaries, hypnogram axis orderings, and hex color palettes.
"""

# Recording channel labels in the 256 Hz Guildford PSG EDF files
# Bipolar ECG lead label and the 12 standard 10-20 scalp EEG channels (left channels ref A2, right ref A1)
ECG_CHANNEL = "ECG1 ECG2"
EEG_CHANNELS = [
    "Fp1",
    "Fp2",
    "F3",
    "F4",
    "C3",
    "C4",
    "T3",
    "T4",
    "P3",
    "P4",
    "O1",
    "O2",
]

# R&K sleep-stage integer codes stored in `.hypart` files -> human-readable display names
STAGE_NAMES = {
    0: "REM",
    1: "N1",
    2: "N2",
    3: "N3",
    4: "N4",
    5: "Wake",
    6: "Movement",
    9: "Unscored",
}
# Abbreviated stage labels for compact plot ticks
STAGE_SHORT = {5: "W", 0: "REM", 1: "N1", 2: "N2", 3: "N3", 4: "N4"}
# Vertical y-axis coordinate for standardized hypnograms (Wake=0 at top down to N4=5 at bottom)
STAGE_TO_HYP_Y = {5: 0.0, 0: 1.0, 1: 2.0, 2: 3.0, 3: 4.0, 4: 5.0}
HYP_Y_LABELS = ["W", "REM", "N1", "N2", "N3", "N4"]
# Consistent color per sleep-stage code for EEG traces and stage-coded markers
STAGE_COLORS = {
    5: "#ff7f0e",
    0: "#9467bd",
    1: "#bcbd22",
    2: "#1f77b4",
    3: "#2ca02c",
    4: "#d62728",
    9: "#7f7f7f",
}

# AASM-merged stage labels (N3 and N4 combined into Slow-Wave Sleep "SWS")
AASM_STAGE_MAP = {5: "W", 1: "N1", 0: "REM", 2: "N2", 3: "SWS"}
AASM_STAGE_ORDER = ("W", "N1", "REM", "N2", "SWS")
# Default NREM sleep stage codes (N2, N3, N4) used by spindle and slow-wave detectors
DEFAULT_NREM_STAGES: tuple[int, ...] = (2, 3, 4)

# Participant colors (2-subject forced-desynchrony cohort) and slow (<13 Hz) vs fast (>=13 Hz) spindle colors
SUBJECT_COLORS = {"BB0008": "#1f77b4", "BB0009": "#d62728"}
SLOW_COLOR = "#2563eb"
FAST_COLOR = "#ea580c"
REF_CUTOFF_HZ = 13.0
BAND_COLORS = {"fast": FAST_COLOR, "slow": SLOW_COLOR}
