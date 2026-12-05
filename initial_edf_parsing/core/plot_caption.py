"""Shared figure directory constants and idempotent PNG caption-footer rendering."""

import os
from pathlib import Path
from typing import Sequence

import matplotlib
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
PSD_FIG_DIR = FIGURES_DIR / "psd"
NIGHT_EVOL_FIG_DIR = FIGURES_DIR / "night_evolution"
SPINDLES_FIG_DIR = FIGURES_DIR / "spindles"
INFRASLOW_FIG_DIR = FIGURES_DIR / "infraslow"
ECG_FIG_DIR = FIGURES_DIR / "ecg"
COUPLING_FIG_DIR = FIGURES_DIR / "coupling"

_TTF_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
_META_KEY = "szakdolg_orig_height"

PLOT_CAPTIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    "psd_stage_comparison": (
        "Figure Legend — NREM Stage-Wise PSD Comparison: N2 vs. N3 vs. N4 (W2vs3_4.py)",
        (
            "Data & Method: BB0008_SP2.edf (C3, 256 Hz); clean 10 s epochs (artefacts = 0) grouped by sleep stage (N2, N3, N4); 4 s Hann Welch PSD (50% overlap, 0.25 Hz resolution).",
            "What It Shows: Left (log 0.5–25 Hz): progressive delta (0.5–4 Hz) power build-up from N2 → N4. Right (linear 8–20 Hz): sigma spindle peak annotated in N2 (~14.50 Hz) and attenuated/slower in N4.",
        ),
    ),
    "traces_stage_comparison": (
        "Figure Legend — Representative Clean 10 s Raw EEG Traces Across NREM Stages (W2vs3_4.py)",
        (
            "Data & Method: Representative artifact-clean 10 s raw C3 EEG epochs for N2 (highlighting an interior YASA spindle burst), N3, and N4 in BB0008_SP2.edf on a shared ±100 µV scale.",
            "What It Shows: Progression from low-voltage N2 background with a canonical fast spindle burst to emerging slow waves in N3 and continuous high-amplitude (>75 µV) delta oscillations in N4.",
        ),
    ),
    "night_spectrum_evolution": (
        "Figure Legend — Full-Night Raw-EDF Spectral, Slow-Wave & Spindle Evolution (night_spectrum_evolution.py)",
        (
            "Data & Method: BB0008_SP3.edf (C3, Lights-Off → Lights-On); 30 s epochs averaging clean 4 s Welch sub-windows (≤2-epoch gaps interpolated; >60 s artifacts dark gray) + pre-exported N2–N4 YASA slow waves (0.3–1.5 Hz) and spindles (11–16 Hz).",
            "What It Shows: (1) Hypnogram; (2) 0.5–20 Hz dB spectrogram (dotted 11–16 Hz sigma); (3) 2.5-min rolling YASA slow-wave rate (/min) vs. YASA spindle rate (/min); (4) uniform-contrast YASA spindle event raster (blue <13 Hz, orange ≥13 Hz) with marginal frequency histogram.",
        ),
    ),
    "spindle_comparison_yasa": (
        "Figure Legend — Spindle Detector Comparison: Custom SciPy, Dip-Bridged & YASA (spindle_eval.py)",
        (
            "Data & Method: Clean N2 C3 EEG windows from BB0008_SP2.edf comparing Standard Custom (11–16 Hz, 1.5 SD), Dip-Bridged (1.5 / 2.0 SD, ≤0.2 s dip), and YASA reference detections.",
            "What It Shows: Left (A): canonical N2 burst where all three methods agree closely. Right (B): brief <0.2 s envelope dip causing Standard Custom fragmentation/miss while Dip-Bridged recovers the full YASA event.",
        ),
    ),
    "excess_infra_power": (
        "Figure Legend — NREM2 Excess Infra Power (EIP) & Infraslow Spindle Rate (excess_infra_power.py)",
        (
            "Data & Method: BB0008_SP2.edf (C3, clean NREM2); YASA spindles converted to a 4 Hz binary square wave on contiguous ≥256 s segments; 256 s Hann Welch PSD (75% overlap) vs. 30 duration/gap-shuffled surrogates (Lázár et al., 2019).",
            "What It Shows: Top-left: real vs. surrogate binary PSD (3–60 mHz). Top-right: EIP = PSD_orig / PSD_perm − 1 (3–60 mHz) with integrated 0–35 mHz excess and peak ISO. Bottom: longest clean N2 binary spindle train + 10 s Gaussian-smoothed rate (/min).",
        ),
    ),
    "fig5_reproduction": (
        "Figure Legend — Reproduction of Fig. 5a of Lázár, Dijk & Lázár (2019) on P3-A2 (fsa.py)",
        (
            "Data & Method: Parietal P3-A2 clean NREM2 YASA spindles (8–15 Hz) on contiguous ≥256 s segments; log–log Welch PSD (0.0039–2.0 Hz) of the 4 Hz binary spindle square signal vs. shuffled reference.",
            "What It Shows: Left: single night (BB0008_SP3.edf). Right: grand mean across all 14 recordings, demonstrating broadband infraslow excess (<0.05 Hz) above the flat surrogate baseline and identical >0.3 Hz pulse-duration roll-off.",
        ),
    ),
    "ecg_spindle_full_night": (
        "Figure Legend — Full-Night Sleep Stages, Heart Rate & Vagal HRV (plot_full_night.py)",
        (
            "Data & Method: BB0008_SP2 (Lights-Off → Lights-On), aligning cleaned 4 Hz raw-EDF R–R instantaneous HR with usable homogeneous-stage NeuroKit2 HRV segments.",
            "What It Shows: (1) Hypnogram; (2) 30 s mean raw-EDF IHR (blue) vs. usable CSV segment mean HR bars (red); (3) segment parasympathetic HRV (RMSSD & log10 HF power).",
        ),
    ),
    "ecg_spindle_segment_correlations": (
        "Figure Legend — Multi-Night N2 Segment HRV Correlations & Forced Desynchrony Trajectory (plot_segment_correlations.py)",
        (
            "Data & Method: Usable N2 segments across all 14 nights (BB0008 & BB0009, n = 575), correlating cardiac HRV metrics with C3 YASA fast (≥13 Hz, orange) and slow (<13 Hz, blue) spindle densities via subject-wise ρ and within-subject z-scored r (descriptive; N = 2 participants).",
            "What It Shows: (A–B) Higher N2 HR relates to lower within-subject fast (r = −0.20) and slow (r = −0.16) spindle density despite pooled Simpson's paradox (+0.35); (C) vagal HF power tracks fast spindles only (r = −0.22); (D) circadian trajectory across SP2–SP8.",
        ),
    ),
    "ecg_hypnogram_per_night_normalization": (
        "Figure Legend — Sleep-Stage Heart Rate: Raw vs. Same-Night N2 Reference (plot_per_night_normalization.py)",
        (
            "Data & Method: 34 Forced Desynchrony subjects (230 nights, n = 26,154 artifact/QC-clean SWS-merged segments from ecg_analysis_hypno_only_0b_kubios_like_34.csv).",
            "What It Shows: (A) Raw mean HR per stage across 34 subjects (η² = 6.1% / 21.6% QC); (B) subtracting same-night N2 HR collapses inter-subject baseline spread onto one curve (+13.8 bpm W, +4.5 bpm N1, +3.0 bpm REM, η² = 36.8%).",
        ),
    ),
    "ecg_spindle_micro_and_infraslow": (
        "Figure Legend — Infraslow Cardiac Rhythm & Parietal Sigma Synchronization (plot_micro_infraslow.py)",
        (
            "Data & Method: All 14 raw 256 Hz EDFs (BB0008 & BB0009; clean ≥256 s segments), pairing 4 Hz R–R instantaneous HR Welch spectra (256 s Hann) with parietal P3 fast (13–15.5 Hz, orange) and slow (11–13 Hz, blue) sigma envelopes (0.006–0.04 Hz).",
            "What It Shows: (A) Cardiac infraslow HR Welch PSD in clean N2 vs. SWS; (B) night-level lagged cross-correlation (Mean ± SEM, n = 14 nights) of P3 fast and slow sigma envelopes vs. infraslow HR with time-reversed surrogate.",
        ),
    ),
    "ecg_edr_spindle_phase": (
        "Figure Legend — ECG-Derived Respiration (Zero bpm Used) Locks Fast Spindles (plot_edr_spindle_slowwave.py)",
        (
            "Data & Method: All 14 raw 256 Hz EDFs (BB0008 & BB0009), extracting beat-to-beat QRS R–S voltage height (µV) to reconstruct respiratory phase (0.16–0.38 Hz, CDF-uniformized) without a chest belt.",
            "What It Shows: (A) 22 s raw N2 demo of QRS height tracking breathing while C3 fast spindles fire on the rising slope; (B) fast spindles (≥13 Hz, orange) phase-lock to rising breath vs. ±5–15 s jitter surrogates.",
        ),
    ),
    "ecg_edr_swa_coupling": (
        "Figure Legend — ECG Breathing Steadiness Separates Sleep Stages & Tracks Slow-Wave Depth (plot_edr_spindle_slowwave.py)",
        (
            "Data & Method: All 14 raw 256 Hz EDFs (BB0008 & BB0009; 90 s centered EDR windows), computing spectral breathing steadiness (0.14–0.42 Hz) and within-night z-scored C3 EEG slow-wave power (0.75–4 Hz).",
            "What It Shows: (A) Breathing steadiness separates REM from N2 and deep SWS across 14 nights; (B) breathing steadiness predicts EEG SWA both observed and at constant heart rate (partial r).",
        ),
    ),
    "hypnogram_ecg_xcorr": (
        "Figure Legend — Hypnogram–ECG Time-Shifted Cross-Correlation Across States & Transitions (plot_hypnogram_ecg_xcorr.py)",
        (
            "Data & Method: All 14 EDFs (BB0008 & BB0009, Lights-Off → Lights-On on a 1 Hz grid), correlating binary sleep-stage indicators and Gaussian-smoothed derivatives (σ = 15 s) against cleaned R–R intervals over T − |τ|.",
            "What It Shows: (A) State cross-correlation (±10 min) peaks at τ = 0 s for Sleep vs. Wake (r = +0.40, longer R–R / slower HR in sleep); (B) transition derivative cross-correlation (±120 s) peaks at τ = +1 s (r = +0.38), showing near-instantaneous cardiac–arousal coupling.",
        ),
    ),
    "n2_segment_coupling": (
        "Figure Legend — Within-Recording N2 Bout Spindle–HRV Associations Across Sessions (n2_window_coupling.py)",
        (
            "Data & Method: Continuous N2 hypnogram bouts across all 14 EDFs (≤20% C3 EEG artifact; spindle density normalized per clean EEG minute; ≥300 s required for Welch HF-HRV, ≥30 s for RMSSD), reporting within-night Spearman ρ.",
            "What It Shows: Recording-by-recording associations (marker size proportional to segment count n; range in legend) for BB0008 and BB0009 without multi-night pooling or pseudoreplicated p-values.",
        ),
    ),
    "n2_window_coupling_300s": (
        "Figure Legend — Fixed 5-Minute N2 Window Spindle–HRV Sensitivity Analysis (n2_window_coupling.py --window-sec 300)",
        (
            "Data & Method: Non-overlapping 300 s (5-min) windows sliced within continuous N2 bouts across all 14 EDFs (≤20% C3 EEG artifact; clean-EEG normalized spindle density), equalizing window duration across HF-HRV and RMSSD.",
            "What It Shows: Fixed-duration sensitivity check (marker size proportional to window count n; range in legend) testing whether recording-specific spindle–HRV Spearman ρ trajectories hold when segment-length variability is removed.",
        ),
    ),
    "sw_spindle_coupling": (
        "Figure Legend — Slow-Wave–Locked Sigma Envelope Coupling (sw_spindle_coupling.py)",
        (
            "Data & Method: All 14 raw 256 Hz EDFs (BB0008 & BB0009; C3), negated to surface-positive-up (physical_max < physical_min); artifact-clean ±1.5 s epochs around YASA NREM slow-wave NegPeak (0.3–1.5 Hz), averaged with fast (13–16 Hz) and slow (11–13 Hz) Hilbert sigma envelopes (% change vs. ±1.5 s mean, Mean ± SEM across nights).",
            "What It Shows: Fast spindle amplitude dips during the hyperpolarized down-state (t = 0 s) and surges sharply on the depolarizing slow-wave up-state peak (~+0.47 s).",
        ),
    ),
}


def windowed_xcorr_caption(stem: str, window_min: int, step_sec: int, derivative: bool = False) -> tuple[str, tuple[str, ...]]:
    """Returns the (title, lines) legend tuple for a time-resolved windowed hypnogram-ECG xcorr plot."""
    mode_desc = (
        "σ = 15 s smoothed derivatives over ±120 s"
        if derivative
        else "ordinal sleep depth (W=0 → N4=5) vs. cleaned R–R intervals over ±10 min"
    )
    return (
        f"Figure Legend — Windowed Hypnogram–ECG Cross-Correlation ({stem} · plot_windowed_hypnogram_ecg_xcorr.py)",
        (
            f"Data & Method: {stem} (Lights-Off → Lights-On, 1 Hz grid); top: sleep stages (W, REM, N1–N4); bottom: {window_min}-min centered windows (step {step_sec} s) correlating {mode_desc} (gray = constant-stage windows).",
            "What It Shows: The bottom map shows how sleep depth and ECG R–R intervals co-vary over time and lag; red/blue indicate positive/negative correlation, and τ = 0 (dashed) means no time shift. Negative τ means ECG leads sleep depth; positive τ means ECG lags. Correlation describes association, not causation.",
        ),
    )


def n2_window_caption(window_sec: int | None) -> tuple[str, tuple[str, ...]]:
    """Returns the (title, lines) legend tuple for an N2 spindle-HRV coupling plot."""
    if window_sec is None:
        return PLOT_CAPTIONS["n2_segment_coupling"]
    if window_sec == 300:
        return PLOT_CAPTIONS["n2_window_coupling_300s"]
    return (
        f"Figure Legend — Fixed {window_sec} s N2 Window Spindle–HRV Sensitivity Analysis (n2_window_coupling.py --window-sec {window_sec})",
        (
            f"Data & Method: Non-overlapping {window_sec} s windows sliced within continuous N2 bouts across all 14 EDFs (≤20% C3 EEG artifact; clean-EEG normalized spindle density).",
            "What It Shows: Fixed-duration sensitivity check (annotated with window count n per night) for recording-specific within-night spindle–HRV Spearman ρ trajectories.",
        ),
    )


def csv_evolution_caption(stem: str) -> tuple[str, tuple[str, ...]]:
    """Returns the (title, lines) legend tuple for a CSV-backed night evolution plot."""
    return (
        f"Figure Legend — CSV-Backed Full-Night Slow-Wave & Spindle Evolution ({stem} · night_spectrum_evolution_csv.py)",
        (
            "Data & Method: Reconstructed purely from pre-exported CSVs (Bed-Wake_times, hypnogram runs from ecg_analysis CSV, C3 YASA 0.3–1.5 Hz slow_waves_csv, and YASA 11–16 Hz spindles_csv) over Lights-Off → Lights-On.",
            "What It Shows: (1) Hypnogram (dashed mid-sleep line); (2) 2.5-min smoothed YASA slow-wave rate (/min) vs. YASA spindle rate (/min); (3) uniform-contrast 11–16 Hz YASA spindle event raster (blue <13 Hz, orange ≥13 Hz) with marginal frequency histogram.",
        ),
    )


def _wrap_bullet_lines(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int
) -> list[str]:
    """Word-wraps a bullet item with a hanging indent on continuation lines."""
    words = text.split()
    if not words:
        return ["•"]
    lines: list[str] = []
    cur = f"• {words[0]}"
    for word in words[1:]:
        candidate = f"{cur} {word}"
        if draw.textlength(candidate, font=font) <= max_width:
            cur = candidate
        else:
            lines.append(cur)
            cur = f"  {word}"
    lines.append(cur)
    return lines


def _line_height(font: ImageFont.FreeTypeFont, spacing_factor: float = 1.32) -> int:
    ascent, descent = font.getmetrics()
    return max(12, round((ascent + descent) * spacing_factor))


def append_caption_to_png(
    png_path: Path | str, title: str, lines: Sequence[str]
) -> Path:
    """Idempotently appends a styled Figure Legend footer to the bottom of a PNG image."""
    path = Path(png_path)
    with Image.open(path) as src:
        orig_meta = src.info.get(_META_KEY)
        if src.mode in ("RGBA", "LA") or (src.mode == "P" and "transparency" in src.info):
            rgba = src.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            base_img = bg
        else:
            base_img = src.convert("RGB")

    w, cur_h = base_img.size
    if orig_meta is not None:
        orig_h = max(1, min(cur_h, int(orig_meta)))
        base_img = base_img.crop((0, 0, w, orig_h))
    else:
        orig_h = cur_h

    scale = max(0.82, min(1.12, w / 1950.0))
    title_font = ImageFont.truetype(str(_TTF_DIR / "DejaVuSans-Bold.ttf"), round(21 * scale))
    body_font = ImageFont.truetype(str(_TTF_DIR / "DejaVuSans.ttf"), round(18 * scale))

    pad_x = round(42 * scale)
    pad_top = round(18 * scale)
    pad_bot = round(20 * scale)
    accent_w = max(4, round(6 * scale))
    accent_gap = round(16 * scale)
    text_x = pad_x + accent_w + accent_gap
    max_text_w = max(200, w - text_x - pad_x)

    scratch = ImageDraw.Draw(base_img)
    wrapped_bullets = [_wrap_bullet_lines(scratch, line, body_font, max_text_w) for line in lines]

    title_lh = _line_height(title_font, 1.30)
    body_lh = _line_height(body_font, 1.32)
    title_gap = round(8 * scale)
    bullet_gap = round(5 * scale)

    n_body_lines = sum(len(b) for b in wrapped_bullets)
    n_bullet_gaps = max(0, len(wrapped_bullets) - 1)
    content_h = title_lh + title_gap + n_body_lines * body_lh + n_bullet_gaps * bullet_gap
    footer_h = pad_top + content_h + pad_bot

    canvas = Image.new("RGB", (w, orig_h + footer_h), "#f8fafc")
    canvas.paste(base_img, (0, 0))
    draw = ImageDraw.Draw(canvas)

    draw.rectangle((0, orig_h, w, orig_h + 2), fill="#cbd5e1")
    draw.rectangle(
        (pad_x, orig_h + pad_top, pad_x + accent_w, orig_h + pad_top + content_h),
        fill="#2563eb",
    )

    y = orig_h + pad_top
    draw.text((text_x, y), title, font=title_font, fill="#0f172a")
    y += title_lh + title_gap

    for idx, bullet_lines in enumerate(wrapped_bullets):
        for bl in bullet_lines:
            draw.text((text_x, y), bl, font=body_font, fill="#334155")
            y += body_lh
        if idx < len(wrapped_bullets) - 1:
            y += bullet_gap

    meta = PngImagePlugin.PngInfo()
    meta.add_text(_META_KEY, str(orig_h))
    canvas.save(path, format="PNG", pnginfo=meta, dpi=(150, 150))
    return path


def savefig_with_caption(
    fig,
    out_path: Path | str,
    title: str,
    lines: Sequence[str],
    dpi: int = 150,
    caption: bool | None = None,
) -> Path:
    """Saves a Matplotlib figure to `out_path` and optionally bakes in the Figure Legend footer."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    if caption is None:
        caption = os.environ.get("SZAKDOLG_NO_CAPTION", "").strip().lower() not in {
            "1",
            "true",
            "yes",
        }
    if not caption:
        return path
    return append_caption_to_png(path, title, lines)
