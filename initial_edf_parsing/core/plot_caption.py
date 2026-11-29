"""Shared figure directory constants and idempotent PNG caption-footer rendering."""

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

_TTF_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
_META_KEY = "szakdolg_orig_height"

PLOT_CAPTIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    "psd_nrem2_zoomed_C3": (
        "Figure Legend — Clean NREM2 Sigma-Band PSD (PSD2.py)",
        (
            "Data & Method: BB0008_SP2.edf (C3, 256 Hz); clean 10 s NREM2 epochs (artefacts = 0); Welch PSD (4 s Hann window, 50% overlap, 0.25 Hz resolution).",
            "What It Shows: Linear 8–20 Hz spectrum shading the 11–16 Hz sleep spindle band and pinpointing the fast-spindle spectral peak (14.50 Hz, 3.54 µV²/Hz).",
        ),
    ),
    "psd_stage_comparison": (
        "Figure Legend — NREM Stage-Wise PSD Comparison: N2 vs. N3 vs. N4 (W2vs3_4.py)",
        (
            "Data & Method: BB0008_SP2.edf (C3); clean 10 s epochs (artefacts ≤ 4) grouped by sleep stage (N2, N3, N4); 4 s Hann Welch PSD (50% overlap).",
            "What It Shows: Left (log 0.5–25 Hz): progressive delta (0.5–4 Hz) power build-up from N2 → N4. Right (linear 8–20 Hz): sigma spindle peak strongest in N2/N3 (~14–14.5 Hz) and attenuated/slower in N4.",
        ),
    ),
    "traces_stage_comparison": (
        "Figure Legend — Representative Clean 10 s Raw EEG Traces Across NREM Stages (W2vs3_4.py)",
        (
            "Data & Method: First artifact-clean 10 s raw C3 EEG epoch for Stage 2 (N2), Stage 3 (N3), and Stage 4 (N4) in BB0008_SP2.edf on a shared ±100 µV scale.",
            "What It Shows: Progression from low-voltage N2 background with spindle/K-complex bursts to emerging slow waves in N3 and continuous high-amplitude (>75 µV) delta oscillations in N4.",
        ),
    ),
    "night_spectrum_evolution": (
        "Figure Legend — Full-Night Raw-EDF Spectral, Slow-Wave & Spindle Evolution (night_spectrum_evolution.py)",
        (
            "Data & Method: BB0008_SP3.edf (C3, Lights-Off → Lights-On); 30 s epochs averaging clean 4 s Welch sub-windows (≤2-epoch gaps interpolated; >60 s artifacts dark gray) + N2–N4 YASA spindles.",
            "What It Shows: (1) Hypnogram; (2) 0.5–20 Hz dB spectrogram (dotted 11–16 Hz sigma); (3) 2.5-min rolling slow-wave power (0.75–4 Hz) vs. spindle rate (/min); (4) amplitude-coded Spindle Beat Map with 0.16 Hz vertical Gaussian sigma and a shared 13 Hz reference.",
        ),
    ),
    "spindle_comparison_yasa": (
        "Figure Legend — Single-Spindle Detection Overlay: Custom SciPy vs. YASA (compare_spindles_yasa.py)",
        (
            "Data & Method: 6 s clean NREM2 raw C3 EEG window from BB0008_SP2.edf (t ≈ 1488.2 s) comparing the Custom 11–16 Hz Butterworth + Hilbert-envelope detector (1.5 SD) against YASA.",
            "What It Shows: Tight onset/offset boundary agreement between the Custom SciPy span (orange shading, 1.07 s) and YASA reference detection (blue dashed box, 1.07 s) on a canonical N2 spindle burst.",
        ),
    ),
    "excess_infra_power": (
        "Figure Legend — NREM2 Excess Infra Power (EIP) & Infraslow Spindle Rate (excess_infra_power.py)",
        (
            "Data & Method: BB0008_SP2.edf (C3, clean NREM2); YASA spindles converted to a 4 Hz binary square wave on contiguous ≥256 s segments; 256 s Hann Welch PSD (75% overlap) vs. 30 duration/gap-shuffled surrogates (Lázár et al., 2019).",
            "What It Shows: Top-left: real vs. surrogate binary PSD (3–100 mHz). Top-right: EIP = PSD_orig / PSD_perm − 1 with integrated 0–35 mHz excess and peak ISO. Bottom: binary spindle train + 10 s Gaussian-smoothed rate (/min) showing ~20–50 s clustering.",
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
        "Figure Legend — Macro Full-Night Sleep Stages, HR, Vagal HRV & Fast/Slow Spindles (plot_full_night.py)",
        (
            "Data & Method: BB0008_SP2 (Lights-Off → Lights-On), aligning cleaned 4 Hz raw-EDF R–R instantaneous HR, usable homogeneous-stage NeuroKit2 HRV segments, and C3 YASA spindles split at 13 Hz.",
            "What It Shows: (1) Hypnogram; (2) 30 s mean raw-EDF IHR (blue) validated against usable CSV segment mean HR bars (red); (3) segment vagal HRV (RMSSD & HF power); (4) 2.5-min rolling rate of Fast (≥13 Hz) vs. Slow (<13 Hz) spindles.",
        ),
    ),
    "ecg_spindle_segment_correlations": (
        "Figure Legend — Multi-Night N2 Segment HRV Correlations & Forced Desynchrony Trajectory (plot_segment_correlations.py)",
        (
            "Data & Method: Usable N2 segments across all 14 nights (BB0008 & BB0009, n = 575), correlating cardiac HRV metrics with C3 YASA fast (≥13 Hz) and slow (<13 Hz) spindle densities via subject-wise ρ and within-subject z-scored r.",
            "What It Shows: (A–B) Higher N2 HR predicts lower within-subject fast (r = −0.20) and slow (r = −0.16) spindle density despite pooled Simpson's paradox (+0.35); (C) vagal HF power tracks fast spindles only (r = −0.22); (D) circadian anti-phase trajectory across SP2–SP8.",
        ),
    ),
    "ecg_hypnogram_per_night_normalization": (
        "Figure Legend — Per-Night Reference Unmasks the Cardiac Signature of Sleep Stages (plot_per_night_normalization.py)",
        (
            "Data & Method: 34 Forced Desynchrony subjects (230 nights, n = 26,154 artifact/QC-clean SWS-merged segments from ecg_analysis_hypno_only_0b_kubios_like_34.csv), expressing each night's stages in real physical units relative to same-night N2 sleep.",
            "What It Shows: (A–B) Subtracting same-night N2 HR collapses a 23-bpm inter-subject spread onto one curve (+13.8 bpm W, +4.5 bpm N1, +3.0 bpm REM); (C) FD clock drift (~6–9 bpm) exceeds REM–N2 stage gaps; (D) 2D ΔHR × LF/HF map cleanly separates W, REM, N1, N2, and SWS.",
        ),
    ),
    "ecg_spindle_micro_and_infraslow": (
        "Figure Legend — Cardiac & Parietal Sigma Infraslow (~60 s) Coupling Across N2 vs. SWS (plot_micro_infraslow.py)",
        (
            "Data & Method: All 14 raw 256 Hz EDFs (BB0008 & BB0009; clean ≥256 s segments), pairing 4 Hz R–R instantaneous HR Welch spectra (256 s Hann) with parietal P3 fast (13–15.5 Hz) and slow (11–13 Hz) sigma envelopes (0.006–0.04 Hz).",
            "What It Shows: (A) Cardiac infraslow HR power in N2 vs. SWS; (B) mean lagged sigma–HR correlation with a time-reversed surrogate; (C) one selected 320 s N2 example with identically band-passed, z-scored sigma and HR (0.006–0.04 Hz), raw 4 Hz IHR, and spindle-event raster.",
            "Caveat: The example trace has 21 fast and 3 slow spindles; r = +0.68 is descriptive for one autocorrelated segment, not inferential evidence of coupling or causality. A 320 s window contains few cycles near the low-frequency band edge.",
        ),
    ),
    "ecg_edr_spindle_slowwave": (
        "Figure Legend — ECG-Derived Respiration (Zero bpm Used) Locks Fast Spindles & Tracks Slow-Wave Depth (plot_edr_spindle_slowwave.py)",
        (
            "Data & Method: All 14 raw 256 Hz EDFs (BB0008 & BB0009), extracting beat-to-beat QRS R–S voltage height (µV) to reconstruct respiratory phase (0.16–0.38 Hz, CDF-uniformized) and spectral breathing steadiness (0.14–0.42 Hz) without a chest belt.",
            "What It Shows: (A) 22 s raw N2 demo of QRS height tracking breathing while C3 spindles fire on the rising slope; (B) fast spindles phase-lock to rising breath (Z = 49.6, p = 2.9e-22 vs. ±5–15 s jitter surrogates); (C–D) breathing steadiness separates REM from SWS and predicts EEG SWA at constant bpm (partial r = +0.28).",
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
            "What It Shows: Recording-by-recording associations (annotated with segment count n per point) for BB0008 and BB0009 without multi-night pooling or pseudoreplicated p-values, separating within-night vagal–spindle coupling from Forced Desynchrony drift.",
        ),
    ),
    "n2_window_coupling_300s": (
        "Figure Legend — Fixed 5-Minute N2 Window Spindle–HRV Sensitivity Analysis (n2_window_coupling.py --window-sec 300)",
        (
            "Data & Method: Non-overlapping 300 s (5-min) windows sliced within continuous N2 bouts across all 14 EDFs (≤20% C3 EEG artifact; clean-EEG normalized spindle density), equalizing window duration across HF-HRV and RMSSD.",
            "What It Shows: Fixed-duration sensitivity check (annotated with window count n per night) testing whether recording-specific spindle–HRV Spearman ρ trajectories hold when segment-length variability is removed.",
        ),
    ),
}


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
            "Data & Method: Reconstructed purely from pre-exported CSVs (Bed-Wake_times, hypnogram runs from ecg_analysis CSV, C3 0.75–4 Hz slow_waves_csv, and YASA spindles_csv) over Lights-Off → Lights-On.",
            "What It Shows: (1) Hypnogram (dashed mid-sleep line); (2) 2.5-min smoothed slow-wave power (µV²) vs. YASA spindle rate (/min); (3) 11–16 Hz spindle beat map with amplitude-colored Gaussian event glows (vertical σ = 0.16 Hz).",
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
) -> Path:
    """Saves a Matplotlib figure to `out_path` and bakes in the Figure Legend footer."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    return append_caption_to_png(path, title, lines)
