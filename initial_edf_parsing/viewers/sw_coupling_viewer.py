"""
Interactive Spindle–Slow-Wave Coupling Viewer
=============================================
Event-by-event Matplotlib browser for inspecting how YASA sleep spindles
(11–16 Hz) nest onto YASA slow waves (0.3–1.5 Hz) across full EDF recordings.

Inputs:
    - EDF recordings in `DATA_DIR` (256 Hz EEG in µV, hypnogram, artifact flags).
    - Automatically flips EEG polarity if `_is_edf_inverted` is True so that
      negative slow-wave Down-states point downward and positive Up-states upward.

Layout (3x2 grid):
    - Left column (5 s window centered on spindle peak, t = 0):
        1. Raw EEG (µV, mean-subtracted) with slow-wave & spindle shading.
        2. Slow-wave bandpass trace (0.3–1.5 Hz, µV) with Down/Up peak markers.
        3. Sigma bandpass trace (11–16 Hz, µV) + Hilbert amplitude envelope.
    - Right column:
        1. 1-cycle slow-wave phase diagram (-180° to +180°) showing where this
           spindle peaked relative to the night's coupled-spindle distribution.
        2. Horizontal ndPAC coupling-strength bar (None / Moderate / Strong tiers).
        3. Summary metrics card (stage, EDF time, freq, dur, SW phase, ndPAC, art).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import warnings

# Use headless Agg backend only when exporting a static preview image via --save-preview.
if "--save-preview" in sys.argv:
    import matplotlib

    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.widgets import Button
import numpy as np
import pandas as pd
from scipy.signal import hilbert

from initial_edf_parsing.core.reading_working import (
    DATA_DIR,
    STAGE_NAMES,
    edf_files,
    load_recording,
)
from initial_edf_parsing.core.signals import (
    bandpass_sos as _bandpass,
    contiguous_runs,
    hilbert_envelope as _hilbert_envelope,
    is_edf_inverted as _is_edf_inverted,
)
from initial_edf_parsing.core.spindle_beatmap import (
    FAST_COLOR,
    REF_CUTOFF_HZ,
    SLOW_COLOR,
)
from initial_edf_parsing.coupling.ndpac import (
    SPINDLE_BAND,
    detect_yasa_spindles_with_sw_coupling as _detect_yasa_spindles_df,
    ndpac_tier as _ndpac_tier,
)
from initial_edf_parsing.psd.export_slow_waves_csv import detect_yasa_slow_waves

WIN_HALF_SEC = 2.5  # Half-width of display window around spindle peak (5.0 s total)
BROAD_MODES = ((4, 30), (1, 30))  # YASA broadband normalization bands in Hz
BROAD_LABELS = {(4, 30): "YASA: 4–30 Hz", (1, 30): "YASA: 1–30 Hz"}
SORT_MODES = ("time", "strongest", "weakest")
SORT_LABELS = {"time": "Time", "strongest": "Strongest", "weakest": "Weakest"}


def _format_hms(sec: float) -> str:
    """Format elapsed seconds into `HH:MM:SS`."""
    total = max(0, int(round(sec)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def load_night_data(
    edf_name: str,
    channel: str,
    stages: tuple[int, ...],
    cache: dict[tuple[str, str], dict],
) -> dict:
    """Load full recording, detect SWs & YASA spindles (both broad bands), and cache traces.

    Parameters
    ----------
    edf_name : str
        EDF filename (e.g., `"BB0008_SP2.edf"`).
    channel : str
        EEG channel name (e.g., `"C3"`).
    stages : tuple[int, ...]
        NREM sleep stage codes to analyze (e.g., `(2, 3, 4)`).
    cache : dict[tuple[str, str], dict]
        In-memory cache keyed by `(recording_stem, channel)` to avoid re-detecting
        when switching back to a previously viewed night.
    """
    # Step 1: Return cached night data immediately if already loaded for (stem, channel).
    stem = Path(edf_name).stem
    key = (stem, channel)
    if key in cache:
        return cache[key]

    # Step 2: Load EEG, apply polarity inversion if needed, and detect YASA slow waves.
    signal, fs, hyp, art, art_idx = load_recording(edf_name, channel)
    signal = np.asarray(signal, dtype=np.float64)
    # Invert polarity if this EDF channel has inverted electrode polarity so SW
    # Up-states (+0° cosine peak) and Down-states (±180° trough) have canonical sign.
    if _is_edf_inverted(DATA_DIR / edf_name, channel):
        signal = -signal

    art_mask = art[:, art_idx] != 0
    df_sw = detect_yasa_slow_waves(
        signal, fs, hyp, art, art_idx, channel=channel, stage_code=stages, coupling=True
    )
    if not df_sw.empty:
        df_sw = df_sw.copy()
        df_sw["ndPAC"] = pd.to_numeric(df_sw["ndPAC"], errors="coerce").fillna(0.0)
        df_sw = df_sw.reset_index(drop=True)

    # Step 3: Compute SW (0.3-1.5 Hz) phase & sigma (11-16 Hz) envelope, then detect spindles.
    # Precompute slow-wave (0.3-1.5 Hz) trace & instantaneous phase, plus 11-16 Hz
    # sigma trace & Hilbert envelope for instant window slicing during browsing.
    sw_trace = _bandpass(signal, fs, (0.3, 1.5))
    sw_phase = np.angle(hilbert(sw_trace))
    sp_trace = _bandpass(signal, fs, SPINDLE_BAND)
    sp_env = _hilbert_envelope(signal, fs, SPINDLE_BAND)

    spindles_by_broad = {
        fb: _detect_yasa_spindles_df(
            signal, fs, channel, hyp, art_mask, stages, fb, sp_env, sw_phase, df_sw
        )
        for fb in BROAD_MODES
    }

    entry = {
        "stem": stem,
        "edf_name": edf_name,
        "channel": channel,
        "fs": fs,
        "dur_h": len(signal) / float(fs) / 3600.0,
        "signal": signal,
        "art_mask": art_mask,
        "sw_trace": sw_trace,
        "sp_trace": sp_trace,
        "sp_env": sp_env,
        "df_sw": df_sw,
        "spindles_by_broad": spindles_by_broad,
    }
    cache[key] = entry
    return entry


def _sorted_indices(df_sp: pd.DataFrame, sort_mode: str) -> np.ndarray:
    """Return row indices of `df_sp` ordered by `"time"`, `"strongest"`, or `"weakest"`."""
    if df_sp.empty:
        return np.empty(0, dtype=int)
    if sort_mode == "strongest":
        # Coupled spindles ranked by ndPAC desc, then time
        has_sw = (df_sp["coupled_sw_idx"].to_numpy(int) >= 0).astype(float)
        key = -(has_sw * 10.0 + df_sp["ndPAC"].to_numpy(float))
        return np.argsort(key, kind="stable")
    if sort_mode == "weakest":
        return np.argsort(df_sp["ndPAC"].to_numpy(float), kind="stable")
    return np.argsort(df_sp["Peak"].to_numpy(float), kind="stable")


def main() -> None:
    """Launch the interactive spindle–slow-wave coupling viewer (or save preview PNG)."""
    # Step 1: Parse CLI arguments and resolve the initial EDF recording index.
    parser = argparse.ArgumentParser(description="Browse spindle–slow-wave coupling chronologically.")
    parser.add_argument("--recording", default=None, help="EDF stem or filename (default: first EDF).")
    parser.add_argument("--channel", default="C3", help="EEG channel (default: C3).")
    parser.add_argument("--stages", nargs="+", type=int, default=[2, 3, 4], help="NREM stage codes.")
    parser.add_argument("--sort", choices=SORT_MODES, default="time", help="Initial spindle sort.")
    parser.add_argument("--save-preview", default=None, help="Save preview PNG headlessly and exit.")
    args = parser.parse_args()

    if not edf_files:
        raise FileNotFoundError("No .edf files found in Guildford/.")

    edf_names = [p.name for p in edf_files]
    rec_idx = 0
    if args.recording:
        target = args.recording if args.recording.endswith(".edf") else f"{args.recording}.edf"
        if target not in edf_names:
            raise ValueError(f"Recording '{args.recording}' not found. Available: {edf_names}")
        rec_idx = edf_names.index(target)

    sort_idx = SORT_MODES.index(args.sort)
    broad_idx = 0
    ev_pos = 0
    stages = tuple(args.stages)
    cache: dict[tuple[str, str], dict] = {}

    # Step 2: Create the 3x2 GridSpec layout (3 time-series panels left, 3 summary panels right).
    fig = plt.figure(figsize=(12.8, 7.2))
    gs = fig.add_gridspec(
        3,
        2,
        width_ratios=[2.25, 1.05],
        height_ratios=[1.25, 0.72, 1.05],
        left=0.07,
        right=0.97,
        top=0.90,
        bottom=0.148,
        wspace=0.22,
        hspace=0.40,
    )
    ax_raw = fig.add_subplot(gs[0, 0])
    ax_sw = fig.add_subplot(gs[1, 0], sharex=ax_raw)
    ax_sp = fig.add_subplot(gs[2, 0], sharex=ax_raw)
    ax_phase = fig.add_subplot(gs[0, 1])
    ax_bar = fig.add_subplot(gs[1, 1])
    ax_info = fig.add_subplot(gs[2, 1])

    buttons = {
        "prev_ev": Button(plt.axes([0.07, 0.032, 0.08, 0.045]), "◀ Prev", color="#e2e8f0"),
        "next_ev": Button(plt.axes([0.16, 0.032, 0.08, 0.045]), "Next ▶", color="#e2e8f0"),
        "next_coupled": Button(plt.axes([0.25, 0.032, 0.13, 0.045]), "Next Coupled ▶▶", color="#fed7aa"),
        "sort": Button(
            plt.axes([0.40, 0.032, 0.13, 0.045]),
            f"Sort: {SORT_LABELS[SORT_MODES[sort_idx]]}",
            color="#e2e8f0",
        ),
        "broad": Button(
            plt.axes([0.54, 0.032, 0.15, 0.045]),
            BROAD_LABELS[BROAD_MODES[broad_idx]],
            color="#e2e8f0",
        ),
        "prev_night": Button(plt.axes([0.72, 0.032, 0.12, 0.045]), "◀ Night", color="#e2e8f0"),
        "next_night": Button(plt.axes([0.85, 0.032, 0.12, 0.045]), "Night ▶", color="#e2e8f0"),
    }

    def render() -> None:
        """Redraw all 6 panels for the currently selected spindle, broad band, and night."""
        # Step 1: Load cached night data, sort spindles, and extract the current spindle's metadata.
        nonlocal ev_pos
        data = load_night_data(edf_names[rec_idx], args.channel, stages, cache)
        fb = BROAD_MODES[broad_idx]
        df_sp = data["spindles_by_broad"][fb]
        df_sw = data["df_sw"]
        order = _sorted_indices(df_sp, SORT_MODES[sort_idx])
        fs = data["fs"]
        half = int(round(WIN_HALF_SEC * fs))

        for ax in (ax_raw, ax_sw, ax_sp, ax_phase, ax_bar, ax_info):
            ax.clear()

        if len(order) == 0:
            ax_raw.text(0.5, 0.5, "No clean YASA spindles detected.", transform=ax_raw.transAxes, ha="center")
            fig.canvas.draw_idle()
            return

        # Wrap event cursor modulo total spindle count and extract spindle metadata.
        ev_pos %= len(order)
        sp_idx = int(order[ev_pos])
        row = df_sp.iloc[sp_idx]
        t_peak = float(row["Peak"])
        sp_s = float(row["Start"]) - t_peak
        sp_e = float(row["End"]) - t_peak
        sp_freq = float(row["Frequency"])
        sp_col = FAST_COLOR if sp_freq >= REF_CUTOFF_HZ else SLOW_COLOR
        phase_rad = float(row["SWPhase"])
        c_sw_idx = int(row["coupled_sw_idx"])
        has_sw = c_sw_idx >= 0
        ndpac = float(row["ndPAC"])

        # Step 2: Slice the 5 s window centered on the spindle peak (t = 0).
        # Slice 5 s window [t_peak - 2.5 s, t_peak + 2.5 s] and center raw EEG around 0 µV.
        c = int(round(t_peak * fs))
        s = max(0, c - half)
        e = min(len(data["signal"]), c + half + 1)
        t_rel = (np.arange(s, e) - c) / float(fs)

        raw_seg = data["signal"][s:e] - np.mean(data["signal"][s:e])
        sw_seg = data["sw_trace"][s:e]
        sp_seg = data["sp_trace"][s:e]
        env_seg = data["sp_env"][s:e]

        # Step 3: Overlay artifacts, slow waves, spindles, and raw/SW/sigma traces on the left panels.
        # 1) Artifacts in window
        win_art = data["art_mask"][s:e]
        art_sec = float(np.sum(win_art)) / float(fs)
        for rs, re in contiguous_runs(win_art, min_len=1):
            a0, a1 = t_rel[rs], t_rel[min(re - 1, len(t_rel) - 1)]
            for ax in (ax_raw, ax_sw, ax_sp):
                ax.axvspan(a0, a1, color="#fecaca", alpha=0.55, hatch="///", edgecolor="#dc2626", lw=0.4)

        # 2) All overlapping slow waves in window
        w0, w1 = t_peak - WIN_HALF_SEC, t_peak + WIN_HALF_SEC
        sw_hits = (
            np.flatnonzero((df_sw["End"].to_numpy(float) >= w0) & (df_sw["Start"].to_numpy(float) <= w1))
            if not df_sw.empty
            else np.empty(0, dtype=int)
        )
        sw_down_dots, sw_up_dots = [], []
        for idx_sw in sw_hits:
            sw_r = df_sw.iloc[int(idx_sw)]
            sw_s = max(-WIN_HALF_SEC, float(sw_r["Start"]) - t_peak)
            sw_e = min(WIN_HALF_SEC, float(sw_r["End"]) - t_peak)
            t_neg = float(sw_r["NegPeak"]) - t_peak
            t_pos = float(sw_r["PosPeak"]) - t_peak
            is_coupled_sw = int(idx_sw) == c_sw_idx
            ax_raw.axvspan(sw_s, sw_e, color="#cbd5e1" if is_coupled_sw else "#e2e8f0", alpha=0.55 if is_coupled_sw else 0.35)
            for ax in (ax_raw, ax_sw, ax_sp):
                if -WIN_HALF_SEC <= t_neg <= WIN_HALF_SEC:
                    ax.axvline(t_neg, color="#475569", ls="--", lw=1.0, alpha=0.75)
                if -WIN_HALF_SEC <= t_pos <= WIN_HALF_SEC:
                    ax.axvline(t_pos, color="#b91c1c", ls="--", lw=1.0, alpha=0.75)
            if -WIN_HALF_SEC <= t_neg <= WIN_HALF_SEC:
                i_d = int(np.clip(round((t_neg - t_rel[0]) * fs), 0, len(sw_seg) - 1))
                sw_down_dots.append((t_neg, sw_seg[i_d]))
            if -WIN_HALF_SEC <= t_pos <= WIN_HALF_SEC:
                i_u = int(np.clip(round((t_pos - t_rel[0]) * fs), 0, len(sw_seg) - 1))
                sw_up_dots.append((t_pos, sw_seg[i_u]))

        # 3) Highlight current spindle (+ subtle shading for neighbor spindles)
        sp_other_hits = np.flatnonzero((df_sp["End"].to_numpy(float) >= w0) & (df_sp["Start"].to_numpy(float) <= w1))
        for idx_o in sp_other_hits:
            if int(idx_o) == sp_idx:
                continue
            r_o = df_sp.iloc[int(idx_o)]
            os_t = max(-WIN_HALF_SEC, float(r_o["Start"]) - t_peak)
            oe_t = min(WIN_HALF_SEC, float(r_o["End"]) - t_peak)
            o_col = FAST_COLOR if float(r_o["Frequency"]) >= REF_CUTOFF_HZ else SLOW_COLOR
            ax_sp.axvspan(os_t, oe_t, color=o_col, alpha=0.10)

        ax_raw.axvspan(sp_s, sp_e, color=sp_col, alpha=0.22)
        ax_sp.axvspan(sp_s, sp_e, color=sp_col, alpha=0.25)

        # 4) Traces
        ax_raw.plot(t_rel, raw_seg, color="#0f172a", lw=1.1)
        ax_raw.set_ylabel("Raw EEG (µV)", fontsize=9.0)

        ax_sw.plot(t_rel, sw_seg, color="#1d4ed8", lw=1.8)
        ax_sw.axhline(0.0, color="#cbd5e1", lw=0.8)
        if sw_down_dots:
            ax_sw.scatter(*zip(*sw_down_dots), color="#475569", s=26, zorder=4)
        if sw_up_dots:
            ax_sw.scatter(*zip(*sw_up_dots), color="#b91c1c", s=26, zorder=4)
        ax_sw.set_ylabel("SW 0.3–1.5 Hz\n(µV)", fontsize=9.0)

        ax_sp.plot(t_rel, sp_seg, color="#64748b", lw=0.85, alpha=0.85)
        ax_sp.plot(t_rel, env_seg, color=sp_col, lw=1.8)
        i_pk = int(np.clip(round((0.0 - t_rel[0]) * fs), 0, len(env_seg) - 1))
        ax_sp.scatter([0.0], [env_seg[i_pk]], color=sp_col, s=44, zorder=5)
        ax_sp.set_ylabel("Sigma 11–16 Hz\n(µV)", fontsize=9.0)
        ax_sp.set_xlabel("Time relative to spindle peak (s)", fontsize=9.5)

        for ax in (ax_raw, ax_sw, ax_sp):
            ax.axvline(0.0, color=sp_col, ls="-", lw=1.4, alpha=0.85)
            ax.set_xlim(-WIN_HALF_SEC, WIN_HALF_SEC)
            ax.grid(alpha=0.25, ls=":")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        sp_top = ax_sp.get_ylim()[1]
        lbl_col = "#9a3412" if sp_freq >= REF_CUTOFF_HZ else "#1e40af"
        ax_sp.text(
            0.0,
            sp_top * 0.92,
            f"Spindle {sp_freq:.1f} Hz ({row['Duration']:.2f} s)",
            ha="center",
            va="top",
            fontsize=8.0,
            fontweight="bold",
            color=lbl_col,
            bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": lbl_col, "alpha": 0.88, "lw": 0.7},
        )

        ax_raw.tick_params(axis="x", labelbottom=False)
        ax_sw.tick_params(axis="x", labelbottom=False)
        y_top = ax_raw.get_ylim()[1]
        ax_raw.text(0.05, y_top * 0.92, "Spindle Peak", ha="left", va="top", fontsize=8.0, color=lbl_col, fontweight="bold")
        for idx_sw in sw_hits:
            sw_r = df_sw.iloc[int(idx_sw)]
            t_neg = float(sw_r["NegPeak"]) - t_peak
            t_pos = float(sw_r["PosPeak"]) - t_peak
            if -WIN_HALF_SEC + 0.15 <= t_neg <= WIN_HALF_SEC - 0.15 and abs(t_neg) > 0.25:
                ax_raw.text(t_neg - 0.04, y_top * 0.74, "Down", ha="right", va="top", fontsize=7.6, color="#475569")
            if -WIN_HALF_SEC + 0.15 <= t_pos <= WIN_HALF_SEC - 0.15 and abs(t_pos) > 0.25:
                ax_raw.text(t_pos + 0.04, y_top * 0.74, "Up", ha="left", va="top", fontsize=7.6, color="#b91c1c")

        legend_items = [
            Patch(facecolor="#cbd5e1", label="Slow wave"),
            Patch(facecolor=FAST_COLOR, alpha=0.28, label="Fast sp. (≥13 Hz)"),
            Patch(facecolor=SLOW_COLOR, alpha=0.28, label="Slow sp. (<13 Hz)"),
            Patch(facecolor="#fecaca", edgecolor="#dc2626", hatch="///", alpha=0.6, label="Artifact"),
        ]
        ax_raw.legend(handles=legend_items, loc="upper left", fontsize=7.4, frameon=True, framealpha=0.9, ncol=2)

        # Step 4: Draw the right-column phase diagram, ndPAC strength bar, and metrics card.
        # 5) Right Top: Plain 1-cycle slow-wave phase diagram
        # Draw cos(theta) so 0° = Up-state peak (+1) and ±180° = Down-state trough (-1),
        # overlaid with an 18-bin background histogram of all coupled spindles in the night.
        theta_deg = np.linspace(-180.0, 180.0, 361)
        wave_y = np.cos(np.deg2rad(theta_deg))
        coupled_mask = df_sp["coupled_sw_idx"].to_numpy(int) >= 0
        bg_phases = df_sp.loc[coupled_mask, "SWPhase"] if np.any(coupled_mask) else df_sp["SWPhase"]
        phases_deg = np.degrees(bg_phases.dropna().to_numpy(float))
        if len(phases_deg):
            bins = np.linspace(-180.0, 180.0, 19)
            counts, edges = np.histogram(phases_deg, bins=bins)
            max_c = max(1, int(counts.max()))
            heights = 2.0 * (counts / max_c) * 0.85
            ax_phase.bar(
                edges[:-1],
                heights,
                bottom=-1.05,
                width=np.diff(edges),
                align="edge",
                color="#cbd5e1",
                alpha=0.55,
                edgecolor="#94a3b8",
                lw=0.6,
                zorder=1,
            )

        ax_phase.plot(theta_deg, wave_y, color="#1d4ed8", lw=2.2, zorder=3)
        ax_phase.axhline(0.0, color="#cbd5e1", lw=0.8, zorder=2)
        ax_phase.axvline(0.0, color="#b91c1c", ls="--", lw=0.9, alpha=0.65, zorder=2)
        deg = float(np.degrees(phase_rad))
        if has_sw:
            ax_phase.axvline(deg, color=sp_col, ls=":", lw=1.2, alpha=0.85, zorder=3)
            ax_phase.scatter([deg], [float(np.cos(phase_rad))], color=sp_col, edgecolor="white", lw=1.2, s=90, zorder=5)
        else:
            ax_phase.text(
                0.0,
                0.0,
                "No SW at spindle peak",
                ha="center",
                va="center",
                fontsize=8.3,
                color="#475569",
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#cbd5e1", "alpha": 0.9},
                zorder=6,
            )
        ax_phase.set_xlim(-180.0, 180.0)
        ax_phase.set_ylim(-1.12, 1.18)
        ax_phase.set_xticks([-180, -90, 0, 90, 180])
        ax_phase.set_xticklabels(["Down\n−180°", "Rise\n−90°", "Up\n0°", "Fall\n+90°", "Down\n+180°"], fontsize=7.8)
        ax_phase.set_yticks([])
        ax_phase.set_title("Where This Spindle Peaked on the Slow Wave\n(gray = coupled spindles in night)", fontsize=9.0, fontweight="bold", pad=6)
        ax_phase.spines["top"].set_visible(False)
        ax_phase.spines["right"].set_visible(False)
        ax_phase.spines["left"].set_visible(False)

        # 6) Right Middle: Coupling strength (ndPAC of overlapping SW)
        ax_bar.axvspan(0.0, 0.25, color="#f1f5f9", alpha=0.9)
        ax_bar.axvspan(0.25, 0.40, color="#fef3c7", alpha=0.65)
        ax_bar.axvspan(0.40, 0.75, color="#ffedd5", alpha=0.75)
        bar_col = FAST_COLOR if ndpac >= 0.40 else ("#d97706" if ndpac >= 0.25 else "#64748b")
        ax_bar.barh([0], [min(0.75, ndpac)], height=0.45, color=bar_col, edgecolor="#0f172a", lw=0.8, zorder=3)
        ax_bar.set_xlim(0.0, 0.75)
        ax_bar.set_ylim(-0.55, 0.55)
        ax_bar.set_yticks([])
        ax_bar.set_xticks([0.0, 0.25, 0.40, 0.75])
        ax_bar.set_xticklabels(["0\nNone", "0.25\nMod.", "0.40\nStrong", "0.75"], fontsize=7.8)
        tier = _ndpac_tier(ndpac, has_sw)
        txt_x = min(0.73, ndpac + 0.02) if ndpac < 0.45 else ndpac - 0.02
        txt_ha = "left" if ndpac < 0.45 else "right"
        txt_col = "#0f172a" if ndpac < 0.45 else "white"
        ax_bar.text(txt_x, 0.0, f"ndPAC = {ndpac:.3f} ({tier})", va="center", ha=txt_ha, fontsize=8.8, fontweight="bold", color=txt_col, zorder=4)
        ax_bar.set_title("Overlapping Slow-Wave ndPAC", fontsize=9.3, fontweight="bold", pad=6)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)
        ax_bar.spines["left"].set_visible(False)

        # 7) Right Bottom: Metrics card
        ax_info.axis("off")
        if has_sw:
            sw_r = df_sw.iloc[c_sw_idx]
            sw_txt = f"Yes ({float(sw_r['PTP']):.0f} µV, {float(sw_r['Frequency']):.2f} Hz)"
        else:
            sw_txt = "No overlapping YASA SW"
        n_coupled_total = int(np.sum(coupled_mask))
        phase_txt = f"{deg:+.1f}°" if has_sw else "n/a (no SW)"
        info_text = (
            f"Spindle: {ev_pos + 1:,} / {len(order):,} ({n_coupled_total:,} w/ SW)  |  {row['SleepStage']}\n"
            f"EDF Time: {_format_hms(t_peak)}  ({t_peak:.1f} s)\n"
            f"Freq: {sp_freq:.2f} Hz  |  Dur: {row['Duration']:.2f} s\n"
            f"SW Phase @ Peak: {phase_txt}\n"
            f"Coupled SW: {sw_txt}  |  Art: {art_sec:.2f} s"
        )
        ax_info.text(
            0.5,
            0.5,
            info_text,
            transform=ax_info.transAxes,
            ha="center",
            va="center",
            fontsize=8.5,
            linespacing=1.55,
            bbox={"boxstyle": "round,pad=0.55", "fc": "#f8fafc", "ec": "#cbd5e1", "lw": 1.1},
        )

        fig.suptitle(
            f"[{rec_idx + 1}/{len(edf_names)}] {data['stem']} ({args.channel}) — "
            f"Spindle–Slow-Wave Coupling Viewer (Full EDF: {data['dur_h']:.2f} h · {BROAD_LABELS[fb]} · Sort: {SORT_LABELS[SORT_MODES[sort_idx]]})",
            fontsize=11.3,
            fontweight="bold",
        )
        fig.canvas.draw_idle()

    def step_event(delta: int) -> None:
        """Move `delta` spindles forward or backward in the current sort order."""
        # Step 1: Load cached night data, sort spindles, and extract the current spindle's metadata.
        nonlocal ev_pos
        ev_pos += delta
        render()

    def step_to_coupled(direction: int) -> None:
        """Jump to the next (`+1`) or previous (`-1`) spindle that overlaps a slow wave."""
        # Step 1: Load cached night data, sort spindles, and extract the current spindle's metadata.
        nonlocal ev_pos
        data = load_night_data(edf_names[rec_idx], args.channel, stages, cache)
        df_sp = data["spindles_by_broad"][BROAD_MODES[broad_idx]]
        order = _sorted_indices(df_sp, SORT_MODES[sort_idx])
        if len(order) == 0:
            return
        coupled = df_sp["coupled_sw_idx"].to_numpy(int) >= 0
        if not np.any(coupled):
            return
        n_ev = len(order)
        for offset in range(1, n_ev + 1):
            cand = (ev_pos + direction * offset) % n_ev
            if coupled[int(order[cand])]:
                ev_pos = cand
                render()
                return

    def step_night(delta: int) -> None:
        """Switch to the next (`+1`) or previous (`-1`) EDF recording (resets event index)."""
        nonlocal rec_idx, ev_pos
        rec_idx = (rec_idx + delta) % len(edf_names)
        ev_pos = 0
        render()

    def cycle_sort() -> None:
        """Cycle spindle ordering: Time -> Strongest (ndPAC) -> Weakest."""
        nonlocal sort_idx, ev_pos
        sort_idx = (sort_idx + 1) % len(SORT_MODES)
        ev_pos = 0
        buttons["sort"].label.set_text(f"Sort: {SORT_LABELS[SORT_MODES[sort_idx]]}")
        render()

    def toggle_broad() -> None:
        """Toggle YASA broadband normalization range between 4–30 Hz and 1–30 Hz."""
        nonlocal broad_idx, ev_pos
        broad_idx = (broad_idx + 1) % len(BROAD_MODES)
        ev_pos = 0
        buttons["broad"].label.set_text(BROAD_LABELS[BROAD_MODES[broad_idx]])
        render()

    # Step 3: Connect buttons and keyboard shortcuts, render initial view, and show/save.
    buttons["prev_ev"].on_clicked(lambda _e: step_event(-1))
    buttons["next_ev"].on_clicked(lambda _e: step_event(1))
    buttons["next_coupled"].on_clicked(lambda _e: step_to_coupled(1))
    buttons["sort"].on_clicked(lambda _e: cycle_sort())
    buttons["broad"].on_clicked(lambda _e: toggle_broad())
    buttons["prev_night"].on_clicked(lambda _e: step_night(-1))
    buttons["next_night"].on_clicked(lambda _e: step_night(1))

    def on_key(event) -> None:
        """Handle keyboard shortcuts for stepping, jumping to coupled events, sorting, and nights."""
        if event.key == "left":
            step_event(-1)
        elif event.key == "right":
            step_event(1)
        elif event.key == "shift+left":
            step_event(-10)
        elif event.key == "shift+right":
            step_event(10)
        elif event.key == "n":
            step_to_coupled(1)
        elif event.key == "p":
            step_to_coupled(-1)
        elif event.key == "s":
            cycle_sort()
        elif event.key == "y":
            toggle_broad()
        elif event.key == "[":
            step_night(-1)
        elif event.key == "]":
            step_night(1)

    fig.canvas.mpl_connect("key_press_event", on_key)
    render()

    if args.save_preview:
        out = Path(args.save_preview)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
        print(f"Saved viewer preview -> {out}")
        plt.close(fig)
        return

    print("Controls: Left/Right (Shift = ±10) step | N/P next/prev coupled spindle | S sort | Y toggle YASA broad | [ / ] nights.")
    plt.show()


if __name__ == "__main__":
    main()
