"""
Interactive PSG Epoch & Sleep Spindle Viewer
============================================
Multi-recording 30-second epoch browser backed by pre-exported YASA CSV spindles
(`outputs/spindles_csv/yasa/<stem>.csv`) with optional live Standard Custom /
Dip-Bridged detector overlay (`--compare-custom` or press `C` / `1` / `2`).

Inputs:
    - EDF recordings in `DATA_DIR` (256 Hz EEG in µV, EKG in mV, hypnogram,
      per-channel artifact flags) loaded via `load_recording` and `load_ecg`.
    - YASA spindle CSVs (auto-exported if missing when `overwrite=False`).

Layout (4 stacked panels):
    1. Full-night hypnogram with red artifact bars and blue current-epoch cursor.
    2. 30 s raw EEG (µV) colored by sleep stage, with spindle & artifact overlays.
    3. 30 s 11–16 Hz sigma signal + Hilbert amplitude envelope (µV) + 1.5/2.0 SD lines.
    4. 30 s filtered EKG (0.5–40 Hz, mV) with detected R-peaks and epoch HR (bpm).
"""

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

from initial_edf_parsing.core.reading_working import (
    HYP_Y_LABELS,
    STAGE_COLORS,
    STAGE_NAMES,
    STAGE_TO_HYP_Y,
    compute_epoch_ecg_stats,
    contiguous_runs,
    edf_files,
    load_ecg,
    load_recording,
)
from initial_edf_parsing.core.spindle_beatmap import (
    FAST_COLOR,
    REF_CUTOFF_HZ,
    SLOW_COLOR,
)
from initial_edf_parsing.spindles.export_spindles_csv import (
    export_spindles_for_recording,
)
from initial_edf_parsing.spindles.spindles import (
    SPINDLES_CSV_DIR,
    detect_custom_spindles,
    detect_custom_spindles_bridged,
    filter_spindles_min_coincidence,
    load_yasa_spindles_csv,
)


def _resolve_rec_index(edf_names: list[str], target: str | None) -> int:
    """Resolve CLI `--recording` (filename or stem) to an index in `edf_names`."""
    if target is None:
        return edf_names.index("BB0008_SP2.edf") if "BB0008_SP2.edf" in edf_names else 0
    for i, name in enumerate(edf_names):
        if target == name or target == Path(name).stem:
            return i
    raise ValueError(
        f"Recording {target!r} not found. Available: {', '.join(edf_names)}"
    )


def main() -> None:
    """Launch the interactive Matplotlib 30 s epoch & spindle viewer."""
    # Step 1: Parse CLI options and initialize the mutable viewer state dictionary.
    parser = argparse.ArgumentParser(
        description="Interactive 30 s PSG epoch & spindle viewer."
    )
    parser.add_argument(
        "--recording", help="Initial EDF filename or stem (default: BB0008_SP3)."
    )
    parser.add_argument(
        "--channel", default="C3", help="EEG channel to display (default: C3)."
    )
    parser.add_argument(
        "--compare-custom",
        action="store_true",
        help="Start with live Standard Custom & Dip-Bridged detector overlay enabled.",
    )
    args = parser.parse_args()

    edf_names = [p.name for p in edf_files]
    if not edf_names:
        raise FileNotFoundError("No EDF files found in Guildford/.")

    channel = args.channel
    epoch_sec = 30
    min_channels_threshold = 5

    # Mutable GUI state dictionary shared across all button/keyboard callbacks.
    state = {
        "rec_idx": _resolve_rec_index(edf_names, args.recording),
        "epoch": 0,
        "y_lim": 100.0,
        "ecg_y_lim": 0.5,
        "show_yasa": True,
        "show_custom": bool(args.compare_custom),
        "show_bridged": bool(args.compare_custom),
        "show_artifacts": True,
        "filter_min_ch": False,
        "show_rpeaks": True,
        "edf_name": "",
        "signal": np.array([]),
        "fs": 256,
        "hypnogram": np.array([]),
        "art_mask": np.array([], dtype=bool),
        "is_n2": np.array([], dtype=bool),
        "sigma": np.array([]),
        "envelope": np.array([]),
        "sigma_thresh": None,
        "sigma_high_thresh": None,
        "ecg_clean": np.array([]),
        "ecg_rpeaks": np.array([], dtype=int),
        "epoch_len": 7680,
        "n_epochs": 1,
        "t": np.array([]),
        "art_epochs": np.array([], dtype=bool),
        "n_art_epochs": 0,
        "art_pct": 0.0,
        "art_intervals": [],
        "yasa_spindles": [],
        "custom_spindles": None,
        "bridged_spindles": None,
    }

    def ensure_custom_spindles() -> None:
        """Lazily run Standard Custom & Dip-Bridged detectors on the current recording."""
        if (
            state["custom_spindles"] is not None
            and state["bridged_spindles"] is not None
        ):
            return
        env = state["envelope"]
        is_n2 = state["is_n2"]
        # Compute clean-N2 envelope baseline mean & SD for threshold reference lines.
        env_mean = float(np.mean(env[is_n2]))
        env_std = float(np.std(env[is_n2]))
        state["sigma_thresh"] = env_mean + 1.5 * env_std
        state["sigma_high_thresh"] = env_mean + 2.0 * env_std
        state["custom_spindles"] = detect_custom_spindles(
            state["signal"], state["fs"], is_n2, sigma=state["sigma"], envelope=env
        )
        state["bridged_spindles"] = detect_custom_spindles_bridged(
            state["signal"], state["fs"], is_n2, sigma=state["sigma"], envelope=env
        )

    def load_current_recording() -> None:
        """Load EEG, EKG, hypnogram, artifacts, and YASA CSV spindles for `state['rec_idx']`."""
        # Step 1: Load EEG, hypnogram, artifact flags, and aligned EKG + R-peaks.
        edf_name = edf_names[state["rec_idx"]]
        state["edf_name"] = edf_name
        print(f"Loading {edf_name} ({channel}), EKG & YASA spindle CSV...")
        signal, fs, hypnogram, artefacts, art_idx = load_recording(edf_name, channel)
        art_mask = artefacts[:, art_idx] != 0

        ecg_data = load_ecg(edf_name)
        if ecg_data["fs"] != fs:
            raise ValueError(
                f"Sampling rate mismatch for {edf_name}: EEG={fs} vs EKG={ecg_data['fs']}"
            )

        # Step 2: Compute 11-16 Hz sigma bandpass + Hilbert envelope for the whole night.
        # Precompute 11-16 Hz sigma bandpass and Hilbert envelope for the whole night.
        sos = butter(4, (11, 16), btype="bandpass", fs=fs, output="sos")
        sigma = sosfiltfilt(sos, signal)
        envelope = np.abs(hilbert(sigma))

        # Step 3: Slice artifacts into 30 s epochs and load (or export) YASA spindle CSV.
        # Reshape sample-level artifact mask into (n_epochs, epoch_len) to flag any
        # 30 s epoch containing at least one artifacted sample.
        epoch_len = fs * epoch_sec
        n_epochs = len(signal) // epoch_len
        ep_art = art_mask[: n_epochs * epoch_len].reshape(n_epochs, epoch_len)
        art_epochs = np.any(ep_art, axis=1)
        n_art = int(np.sum(art_epochs))

        # Export YASA CSV if not yet cached on disk, then load it for fast browsing.
        export_spindles_for_recording(edf_name, channel=channel, overwrite=False)
        yasa_sp = load_yasa_spindles_csv(edf_name, fs, base_dir=SPINDLES_CSV_DIR)

        state.update(
            {
                "signal": signal,
                "fs": fs,
                "hypnogram": hypnogram,
                "art_mask": art_mask,
                "is_n2": (hypnogram == 2) & (~art_mask),
                "sigma": sigma,
                "envelope": envelope,
                "sigma_thresh": None,
                "sigma_high_thresh": None,
                "ecg_clean": ecg_data["ecg_clean"],
                "ecg_rpeaks": ecg_data["rpeaks"],
                "ecg_y_lim": ecg_data["y_lim_mv"],
                "epoch_len": epoch_len,
                "n_epochs": n_epochs,
                "t": np.linspace(0, epoch_sec, epoch_len, endpoint=False),
                "epoch": int(np.clip(state["epoch"], 0, n_epochs - 1)),
                "art_epochs": art_epochs,
                "n_art_epochs": n_art,
                "art_pct": (n_art / n_epochs * 100.0) if n_epochs else 0.0,
                # (start_epoch, duration_epochs) tuples for broken_barh hypnogram overlay.
                "art_intervals": [(s, e - s) for s, e in contiguous_runs(art_epochs)],
                "yasa_spindles": yasa_sp,
                "custom_spindles": None,
                "bridged_spindles": None,
            }
        )
        if state["show_custom"] or state["show_bridged"]:
            ensure_custom_spindles()

    def active_yasa() -> list[dict]:
        """Return YASA spindles, optionally filtered to >= `min_channels_threshold` channels."""
        sp = state["yasa_spindles"]
        if not state["filter_min_ch"]:
            return sp
        return filter_spindles_min_coincidence(sp, min_channels=min_channels_threshold)

    # Step 2: Load the initial recording and build the 4-row Matplotlib figure.
    load_current_recording()

    fig, (ax_hyp, ax_eeg, ax_sig, ax_ecg) = plt.subplots(
        4, 1, figsize=(13.5, 9.0), gridspec_kw={"height_ratios": [1.05, 2.35, 1.3, 1.3]}
    )
    plt.subplots_adjust(bottom=0.15, top=0.95, hspace=0.35)

    # Cache persistent Matplotlib Line2D/axvline/broken_barh artists for fast in-place updates.
    artists = {
        "highlights": [],
        "hyp_cursor": None,
        "eeg_line": None,
        "sig_line": None,
        "env_line": None,
        "ecg_line": None,
        "rpeak_line": None,
        "art_span_col": None,
        "art_bar_col": None,
        "thresh_lines": [],
    }

    def update_hyp_title() -> None:
        """Refresh the hypnogram panel title with active YASA spindle counts."""
        y_act = len(active_yasa())
        mode_tag = (
            f">={min_channels_threshold} Ch" if state["filter_min_ch"] else "All 1+ Ch"
        )
        ax_hyp.set_title(
            f"Full-Night Hypnogram — {state['edf_name']} [YASA CSV ({mode_tag}): {y_act}/{len(state['yasa_spindles'])}]",
            fontsize=9.5,
            fontweight="bold",
        )

    def sync_thresh_lines() -> None:
        """Add or remove the 1.5 SD and 2.0 SD horizontal threshold lines on `ax_sig`."""
        while artists["thresh_lines"]:
            artists["thresh_lines"].pop().remove()
        if (state["show_custom"] or state["show_bridged"]) and state[
            "sigma_thresh"
        ] is not None:
            artists["thresh_lines"].append(
                ax_sig.axhline(
                    state["sigma_thresh"],
                    color="#d62728",
                    ls="--",
                    lw=1.0,
                    label=f"Base 1.5 SD ({state['sigma_thresh']:.1f} µV)",
                )
            )
            artists["thresh_lines"].append(
                ax_sig.axhline(
                    state["sigma_high_thresh"],
                    color="#2ca02c",
                    ls=":",
                    lw=1.1,
                    label=f"Peak 2.0 SD ({state['sigma_high_thresh']:.1f} µV)",
                )
            )
        ax_sig.legend(loc="upper right", fontsize=8, ncol=4)

    def rebuild_recording_axes() -> None:
        """Clear and reconstruct all 4 axes whenever a new EDF recording is loaded."""
        # Step 1: Clear all 4 axes and draw the full-night hypnogram + artifact bars.
        for ax in (ax_hyp, ax_eeg, ax_sig, ax_ecg):
            ax.clear()
        artists["thresh_lines"].clear()

        # Sample one stage code per 30 s epoch and map to hypnogram Y-axis positions.
        n_epochs = state["n_epochs"]
        epoch_len = state["epoch_len"]
        hyp_codes = state["hypnogram"][: n_epochs * epoch_len : epoch_len]
        hyp_y = np.array(
            [STAGE_TO_HYP_Y.get(int(c), np.nan) for c in hyp_codes], dtype=float
        )

        art_span = ax_hyp.broken_barh(
            state["art_intervals"],
            (-1.5, 7.0),
            facecolors="#ff4d4d",
            edgecolors="none",
            alpha=0.16,
            zorder=0,
        )
        art_bar = ax_hyp.broken_barh(
            state["art_intervals"],
            (-1.35, 0.7),
            facecolors="#d62728",
            edgecolors="none",
            alpha=0.85,
            zorder=1,
            label=f"Artifact ({state['n_art_epochs']}/{n_epochs} ep, {state['art_pct']:.1f}%)",
        )
        art_span.set_visible(state["show_artifacts"])
        art_bar.set_visible(state["show_artifacts"])
        artists["art_span_col"] = art_span
        artists["art_bar_col"] = art_bar

        ax_hyp.step(
            np.arange(n_epochs),
            hyp_y,
            where="post",
            color="#222222",
            lw=1.0,
            zorder=2,
            label="Sleep Stage",
        )
        ax_hyp.set_yticks([-1, 0, 1, 2, 3, 4, 5])
        ax_hyp.set_yticklabels(["Art", *HYP_Y_LABELS], fontsize=8)
        ax_hyp.set_ylim(-1.5, 5.5)
        ax_hyp.invert_yaxis()
        ax_hyp.set_xlim(0, n_epochs)
        update_hyp_title()
        ax_hyp.grid(True, ls="--", alpha=0.3)
        ax_hyp.legend(loc="upper right", fontsize=8, framealpha=0.9)
        artists["hyp_cursor"] = ax_hyp.axvline(
            state["epoch"], color="#0066cc", lw=2.0, zorder=5
        )

        # Step 2: Create persistent line artists for EEG, sigma/envelope, and EKG + R-peaks.
        t = state["t"]
        (artists["eeg_line"],) = ax_eeg.plot(
            t, state["signal"][:epoch_len], lw=0.8, label=f"{channel} EEG"
        )
        ax_eeg.set_xlim(0, epoch_sec)
        ax_eeg.set_ylabel("EEG (µV)")
        ax_eeg.grid(True, ls="--", alpha=0.35)

        (artists["sig_line"],) = ax_sig.plot(
            t,
            state["sigma"][:epoch_len],
            color="#555555",
            lw=0.7,
            label="Sigma (11–16 Hz)",
        )
        (artists["env_line"],) = ax_sig.plot(
            t,
            state["envelope"][:epoch_len],
            color="#d62728",
            lw=1.2,
            label="Hilbert Envelope",
        )
        ax_sig.set_xlim(0, epoch_sec)
        ax_sig.set_ylim(-35, 35)
        ax_sig.set_ylabel("Sigma (µV)")
        ax_sig.grid(True, ls="--", alpha=0.35)
        sync_thresh_lines()

        (artists["ecg_line"],) = ax_ecg.plot(
            t,
            state["ecg_clean"][:epoch_len],
            color="#00796b",
            lw=0.8,
            label="EKG (0.5–40 Hz)",
        )
        (artists["rpeak_line"],) = ax_ecg.plot(
            [], [], "o", color="#d62728", ms=4.0, label="R-peaks"
        )
        ax_ecg.set_xlim(0, epoch_sec)
        ax_ecg.set_ylim(-state["ecg_y_lim"], state["ecg_y_lim"])
        ax_ecg.set_xlabel(
            "Time in epoch (s)  [◀/▶ epoch | S/W spindle | E/Q art | [/] rec | ↑/↓ EEG µV | -/= EKG mV | C custom | Y/A/5/R toggle]"
        )
        ax_ecg.set_ylabel("EKG (mV)")
        ax_ecg.grid(True, ls="--", alpha=0.35)
        ax_ecg.legend(loc="upper right", fontsize=8, ncol=2)

    def draw_spindle_spans(spindles, start, end, y_pos, tag, fixed_colors=None) -> int:
        """Overlay shaded spindle spans and label badges on `ax_eeg` and `ax_sig` for `[start, end)`."""
        fs = state["fs"]
        count = 0
        compare_mode = state["show_custom"] or state["show_bridged"]
        for sp in spindles:
            if sp["end"] > start and sp["start"] < end:
                count += 1
                # Clip spindle boundaries to the visible 30 s epoch [0, epoch_sec].
                s_t = max(0.0, (sp["start"] - start) / fs)
                e_t = min(float(epoch_sec), (sp["end"] - start) / fs)
                if fixed_colors is not None:
                    face, edge = fixed_colors
                    lbl = f"{tag} Spindle" if count == 1 else ""
                else:
                    # Color-code YASA spindles by slow (<13 Hz) vs. fast (>=13 Hz) frequency.
                    is_slow = sp["freq"] < REF_CUTOFF_HZ
                    face = "#dbeafe" if is_slow else "#ffedd5"
                    edge = SLOW_COLOR if is_slow else FAST_COLOR
                    lbl = (
                        f"Slow YASA (<{REF_CUTOFF_HZ:g} Hz)"
                        if is_slow
                        else f"Fast YASA (≥{REF_CUTOFF_HZ:g} Hz)"
                    )
                for ax in (ax_eeg, ax_sig):
                    artists["highlights"].append(
                        ax.axvspan(
                            s_t,
                            e_t,
                            facecolor=face,
                            edgecolor=edge,
                            alpha=0.38,
                            label=lbl if ax is ax_eeg else "",
                        )
                    )
                n_ch = int(sp.get("n_channels", 1))
                header = tag if compare_mode else f"YASA ({n_ch}ch)"
                artists["highlights"].append(
                    ax_eeg.text(
                        0.5 * (s_t + e_t),
                        y_pos,
                        f"{header}\n{sp['dur']:.2f}s | {sp['freq']:.1f}Hz",
                        ha="center",
                        va="center",
                        fontsize=7.4,
                        fontweight="bold",
                        bbox=dict(
                            boxstyle="round,pad=0.18",
                            facecolor="white",
                            edgecolor=edge,
                            alpha=0.9,
                        ),
                    )
                )
        return count

    def update_view() -> None:
        """Update all traces, overlays, legends, and titles for the current epoch."""
        # Remove transient per-epoch overlays (spindle spans, artifact bands, text badges).
        # Step 1: Remove transient per-epoch overlays (spindle spans, artifact bands, badges).
        while artists["highlights"]:
            try:
                artists["highlights"].pop().remove()
            except ValueError:
                pass

        # Step 2: Update the hypnogram cursor and 30 s EEG, sigma, envelope, and EKG lines.
        ep = state["epoch"]
        fs = state["fs"]
        epoch_len = state["epoch_len"]
        start, end = ep * epoch_len, (ep + 1) * epoch_len
        stage = int(state["hypnogram"][start])
        sec = ep * epoch_sec
        time_str = f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"
        y_lim = state["y_lim"]
        ecg_y_lim = state["ecg_y_lim"]

        # Update line data in place (much faster than clearing and re-plotting).
        artists["hyp_cursor"].set_xdata([ep, ep])
        artists["eeg_line"].set_ydata(state["signal"][start:end])
        artists["eeg_line"].set_color(STAGE_COLORS.get(stage, "#1f77b4"))
        ax_eeg.set_ylim(-y_lim, y_lim)

        artists["sig_line"].set_ydata(state["sigma"][start:end])
        artists["env_line"].set_ydata(state["envelope"][start:end])
        artists["ecg_line"].set_ydata(state["ecg_clean"][start:end])
        ax_ecg.set_ylim(-ecg_y_lim, ecg_y_lim)

        # Step 3: Compute epoch R-peaks / heart rate and overlay artifacts + active spindles.
        ecg_stats = compute_epoch_ecg_stats(state["ecg_rpeaks"], start, end, fs)
        if state["show_rpeaks"] and len(ecg_stats["rpeaks"]) > 0:
            artists["rpeak_line"].set_data(
                (ecg_stats["rpeaks"] - start) / fs,
                state["ecg_clean"][ecg_stats["rpeaks"]],
            )
        else:
            artists["rpeak_line"].set_data([], [])
        hr_str = (
            f"{ecg_stats['hr_bpm']:.1f} bpm"
            if not np.isnan(ecg_stats["hr_bpm"])
            else "-- bpm"
        )
        artists["ecg_line"].set_label(f"EKG (0.5–40 Hz, ±{ecg_y_lim:.2f} mV)")
        artists["rpeak_line"].set_label(
            f"R-peaks ({ecg_stats['n_beats']} beats, {hr_str})"
            if state["show_rpeaks"]
            else "R-peaks (OFF)"
        )
        ax_ecg.legend(loc="upper right", fontsize=8, ncol=2)

        art_ep = state["art_mask"][start:end]
        if state["show_artifacts"] and np.any(art_ep):
            for a_s, a_e in contiguous_runs(art_ep):
                artists["highlights"].append(
                    ax_eeg.axvspan(
                        a_s / fs, a_e / fs, color="red", alpha=0.15, label="Artifact"
                    )
                )

        compare_mode = state["show_custom"] or state["show_bridged"]
        c_cnt = (
            draw_spindle_spans(
                state["custom_spindles"],
                start,
                end,
                y_lim * 0.82,
                "Custom",
                fixed_colors=("#ffe0b2", "#ea580c"),
            )
            if state["show_custom"] and state["custom_spindles"] is not None
            else 0
        )
        b_cnt = (
            draw_spindle_spans(
                state["bridged_spindles"],
                start,
                end,
                y_lim * 0.56,
                "Bridged",
                fixed_colors=("#c8f7c5", "#2ca02c"),
            )
            if state["show_bridged"] and state["bridged_spindles"] is not None
            else 0
        )
        y_pos_yasa = y_lim * 0.30 if compare_mode else y_lim * 0.72
        y_cnt = (
            draw_spindle_spans(
                active_yasa(),
                start,
                end,
                y_pos_yasa,
                "YASA",
                fixed_colors=("#d0edff", "#007acc") if compare_mode else None,
            )
            if state["show_yasa"]
            else 0
        )

        art_status = (
            f"ARTIFACT ({np.sum(art_ep) / fs:.1f}s)" if np.any(art_ep) else "CLEAN"
        )
        ch_tag = f">={min_channels_threshold}ch" if state["filter_min_ch"] else "1+ch"
        cnt_str = (
            f"C:{c_cnt} B:{b_cnt} Y:{y_cnt}"
            if compare_mode
            else f"YASA ({ch_tag}): {y_cnt}"
        )
        ax_eeg.set_title(
            f"[{state['edf_name']}] Epoch {ep + 1}/{state['n_epochs']} | {time_str} | {STAGE_NAMES.get(stage, stage)} "
            f"| [{art_status}] | HR: {hr_str} ({ecg_stats['n_beats']} beats) | {cnt_str} | ±{int(y_lim)} µV",
            fontsize=10.3,
            fontweight="bold",
        )

        handles, labels = ax_eeg.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax_eeg.legend(by_label.values(), by_label.keys(), loc="upper right", fontsize=8)
        fig.canvas.draw_idle()

    def step_epoch(delta: int) -> None:
        """Advance or rewind by `delta` epochs (clamped to `[0, n_epochs - 1]`)."""
        state["epoch"] = int(np.clip(state["epoch"] + delta, 0, state["n_epochs"] - 1))
        update_view()

    def step_recording(delta: int) -> None:
        """Switch to the next (`+1`) or previous (`-1`) EDF recording (wraps around)."""
        state["rec_idx"] = (state["rec_idx"] + delta) % len(edf_names)
        state["epoch"] = 0
        artists["highlights"].clear()
        load_current_recording()
        rebuild_recording_axes()
        update_view()

    def jump_spindle(direction: int = 1) -> None:
        """Jump to the next (`+1`) or previous (`-1`) epoch containing any visible spindle."""
        pool = active_yasa() if state["show_yasa"] else []
        if state["show_custom"] and state["custom_spindles"]:
            pool = pool + state["custom_spindles"]
        if state["show_bridged"] and state["bridged_spindles"]:
            pool = pool + state["bridged_spindles"]
        if not pool:
            pool = active_yasa()
        ep_len = state["epoch_len"]
        rng = (
            range(state["epoch"] + 1, state["n_epochs"])
            if direction > 0
            else range(state["epoch"] - 1, -1, -1)
        )
        for ep in rng:
            s, e = ep * ep_len, (ep + 1) * ep_len
            if any(sp["end"] > s and sp["start"] < e for sp in pool):
                state["epoch"] = ep
                update_view()
                return

    def jump_artifact(direction: int = 1) -> None:
        """Jump to the next (`+1`) or previous (`-1`) epoch containing an artifact."""
        rng = (
            range(state["epoch"] + 1, state["n_epochs"])
            if direction > 0
            else range(state["epoch"] - 1, -1, -1)
        )
        for ep in rng:
            if state["art_epochs"][ep]:
                state["epoch"] = ep
                update_view()
                return

    def toggle_custom(_event=None, mode: str = "both") -> None:
        """Toggle Standard Custom (`1`), Dip-Bridged (`2`), or both (`C`) overlays."""
        if mode == "both":
            target = not (state["show_custom"] or state["show_bridged"])
            state["show_custom"] = target
            state["show_bridged"] = target
        elif mode == "custom":
            state["show_custom"] = not state["show_custom"]
        elif mode == "bridged":
            state["show_bridged"] = not state["show_bridged"]
        if state["show_custom"] or state["show_bridged"]:
            ensure_custom_spindles()
        on = state["show_custom"] or state["show_bridged"]
        btn_custom.label.set_text(f"Custom: {'ON' if on else 'OFF'}")
        btn_custom.color = "#ffe0b2" if on else "#e0e0e0"
        sync_thresh_lines()
        update_view()

    def toggle_yasa(_event=None) -> None:
        """Toggle YASA spindle overlay visibility."""
        state["show_yasa"] = not state["show_yasa"]
        btn_yasa.label.set_text(f"YASA: {'ON' if state['show_yasa'] else 'OFF'}")
        update_view()

    def toggle_artifacts(_event=None) -> None:
        """Toggle red artifact shading on both the hypnogram and EEG panel."""
        state["show_artifacts"] = not state["show_artifacts"]
        artists["art_span_col"].set_visible(state["show_artifacts"])
        artists["art_bar_col"].set_visible(state["show_artifacts"])
        btn_art.label.set_text(
            f"Artifacts: {'ON' if state['show_artifacts'] else 'OFF'}"
        )
        btn_art.color = "#ffcccc" if state["show_artifacts"] else "#e0e0e0"
        update_view()

    def toggle_min_ch(_event=None) -> None:
        """Toggle filtering YASA spindles to >= `min_channels_threshold` channels."""
        state["filter_min_ch"] = not state["filter_min_ch"]
        btn_min_ch.label.set_text(
            f">={min_channels_threshold} Ch: {'ON' if state['filter_min_ch'] else 'OFF'}"
        )
        btn_min_ch.color = "#e6ccff" if state["filter_min_ch"] else "#e0e0e0"
        update_hyp_title()
        update_view()

    def on_click(event) -> None:
        """Jump directly to the clicked epoch when clicking inside the hypnogram."""
        if event.inaxes is ax_hyp and event.xdata is not None:
            state["epoch"] = int(np.clip(event.xdata, 0, state["n_epochs"] - 1))
            update_view()

    def on_key(event) -> None:
        """Handle keyboard shortcuts for epoch/recording navigation, scaling, and toggles."""
        if event.key in ("right", "d"):
            step_epoch(1)
        elif event.key in ("left", "a"):
            step_epoch(-1)
        elif event.key in ("s", "S"):
            jump_spindle(1)
        elif event.key in ("w", "W"):
            jump_spindle(-1)
        elif event.key in ("e", "E"):
            jump_artifact(1)
        elif event.key in ("q", "Q"):
            jump_artifact(-1)
        elif event.key == "]":
            step_recording(1)
        elif event.key == "[":
            step_recording(-1)
        elif event.key == "up":
            state["y_lim"] = max(25.0, state["y_lim"] - 25.0)
            update_view()
        elif event.key == "down":
            state["y_lim"] = min(400.0, state["y_lim"] + 25.0)
            update_view()
        elif event.key in ("-", "_"):
            state["ecg_y_lim"] = min(3.0, round(state["ecg_y_lim"] + 0.05, 2))
            update_view()
        elif event.key in ("=", "+"):
            state["ecg_y_lim"] = max(0.05, round(state["ecg_y_lim"] - 0.05, 2))
            update_view()
        elif event.key in ("c", "C"):
            toggle_custom(mode="both")
        elif event.key == "1":
            toggle_custom(mode="custom")
        elif event.key == "2":
            toggle_custom(mode="bridged")
        elif event.key in ("y", "Y", "3"):
            toggle_yasa()
        elif event.key == "4":
            toggle_artifacts()
        elif event.key == "5":
            toggle_min_ch()
        elif event.key in ("r", "R"):
            state["show_rpeaks"] = not state["show_rpeaks"]
            update_view()

    # Step 3: Wire interactive bottom buttons, mouse-click, and keyboard shortcuts, then show GUI.
    btn_prev_rec = Button(
        plt.axes([0.02, 0.035, 0.08, 0.05]), "◀◀ Rec", color="#e2e8f0"
    )
    btn_next_rec = Button(
        plt.axes([0.11, 0.035, 0.08, 0.05]), "Rec ▶▶", color="#e2e8f0"
    )
    btn_prev = Button(plt.axes([0.20, 0.035, 0.07, 0.05]), "◀ Ep")
    btn_next = Button(plt.axes([0.28, 0.035, 0.07, 0.05]), "Ep ▶")
    btn_pspn = Button(
        plt.axes([0.36, 0.035, 0.095, 0.05]), "◀ Prev Spn", color="#ffebcc"
    )
    btn_nspn = Button(
        plt.axes([0.465, 0.035, 0.095, 0.05]), "Next Spn ▶", color="#ffebcc"
    )
    btn_custom = Button(
        plt.axes([0.57, 0.035, 0.095, 0.05]),
        f"Custom: {'ON' if args.compare_custom else 'OFF'}",
        color="#ffe0b2" if args.compare_custom else "#e0e0e0",
    )
    btn_yasa = Button(plt.axes([0.675, 0.035, 0.09, 0.05]), "YASA: ON", color="#d0edff")
    btn_art = Button(
        plt.axes([0.775, 0.035, 0.10, 0.05]), "Artifacts: ON", color="#ffcccc"
    )
    btn_min_ch = Button(
        plt.axes([0.885, 0.035, 0.095, 0.05]),
        f">={min_channels_threshold} Ch: OFF",
        color="#e0e0e0",
    )

    btn_prev_rec.on_clicked(lambda _: step_recording(-1))
    btn_next_rec.on_clicked(lambda _: step_recording(1))
    btn_prev.on_clicked(lambda _: step_epoch(-1))
    btn_next.on_clicked(lambda _: step_epoch(1))
    btn_pspn.on_clicked(lambda _: jump_spindle(-1))
    btn_nspn.on_clicked(lambda _: jump_spindle(1))
    btn_custom.on_clicked(lambda _: toggle_custom(mode="both"))
    btn_yasa.on_clicked(toggle_yasa)
    btn_art.on_clicked(toggle_artifacts)
    btn_min_ch.on_clicked(toggle_min_ch)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)

    rebuild_recording_axes()
    update_view()
    plt.show()


if __name__ == "__main__":
    main()
