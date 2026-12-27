"""NREM Stage-Wise Welch PSD & Representative Raw EEG Trace Comparison (N2 vs. N3 vs. N4).

Inputs:
    `BB0008_SP2.edf` (256 Hz C3 EEG in uV) + `.hypart` stage/artifact masks + YASA spindle CSV.
Outputs:
    - `outputs/figures/psd/psd_stage_comparison.png` (log 0.5–25 Hz & linear 8–20 Hz sigma PSD)
    - `outputs/figures/psd/traces_stage_comparison.png` (10 s raw EEG epochs on +/-100 uV scale)
"""

from dataclasses import dataclass
import sys
import matplotlib

if __name__ == "__main__" and "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

from initial_edf_parsing.core.paths import PSD_FIG_DIR
from initial_edf_parsing.core.reading_working import load_recording
from initial_edf_parsing.core.spindle_beatmap import FAST_COLOR, REF_CUTOFF_HZ, SLOW_COLOR
from initial_edf_parsing.spindles.spindles import load_yasa_spindles_csv


@dataclass
class CleanEpoch:
    """One artifact-free 10 s N2 EEG epoch.

    Attributes:
        start_sample: Inclusive start sample index in the 256 Hz recording.
        end_sample: Exclusive end sample index in the 256 Hz recording.
        segment: 1D `float64` EEG voltage array in uV of shape `(epoch_len,)`.
    """

    start_sample: int
    end_sample: int
    segment: np.ndarray


@dataclass
class SpindleSpan:
    """Relative time bounds and frequency of an interior YASA spindle inside a 10 s epoch.

    Attributes:
        rel_start_s: Spindle onset in seconds relative to epoch start.
        rel_end_s: Spindle offset in seconds relative to epoch start.
        freq_hz: Instantaneous spindle frequency in Hz.
    """

    rel_start_s: float
    rel_end_s: float
    freq_hz: float


def main() -> None:
    """Computes clean 10 s epoch Welch PSDs across N2/N3/N4 and saves PSD + raw trace figures."""
    # Step 1: Load data and annotations (only C3 is read, 256 Hz in uV)
    edf_name = "BB0008_SP2.edf"
    c3_signal, fs, hypnogram, artefacts, art_idx = load_recording(edf_name, "C3")

    # Step 2: Settings — 10 s non-overlapping epochs; 4 s Hann Welch windows (50% overlap -> 0.25 Hz bin spacing)
    epoch_sec = 10
    epoch_len = fs * epoch_sec
    nperseg = fs * 4  # 4-second Welch window gives 0.25 Hz resolution
    frequencies = np.fft.rfftfreq(nperseg, 1.0 / fs)

    stages = {
        "Stage 2 (N2)": [2],
        "Stage 3 (N3)": [3],
        "Stage 4 (N4)": [4],
    }
    colors = {
        "Stage 2 (N2)": "#1f77b4",
        "Stage 3 (N3)": "#2ca02c",
        "Stage 4 (N4)": "#d62728",
    }

    stage_psds = {s: [] for s in stages}
    clean_n2_epochs: list[CleanEpoch] = []
    sample_epochs: dict[str, np.ndarray] = {}

    # Step 3: Extract clean 10 s epochs (all samples have artefact == 0) and compute Welch PSD
    n_epochs = len(c3_signal) // epoch_len

    for i in range(n_epochs):
        start = i * epoch_len
        end = start + epoch_len

        if not np.all(artefacts[start:end, art_idx] == 0):
            continue

        current_stage = hypnogram[start:end]
        for name, stage_vals in stages.items():
            # Keep only homogeneous epochs where all 2560 samples belong to the target stage
            if np.all(np.isin(current_stage, stage_vals)):
                segment = c3_signal[start:end]
                _, psd = welch(
                    segment,
                    fs=fs,
                    window="hann",
                    nperseg=nperseg,
                    noverlap=nperseg // 2,
                    scaling="density",
                )
                stage_psds[name].append(psd)
                if name == "Stage 2 (N2)":
                    clean_n2_epochs.append(CleanEpoch(start, end, segment))
                elif name not in sample_epochs:
                    sample_epochs[name] = segment

    # Step 4: Pick a clean 10 s N2 epoch containing the highest-amplitude interior YASA spindle (1..9 s)
    yasa_n2 = load_yasa_spindles_csv(edf_name, fs, allowed_stages={"N2"})
    best_n2_seg = clean_n2_epochs[0].segment if clean_n2_epochs else None
    best_n2_sp: SpindleSpan | None = None
    best_amp = -1.0
    for ep in clean_n2_epochs:
        for sp in yasa_n2:
            rel_s = (sp["start"] - ep.start_sample) / fs
            rel_e = (sp["end"] - ep.start_sample) / fs
            if 1.0 <= rel_s and rel_e <= (epoch_sec - 1.0) and sp["peak_amp"] > best_amp:
                best_amp = sp["peak_amp"]
                best_n2_seg = ep.segment
                best_n2_sp = SpindleSpan(rel_s, rel_e, float(sp["freq"]))

    if best_n2_seg is not None:
        ordered_samples = {"Stage 2 (N2)": best_n2_seg}
        ordered_samples.update(sample_epochs)
        sample_epochs = ordered_samples

    # Step 5: Plot 2-panel PSD comparison (Left = log 0.5-25 Hz, Right = linear 8-20 Hz sigma)
    fig_psd, (ax_log, ax_sig) = plt.subplots(1, 2, figsize=(14, 6))

    # Subplot A: Full spectrum on logarithmic scale (0.5 - 25 Hz)
    for name, psd_list in stage_psds.items():
        if psd_list:
            mean_psd = np.mean(psd_list, axis=0)
            mask = (frequencies >= 0.5) & (frequencies <= 25)
            ax_log.semilogy(
                frequencies[mask],
                mean_psd[mask],
                label=f"{name} (n={len(psd_list)})",
                color=colors[name],
                linewidth=2,
            )

    ax_log.axvspan(0.5, 4, color="gray", alpha=0.15, label="Delta (0.5–4 Hz)")
    ax_log.axvspan(11, 16, color="orange", alpha=0.15, label="Sigma (11–16 Hz)")
    ax_log.set_title("Full Spectrum Comparison (Log Scale)", fontweight="bold")
    ax_log.set_xlabel("Frequency (Hz)")
    ax_log.set_ylabel(r"PSD (Log Scale, $\mu V^2 / Hz$)")
    ax_log.legend()
    ax_log.grid(True, which="both", alpha=0.3)

    # Subplot B: Zoomed into Sigma Band (8 - 20 Hz, Linear Scale)
    for name, psd_list in stage_psds.items():
        if psd_list:
            mean_psd = np.mean(psd_list, axis=0)
            mask = (frequencies >= 8) & (frequencies <= 20)
            f_sub = frequencies[mask]
            p_sub = mean_psd[mask]
            ax_sig.plot(f_sub, p_sub, label=name, color=colors[name], linewidth=2)

            if name == "Stage 2 (N2)":
                sp_mask = (f_sub >= 11) & (f_sub <= 16)
                pk_idx = int(np.argmax(p_sub[sp_mask]))
                peak_freq = float(f_sub[sp_mask][pk_idx])
                peak_power = float(p_sub[sp_mask][pk_idx])
                ax_sig.axvline(
                    peak_freq,
                    color=colors[name],
                    linestyle="--",
                    alpha=0.65,
                    linewidth=1.4,
                )
                ax_sig.plot(peak_freq, peak_power, "o", color=colors[name], ms=5.5, zorder=5)
                ax_sig.annotate(
                    f"N2 Peak: {peak_freq:.2f} Hz\n({peak_power:.2f} " + r"$\mu V^2/Hz$)",
                    xy=(peak_freq, peak_power),
                    xytext=(peak_freq + 1.35, peak_power * 1.15),
                    arrowprops=dict(arrowstyle="->", color=colors[name], lw=1.3),
                    fontsize=9.0,
                    fontweight="bold",
                    color=colors[name],
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=colors[name], alpha=0.92),
                )

    ax_sig.axvspan(11, 16, color="orange", alpha=0.15, label="Sigma Band (11–16 Hz)")
    ax_sig.set_title("Zoomed Sigma Band (Sleep Spindles)", fontweight="bold")
    ax_sig.set_xlabel("Frequency (Hz)")
    ax_sig.set_ylabel(r"PSD ($\mu V^2 / Hz$)")
    ax_sig.set_xlim(8, 20)
    ax_sig.legend()
    ax_sig.grid(True, alpha=0.3)

    fig_psd.tight_layout()
    psd_out_path = PSD_FIG_DIR / "psd_stage_comparison.png"
    psd_out_path.parent.mkdir(parents=True, exist_ok=True)
    fig_psd.savefig(psd_out_path, dpi=150)
    print(f"Saved {psd_out_path}")

    # Step 6: Plot 10 s raw EEG traces for N2, N3, and N4 on a shared +/-100 uV scale
    if sample_epochs:
        t = np.linspace(0, epoch_sec, epoch_len)
        fig, axes = plt.subplots(
            len(sample_epochs), 1, figsize=(12, 6), sharex=True, sharey=True
        )
        if len(sample_epochs) == 1:
            axes = [axes]

        for ax, (name, seg) in zip(axes, sample_epochs.items()):
            ax.plot(t, seg, color=colors[name], linewidth=0.85)
            if name == "Stage 2 (N2)" and best_n2_sp is not None:
                sp_col = FAST_COLOR if best_n2_sp.freq_hz >= REF_CUTOFF_HZ else SLOW_COLOR
                dur_s = best_n2_sp.rel_end_s - best_n2_sp.rel_start_s
                ax.axvspan(
                    best_n2_sp.rel_start_s,
                    best_n2_sp.rel_end_s,
                    color=sp_col,
                    alpha=0.22,
                    label=f"YASA Spindle ({dur_s:.2f} s, {best_n2_sp.freq_hz:.1f} Hz)",
                )
                ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
            ax.set_ylim(-100, 100)
            ax.set_title(f"Clean 10s Raw Trace — {name}", fontweight="bold")
            ax.set_ylabel(r"Amplitude ($\mu V$)")
            ax.grid(True, alpha=0.3)

        axes[-1].set_xlabel("Time (seconds)")
        fig.tight_layout()
        traces_out_path = PSD_FIG_DIR / "traces_stage_comparison.png"
        traces_out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(traces_out_path, dpi=150)
        print(f"Saved {traces_out_path}")

    if "--show" in sys.argv:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
