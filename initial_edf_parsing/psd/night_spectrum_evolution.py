"""
Full-Night EEG Spectral Evolution & YASA Slow-Wave / Spindle Relationship
=========================================================================
Computes 30-second epoch Welch PSDs across the Lights-Off -> Lights-On sleep window
for `BB0008_SP3.edf` (C3, 256 Hz) and saves `outputs/figures/night_evolution/night_spectrum_evolution.png`:
1. Hypnogram (Wake, REM, N1, N2, N3, N4).
2. Full-night spectrogram (0.5–20 Hz, dB scale), interpolating only short (<=2 epoch)
   artifact gaps and masking extended Wake/movement blocks in neutral dark gray.
3. YASA Slow Waves (0.3–1.5 Hz, events/min) vs. YASA Sleep Spindles (spindles/min).
4. Sleep Spindle Event Raster (11–16 Hz) with marginal frequency histogram.
"""

from pathlib import Path
import sys
import matplotlib

if __name__ == "__main__" and "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

from initial_edf_parsing.core.paths import NIGHT_EVOL_FIG_DIR, SLOW_WAVES_CSV_DIR
from initial_edf_parsing.core.reading_working import (
    get_sleep_window_sec,
    interpolate_short_gaps,
    load_recording,
    plot_hypnogram_step,
    rolling_nanmean,
)
from initial_edf_parsing.core.datasets import load_slow_wave_df
from initial_edf_parsing.core.spindle_beatmap import plot_spindle_raster
from initial_edf_parsing.psd.export_slow_waves_csv import export_slow_waves_for_recording
from initial_edf_parsing.spindles.export_spindles_csv import export_spindles_for_recording
from initial_edf_parsing.spindles.spindles import load_yasa_spindles_csv


def compute_night_spectrogram(
    edf_name: str,
    channel: str = "C3",
    epoch_sec: int = 30,
    welch_sec: int = 4,
    max_interp_gap_epochs: int = 2,
) -> dict:
    """Computes clean 30 s epoch Welch PSDs across Lights-Off -> Lights-On.

    Args:
        edf_name: EDF filename inside `Guildford/`.
        channel: EEG channel label (default `'C3'`).
        epoch_sec: Epoch length in seconds (default 30 s).
        welch_sec: Sub-window length in seconds for Welch PSD (default 4 s -> 0.25 Hz bins).
        max_interp_gap_epochs: Max consecutive artifact-corrupted epochs to linearly interpolate.

    Returns:
        Dict with keys `'stem'`, `'fs'`, `'off_s'`, `'on_s'`, `'n_epochs'`, `'freqs'` (Hz),
        `'t_hours'`, `'hyp_epochs'`, `'Sxx_interp'` (uV^2/Hz, shape `(n_epochs, n_freqs)`),
        `'valid_spec'`, and `'interp_valid'`.
    """
    # Step 1: Load 256 Hz EEG channel (uV), hypnogram, and channel-specific artifact flags
    signal, fs, hypnogram, artefacts, art_idx = load_recording(edf_name, channel)
    art_mask = artefacts[:, art_idx] != 0

    # Step 2: Trim signal, hypnogram, and artifact mask to [Lights-Off, Lights-On] sleep window
    stem = Path(edf_name).stem
    off_s, on_s = get_sleep_window_sec(stem)
    first_sample = max(0, int(round(off_s * fs)))
    last_sample = min(len(signal), int(round(on_s * fs)))

    signal = signal[first_sample:last_sample]
    hypnogram = hypnogram[first_sample:last_sample]
    art_mask = art_mask[first_sample:last_sample]

    epoch_len = fs * epoch_sec
    n_epochs = len(signal) // epoch_len
    nperseg = fs * welch_sec
    step = nperseg // 2  # 50% overlap between 4 s sub-windows
    freqs = np.fft.rfftfreq(nperseg, 1.0 / fs)

    Sxx_spec = np.full((n_epochs, len(freqs)), np.nan, dtype=np.float64)
    hyp_epochs = hypnogram[: n_epochs * epoch_len : epoch_len]

    # Step 3: Within each 30 s epoch, average Welch PSDs across only artifact-free 4 s sub-windows
    for ep in range(n_epochs):
        s = ep * epoch_len
        e = s + epoch_len
        sub_psds = []
        for sub_s in range(s, e - nperseg + 1, step):
            sub_e = sub_s + nperseg
            if np.any(art_mask[sub_s:sub_e]):
                continue
            _, p_sub = welch(
                signal[sub_s:sub_e],
                fs=fs,
                window="hann",
                nperseg=nperseg,
                noverlap=0,
                scaling="density",
            )
            sub_psds.append(p_sub)
        if sub_psds:
            Sxx_spec[ep] = np.mean(sub_psds, axis=0)

    # Step 4: Interpolate only brief <= 2-epoch (<= 60 s) gaps; leave extended artifact blocks as NaN
    valid_spec = ~np.isnan(Sxx_spec[:, 0])
    Sxx_interp = interpolate_short_gaps(Sxx_spec, valid_spec, max_gap=max_interp_gap_epochs)
    interp_valid = ~np.isnan(Sxx_interp[:, 0])

    return {
        "stem": stem,
        "fs": fs,
        "off_s": off_s,
        "on_s": on_s,
        "n_epochs": n_epochs,
        "freqs": freqs,
        "t_hours": np.arange(n_epochs, dtype=np.float64) * epoch_sec / 3600.0,
        "hyp_epochs": hyp_epochs,
        "Sxx_interp": Sxx_interp,
        "valid_spec": valid_spec,
        "interp_valid": interp_valid,
    }


def main() -> None:
    """Computes full-night spectrogram, loads CSV slow waves/spindles, and renders 4-row figure."""
    # Step 1: Compute full-night 30 s Welch spectrogram for BB0008_SP3 (C3)
    edf_name = "BB0008_SP3.edf"
    channel = "C3"
    epoch_sec = 30
    max_interp_gap_epochs = 2

    print(f"Computing spectrogram for {edf_name} ({channel})...")
    spec = compute_night_spectrogram(
        edf_name,
        channel=channel,
        epoch_sec=epoch_sec,
        max_interp_gap_epochs=max_interp_gap_epochs,
    )
    fs = spec["fs"]
    off_s, on_s = spec["off_s"], spec["on_s"]
    n_epochs = spec["n_epochs"]
    freqs = spec["freqs"]
    t_hours = spec["t_hours"]
    hyp_epochs = spec["hyp_epochs"]
    Sxx_short_interp = spec["Sxx_interp"]
    valid_spec = spec["valid_spec"]
    interp_valid = spec["interp_valid"]

    if not np.any(valid_spec):
        raise RuntimeError("No clean 4s sub-windows found in the sleep window.")

    n_short_filled = int(np.sum(interp_valid) - np.sum(valid_spec))
    n_masked_long = int(np.sum(~interp_valid))
    print(
        f"Sleep window ({off_s:.0f}-{on_s:.0f}s): {int(np.sum(valid_spec))}/{n_epochs} epochs "
        f"with clean sub-windows, {n_short_filled} short-gap epochs interpolated, "
        f"{n_masked_long} extended artifact epochs masked."
    )

    # Step 2: Load pre-exported YASA slow waves (0.3-1.5 Hz) and compute 2.5-min smoothed rate (/min)
    print("Loading YASA slow waves and sleep spindles from CSV...")
    export_slow_waves_for_recording(edf_name, channel=channel, overwrite=False)
    sw_df = load_slow_wave_df(SLOW_WAVES_CSV_DIR / f"{spec['stem']}.csv", off_s, on_s)
    sw_counts = np.zeros(n_epochs, dtype=np.float64)
    if not sw_df.empty:
        sw_ep = np.floor(sw_df["mid_rel_s"].to_numpy(float) / epoch_sec).astype(int)
        sw_ep = sw_ep[(sw_ep >= 0) & (sw_ep < n_epochs)]
        np.add.at(sw_counts, sw_ep, 1.0)
    # Convert 30 s epoch counts to events/min (* 2) and smooth over 5 epochs (2.5 min)
    slow_wave_smooth = rolling_nanmean(sw_counts * (60.0 / epoch_sec), win=5)

    # Step 3: Load pre-exported YASA spindles (11-16 Hz) and compute 2.5-min smoothed rate (/min)
    export_spindles_for_recording(edf_name, channel=channel, overwrite=False)
    yasa_spindles = load_yasa_spindles_csv(edf_name, fs, allowed_stages={"N2", "N3", "N4"})

    spindle_counts = np.zeros(n_epochs, dtype=np.float64)
    sp_t_list: list[float] = []
    sp_f_list: list[float] = []
    for sp in yasa_spindles:
        mid_s = 0.5 * (sp["start"] + sp["end"]) / fs
        if off_s <= mid_s <= on_s:
            ep_idx = int(np.floor((mid_s - off_s) / epoch_sec))
            if 0 <= ep_idx < n_epochs:
                spindle_counts[ep_idx] += 1.0
            sp_t_list.append((mid_s - off_s) / 3600.0)
            sp_f_list.append(float(sp["freq"]))

    sp_t_hours = np.asarray(sp_t_list, dtype=np.float64)
    sp_freqs = np.asarray(sp_f_list, dtype=np.float64)
    spindle_rate_smooth = rolling_nanmean(spindle_counts * (60.0 / epoch_sec), win=5)
    print(
        f"Loaded {int(np.sum(sw_counts))} YASA slow waves and "
        f"{int(np.sum(spindle_counts))} YASA spindles in sleep window (N2-N4)."
    )

    mid_hour = float(t_hours[n_epochs // 2])

    # Step 4: Build 4-row figure (Hypnogram, dB Spectrogram, SW vs Spindle Rate, Spindle Raster)
    fig = plt.figure(figsize=(14, 10.8))
    gs = fig.add_gridspec(4, 1, height_ratios=[0.85, 1.70, 1.30, 1.45], hspace=0.34)

    # Row 1: Hypnogram
    ax_hyp = fig.add_subplot(gs[0])
    plot_hypnogram_step(ax_hyp, t_hours, hyp_epochs, xlim=(0.0, float(t_hours[-1])), mid_x=mid_hour)
    ax_hyp.set_title(
        f"{edf_name} ({channel}) — Full-Night Spectral Evolution (Lights-Off to Lights-On)",
        fontsize=12,
        fontweight="bold",
    )
    ax_hyp.tick_params(labelbottom=False)

    # Row 2: Clean Spectrogram (0.5-20 Hz, dB; extended artifact blocks masked dark gray)
    ax_spec = fig.add_subplot(gs[1], sharex=ax_hyp)
    spec_mask = (freqs >= 0.5) & (freqs <= 20.0)
    spec_freqs = freqs[spec_mask]
    Sxx_db = np.full((n_epochs, int(np.sum(spec_mask))), np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        Sxx_db[interp_valid] = 10.0 * np.log10(
            np.maximum(Sxx_short_interp[interp_valid][:, spec_mask], 1e-12)
        )

    vmin, vmax = np.nanpercentile(Sxx_db, [5, 98])
    cmap = plt.get_cmap("turbo").copy()
    cmap.set_bad("#1e1e24")

    pcm = ax_spec.pcolormesh(
        t_hours,
        spec_freqs,
        np.ma.masked_invalid(Sxx_db.T),
        shading="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    ax_spec.axhline(11.0, color="white", linestyle=":", linewidth=1.0, alpha=0.85)
    ax_spec.axhline(16.0, color="white", linestyle=":", linewidth=1.0, alpha=0.85)
    ax_spec.axvline(mid_hour, color="white", linestyle="--", linewidth=1.1, alpha=0.85)
    ax_spec.set_ylabel("Frequency (Hz)")
    ax_spec.set_title(
        f"Full-Night Spectrogram (0.5–20 Hz, Sigma 11–16 Hz dotted | dark gray = extended artifact >{max_interp_gap_epochs * epoch_sec}s)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_spec.tick_params(labelbottom=False)
    cax = ax_spec.inset_axes([1.01, 0.0, 0.014, 1.0])
    cbar = fig.colorbar(pcm, cax=cax)
    cbar.set_label(r"PSD (dB $\mu V^2 / Hz$)", fontsize=8.5)

    # Row 3: YASA Slow Waves (0.3-1.5 Hz, /min) vs. YASA Spindle Rate (/min)
    ax_sw = fig.add_subplot(gs[2], sharex=ax_hyp)
    ax_sp = ax_sw.twinx()

    l1 = ax_sw.plot(
        t_hours,
        slow_wave_smooth,
        color="#1f77b4",
        linewidth=1.6,
        label=f"YASA Slow Waves (/min, n={int(np.sum(sw_counts))}, 2.5m avg)",
    )
    l2 = ax_sp.plot(
        t_hours,
        spindle_rate_smooth,
        color="#ff7f0e",
        linewidth=1.6,
        label=f"YASA Spindles (/min, n={int(np.sum(spindle_counts))}, 2.5m avg)",
    )
    ax_sw.axvline(mid_hour, color="#555555", linestyle="--", linewidth=1.1, alpha=0.8)
    ax_sw.set_ylabel("Slow-Wave Rate (events / min)", color="#1f77b4")
    ax_sp.set_ylabel("Spindle Rate (spindles / min)", color="#ff7f0e")
    ax_sw.tick_params(axis="y", colors="#1f77b4")
    ax_sp.tick_params(axis="y", colors="#ff7f0e")
    ax_sw.tick_params(labelbottom=False)
    ax_sw.set_title(
        "YASA Slow Waves (0.3–1.5 Hz) vs. YASA Sleep Spindles (11–16 Hz, 2.5-min avg)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_sw.grid(True, linestyle="--", alpha=0.3)
    lines = l1 + l2
    ax_sw.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=8.5, ncol=2)

    # Row 4: Sleep Spindle Event Raster (11-16 Hz)
    ax_beat = fig.add_subplot(gs[3], sharex=ax_hyp)
    ax_beat_hist = ax_beat.inset_axes([1.01, 0.0, 0.065, 1.0])
    sp_stats = plot_spindle_raster(
        ax_beat,
        sp_t_hours,
        sp_freqs,
        t_max_h=float(t_hours[-1]),
        hist_ax=ax_beat_hist,
        show_ref_label=True,
    )
    ax_beat.axvline(mid_hour, color="#555555", linestyle="--", linewidth=1.1, alpha=0.8)
    ax_beat.set_ylabel("Spindle Freq (Hz)")
    ax_beat.set_xlabel("Time from Lights-Off (hours)")
    ax_beat.set_title(
        f"YASA (11–16 Hz) Sleep Spindle Event Raster — {sp_stats['total']} spindles "
        f"(slow <13 Hz: {sp_stats['slow']} [{sp_stats['slow_pct']:.1f}%] · "
        f"fast ≥13 Hz: {sp_stats['fast']} [{sp_stats['fast_pct']:.1f}%])",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_beat_hist.set_xlabel("Count", fontsize=8.0)
    ax_beat_hist.tick_params(axis="x", labelsize=7.5)

    out_path = NIGHT_EVOL_FIG_DIR / "night_spectrum_evolution.png"
    fig.subplots_adjust(left=0.07, right=0.92, top=0.95, bottom=0.06)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"Saved figure to {out_path}")

    if "--show" in sys.argv:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
