"""
Excess Infra Power (EIP) of all spindles on C3, NREM2
=====================================================
Same binary Welch PSD + permutation method as `fsa.py` (see `infraslow.py`), plus:
  - Automatic peak infraslow oscillation (ISO) frequency & period in 5–50 mHz
  - Integrated positive EIP (0–35 mHz)
  - Longest clean N2 binary spindle train with 10 s Gaussian-smoothed spindle rate (/min)

Inputs:
    `BB0008_SP2.edf` (256 Hz C3 EEG in uV) + `.hypart` + pre-exported YASA spindle CSV.
Outputs:
    `outputs/figures/infraslow/excess_infra_power.png`.
"""

import sys
import matplotlib

if __name__ == "__main__" and "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal.windows import gaussian

from initial_edf_parsing.core.paths import INFRASLOW_FIG_DIR
from initial_edf_parsing.core.reading_working import load_recording
from initial_edf_parsing.infraslow.infraslow import compute_eip, integrated_eip
from initial_edf_parsing.spindles.export_spindles_csv import export_spindles_for_recording
from initial_edf_parsing.spindles.spindles import load_yasa_spindles_csv


def main() -> None:
    """Computes C3 N2 Excess Infra Power and renders the 3-panel summary figure."""
    # Step 1: Settings — 4 Hz binary spindle signal on C3 in BB0008_SP2
    edf_name = "BB0008_SP2.edf"
    channel = "C3"
    fs_down = 4  # rate of the binary spindle signal (Hz)

    # Step 2: Load recording annotations & pre-exported clean N2 YASA spindles (uV / Hz)
    signal, fs, hypnogram, artefacts, art_idx = load_recording(edf_name, channel)
    # Clean N2 mask: stage == 2 and artifact flag == 0
    is_n2 = (hypnogram == 2) & (artefacts[:, art_idx] == 0)

    export_spindles_for_recording(edf_name, channel=channel, overwrite=False)
    spindles = load_yasa_spindles_csv(edf_name, fs, allowed_stages={"N2"})
    print(f"{len(spindles)} clean N2 YASA spindles loaded from CSV ({channel})")

    # Step 3: Compute Excess Infra Power: EIP(f) = PSD_orig(f) / PSD_perm(f) - 1
    res = compute_eip(spindles, is_n2, fs, fs_down=fs_down)
    f, eip = res["f"], res["eip"]
    segments = res["segments"]
    print(f"Analysed {len(segments)} segments ({sum(map(len, segments)) / fs_down / 60:.1f} min)")

    # Locate peak ISO frequency in the 5-50 mHz band and integrate positive EIP (0-35 mHz)
    f_mhz = f * 1000
    iso = (f_mhz >= 5) & (f_mhz <= 50)
    peak_f = float(f_mhz[iso][np.argmax(eip[iso])])
    peak_val = float(eip[iso].max())
    int_eip = integrated_eip(f, eip)

    print(
        f"Peak ISO: {peak_f:.2f} mHz (period {1000 / peak_f:.1f} s) | "
        f"peak EIP {peak_val:.3f} | integrated EIP {int_eip:.2f}"
    )

    # Step 4: Plot 2x2 GridSpec (top: 3-60 mHz PSD & EIP; bottom: full-width binary train + rate)
    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1])
    show = (f_mhz >= 3) & (f_mhz <= 60)

    # Panel A: PSD real vs. permutated
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.semilogy(f_mhz[show], res["psd_orig"][show], color="#1f77b4", linewidth=2.0, label="Original spindle train")
    ax1.semilogy(f_mhz[show], res["psd_perm"][show], color="#7f7f7f", linestyle="--", linewidth=1.8, label="Permutated surrogate")
    ax1.set_xlim(3, 60)
    ax1.set_title("PSD of binary spindle signal (3–60 mHz)", fontweight="bold")
    ax1.set_xlabel("Frequency (mHz)")
    ax1.set_ylabel(r"PSD ($\mathrm{units}^2 / \mathrm{Hz}$)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.3)
    ax1.legend(loc="upper right")

    # Panel B: EIP with peak
    ax2 = fig.add_subplot(gs[0, 1])
    integ = show & (f_mhz <= 35)
    ax2.plot(f_mhz[show], eip[show], color="#d62728", linewidth=2.0, label="EIP")
    ax2.axhline(0, color="black", linestyle=":", alpha=0.7)
    ax2.fill_between(
        f_mhz[integ],
        0,
        np.maximum(0, eip[integ]),
        color="orange",
        alpha=0.25,
        label=f"Integrated EIP (0–35 mHz: {int_eip:.1f})",
    )
    ax2.plot(peak_f, peak_val, marker="o", color="darkred", zorder=5)
    text_x = peak_f - 19.0 if peak_f > 32 else peak_f + 5.0
    text_y = peak_val * 0.88
    ax2.annotate(
        f"Peak ISO: {peak_f:.1f} mHz\n(period {1000 / peak_f:.1f} s)",
        xy=(peak_f, peak_val),
        xytext=(text_x, text_y),
        arrowprops=dict(arrowstyle="->", color="darkred"),
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="darkred", alpha=0.92),
    )
    ax2.set_xlim(3, 60)
    ax2.set_ylim(min(-0.55, float(eip[show].min()) * 1.15), max(0.68, float(eip[show].max()) * 1.32))
    ax2.set_title(f"Excess Infra Power — {channel} NREM2", fontweight="bold")
    ax2.set_xlabel("Frequency (mHz)")
    ax2.set_ylabel("Excess power (relative)")
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.legend(loc="lower right")

    # Panel C: longest clean N2 segment (capped at 500 s) + 10 s Gaussian-smoothed spindle rate
    ax3 = fig.add_subplot(gs[1, :])
    longest_seg = max(segments, key=len)
    seg = longest_seg[: 500 * fs_down]
    dur_s = int(round(len(seg) / fs_down))
    t = np.arange(len(seg)) / fs_down
    # Convolve binary spindle onsets with a normalized 60 s Gaussian kernel (SD = 10 s), then scale to /min
    kernel = gaussian(60 * fs_down, std=10 * fs_down)  # 10 s Gaussian smoothing
    onsets = np.diff(seg, prepend=0) > 0  # True at the first sample of each spindle
    rate = np.convolve(onsets, kernel / kernel.sum(), mode="same") * fs_down * 60  # spindles per minute

    ax3.fill_between(t, 0, seg, color="#1f77b4", alpha=0.35, step="mid", label="Spindle (1 = on)")
    ax3.set_xlim(0, dur_s)
    ax3.set_ylim(-0.1, 1.3)
    ax3.set_xlabel("Time in segment (s)")
    ax3.set_ylabel("Spindle state", color="#1f77b4")
    ax3_r = ax3.twinx()
    ax3_r.plot(t, rate, color="crimson", linewidth=2.0)
    ax3_r.set_ylabel("Spindle rate (/min)", color="crimson")
    ax3.set_title(f"{dur_s} s clean NREM2 spindle train with smoothed spindle rate", fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout()
    out_path = INFRASLOW_FIG_DIR / "excess_infra_power.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")
    if "--show" in sys.argv:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
