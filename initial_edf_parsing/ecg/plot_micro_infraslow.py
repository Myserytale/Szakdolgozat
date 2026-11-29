"""Brain-Heart Infraslow (~60 s) Synchronization & Parietal Sigma Coupling Across All 14 EDFs."""

from pathlib import Path
import sys

import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

_PKG_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_PKG_DIR / s) for s in ("core", "ecg") if str(_PKG_DIR / s) not in sys.path]

from ecg import BAND_COLORS, OUT_FIG_DIR, compute_micro_and_infraslow
from plot_caption import PLOT_CAPTIONS, savefig_with_caption

DETECTOR = "yasa"
TRACE_STEM = "BB0008_SP6"
TRACE_WINDOW_S = (22572.0, 22892.0)
FS_GRID = 4.0
EEG_CHANNEL = "P3"
OUT_PATH = OUT_FIG_DIR / "ecg_spindle_micro_and_infraslow.png"


def plot_panel_a(ax: plt.Axes, res: dict) -> None:
    """Panel A: Heart-rate Welch infraslow PSD in N2 vs. deep SWS (3.9-45 mHz)."""
    f_mhz = res["f_mhz"]
    psd_n2 = res["psd_hr_n2"]
    psd_sws = res["psd_hr_sws"]
    mask = (f_mhz >= 3.9) & (f_mhz <= 45.0)
    fm = f_mhz[mask]

    n2_m = psd_n2[:, mask].mean(axis=0)
    n2_sem = psd_n2[:, mask].std(axis=0, ddof=1) / np.sqrt(len(psd_n2))
    sw_m = psd_sws[:, mask].mean(axis=0)
    sw_sem = psd_sws[:, mask].std(axis=0, ddof=1) / np.sqrt(len(psd_sws))

    ax.axvspan(8.0, 35.0, color="#e2e8f0", alpha=0.45, zorder=0, label="Infraslow Band (8–35 mHz, 29–125 s)")
    ax.plot(fm, n2_m, color="#1f77b4", lw=2.3, label=f"Stage N2 ({len(psd_n2)} segs ≥ 256 s)")
    ax.fill_between(fm, n2_m - n2_sem, n2_m + n2_sem, color="#1f77b4", alpha=0.18)

    ax.plot(fm, sw_m, color="#2ca02c", ls="--", lw=2.2, label=f"Deep SWS N3/N4 ({len(psd_sws)} segs ≥ 256 s)")
    ax.fill_between(fm, sw_m - sw_sem, sw_m + sw_sem, color="#2ca02c", alpha=0.16)

    band_hz = (f_mhz >= 8.0) & (f_mhz <= 35.0)
    var_n2 = float(np.trapezoid(psd_n2[:, band_hz].mean(axis=0), f_mhz[band_hz] / 1000.0))
    var_sws = float(np.trapezoid(psd_sws[:, band_hz].mean(axis=0), f_mhz[band_hz] / 1000.0))
    ratio = var_n2 / var_sws if var_sws > 0 else np.nan

    for f_guide, p_lbl in [(10.0, "100 s"), (20.0, "50 s"), (33.3, "30 s")]:
        ax.axvline(f_guide, color="#64748b", ls=":", lw=1.0, alpha=0.75)
        ax.text(f_guide + 0.4, 3.0, p_lbl, fontsize=7.6, color="#475569", va="bottom", ha="left")

    ymax = float(np.max(n2_m + n2_sem))
    ax.set_ylim(0.0, ymax * 1.32)
    ax.set_xlim(3.5, 45.0)
    ax.text(
        0.97,
        0.54,
        f"8–35 mHz HR Variance:\n"
        f"• N2:  {var_n2:.2f} bpm²\n"
        f"• SWS: {var_sws:.2f} bpm²\n"
        f"• Ratio: {ratio:.2f}× stronger in N2\n"
        f"  (mirrors Lázár et al., 2019)",
        transform=ax.transAxes,
        va="center",
        ha="right",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.93),
    )

    ax.set_xlabel("Frequency (mHz)  [Period = 1000 / f (s)]")
    ax.set_ylabel("IHR Power Spectral Density (bpm²/Hz)")
    ax.set_title("A. Cardiac Infraslow Rhythm (~40–125 s): Strong in N2, Muted in Deep SWS", fontsize=10.5, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    print(f"Panel A — 8-35 mHz HR variance: N2={var_n2:.3f} bpm^2 vs SWS={var_sws:.3f} bpm^2 (ratio={ratio:.2f}x)")


def plot_panel_b(ax: plt.Axes, res: dict) -> None:
    """Panel B: Lagged cross-correlation of P3 sigma envelopes vs. infraslow HR (0.006-0.04 Hz)."""
    tau = res["tau_s"]
    xc_f, xc_s, xc_surr = res["xc_fast"], res["xc_slow"], res["xc_surr"]

    for arr, color, ls, lw, label in [
        (xc_f, BAND_COLORS["fast"], "-", 2.3, f"Fast Sigma 13–15.5 Hz, {res['eeg_channel']} ({len(xc_f)} N2 segs)"),
        (xc_s, BAND_COLORS["slow"], "-", 1.9, f"Slow Sigma 11–13 Hz, {res['eeg_channel']} ({len(xc_s)} N2 segs)"),
        (xc_surr, "#7f7f7f", "--", 1.5, "Time-Reversed HR Surrogate"),
    ]:
        m = np.nanmean(arr, axis=0)
        ci = 1.96 * np.nanstd(arr, axis=0, ddof=1) / np.sqrt(np.sum(np.isfinite(arr), axis=0))
        ax.plot(tau, m, color=color, ls=ls, lw=lw, label=label)
        ax.fill_between(tau, m - ci, m + ci, color=color, alpha=0.16)

    mf = np.nanmean(xc_f, axis=0)
    ms = np.nanmean(xc_s, axis=0)
    msurr = np.nanmean(xc_surr, axis=0)
    pk_i = int(np.nanargmax(mf))
    tr_i = int(np.nanargmin(mf[tau < 0]))
    pk_t, pk_v = float(tau[pk_i]), float(mf[pk_i])
    tr_t, tr_v = float(tau[tau < 0][tr_i]), float(mf[tau < 0][tr_i])

    ax.plot(pk_t, pk_v, "o", color=BAND_COLORS["fast"], ms=5.5, zorder=6)
    ax.annotate(
        f"Peak r = {pk_v:+.3f}\n@ τ = {pk_t:+.2f} s",
        xy=(pk_t, pk_v),
        xytext=(pk_t + 14.0, pk_v - 0.04),
        arrowprops=dict(arrowstyle="->", color=BAND_COLORS["fast"], lw=1.2),
        fontsize=8.0,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=BAND_COLORS["fast"], alpha=0.93),
    )

    ep_tr = res["ep_fast_train"]
    t_tr = res["t_rel_train"]
    m_ep = ep_tr.mean(axis=0)
    ep_pk_i = int(np.argmax(m_ep))
    ax.text(
        0.025,
        0.04,
        f"Train-Onset Fast Spindle Micro-Response\n"
        f"(RSA-filtered <0.12 Hz, n = {len(ep_tr):,}):\n"
        f"• Peak ΔHR = {m_ep[ep_pk_i]:+.2f} bpm @ {t_tr[ep_pk_i]:+.1f} s\n"
        f"• ~50 s side-trough: r = {tr_v:+.3f} @ {tr_t:+.1f} s",
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cbd5e1", alpha=0.93),
    )

    ax.axvline(0.0, color="#222222", ls=":", lw=1.15)
    ax.axhline(0.0, color="#64748b", lw=0.8, alpha=0.65)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(min(-0.22, ymin - 0.05), max(0.39, ymax + 0.08))
    ax.set_xlim(-60.0, 60.0)
    ax.set_xlabel("Lag τ (s)  [τ > 0: Infraslow HR follows EEG sigma power]")
    ax.set_ylabel("Cross-Correlation r(τ)  (Mean ± 95% CI)")
    ax.set_title(f"B. Brain–Heart Infraslow Synchronization: Parietal ({res['eeg_channel']}) Sigma vs. HR", fontsize=10.5, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    print(
        f"Panel B — Fast Sigma xcorr peak r={pk_v:+.3f} @ tau={pk_t:+.2f}s | "
        f"Slow Sigma peak r={np.nanmax(ms):+.3f} | Surrogate max |r|={np.nanmax(np.abs(msurr)):.3f} | "
        f"Train-onset dHR={m_ep[ep_pk_i]:+.3f} bpm @ {t_tr[ep_pk_i]:+.1f}s (n={len(ep_tr)})"
    )


def plot_panel_c(
    ax: plt.Axes, ax_hr: plt.Axes, ax_events: plt.Axes, res: dict
) -> None:
    """Panel C: Illustrative clean-N2 trace with matched infraslow filters and spindle event raster."""
    tr = res["trace"]
    if tr is None:
        return

    t_s = tr["t_s"]
    sigma = tr["sigma_infra_band"]
    hr = tr["ihr_infra_band"]
    sigma_z = (sigma - np.mean(sigma)) / np.std(sigma)
    hr_z = (hr - np.mean(hr)) / np.std(hr)
    n_fast = len(tr["fast_spans"])
    n_slow = len(tr["slow_spans"])

    ax.plot(
        t_s,
        sigma_z,
        color=BAND_COLORS["fast"],
        lw=2.0,
        label=f"{res['eeg_channel']} fast-sigma power",
    )
    ax.plot(
        t_s,
        hr_z,
        color="#b91c1c",
        lw=2.0,
        label="instantaneous HR",
    )
    ax.axhline(0.0, color="#64748b", ls=":", lw=0.8)
    ax.set_ylabel("Infraslow signal (z)")
    ax.tick_params(axis="x", labelbottom=False)
    ax.legend(loc="upper left", ncol=2, fontsize=8, framealpha=0.92)
    ax.set_title(
        f"C. Selected clean-N2 example: {tr['stem']} | "
        f"0.006–0.04 Hz band-pass Pearson r = {tr['r_trace']:+.2f}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(True, ls="--", alpha=0.25)

    ax_hr.plot(t_s, tr["ihr"], color="#64748b", lw=0.8, alpha=0.8)
    ax_hr.set_ylabel("IHR (bpm)")
    ax_hr.tick_params(axis="x", labelbottom=False)
    ax_hr.grid(True, ls="--", alpha=0.25)

    for s_s, e_s in tr["fast_spans"]:
        ax_events.hlines(0.72, s_s, e_s, color=BAND_COLORS["fast"], lw=3)
    for s_s, e_s in tr["slow_spans"]:
        ax_events.hlines(0.28, s_s, e_s, color=BAND_COLORS["slow"], lw=3)
    ax_events.set_ylim(0.0, 1.0)
    ax_events.set_yticks(
        [0.28, 0.72],
        [f"Slow (n={n_slow})", f"Fast (n={n_fast})"],
    )
    ax_events.set_ylabel("Detected spindles")
    event_labels = ax_events.get_yticklabels()
    event_labels[0].set_color(BAND_COLORS["slow"])
    event_labels[1].set_color(BAND_COLORS["fast"])
    ax_events.set_xlabel(
        f"Time in selected N2 interval (s)  "
        f"[EDF time {tr['t0_s']:.0f}–{tr['t1_s']:.0f} s]"
    )
    ax_events.grid(axis="x", ls="--", alpha=0.25)
    ax_events.set_xlim(0.0, float(t_s[-1]))
    ax.set_xlim(0.0, float(t_s[-1]))
    ax_hr.set_xlim(0.0, float(t_s[-1]))

    print(
        f"Panel C — Trace {tr['stem']} [{tr['t0_s']:.0f}-{tr['t1_s']:.0f}s]: "
        f"fast={n_fast}, slow={n_slow}, infraslow r={tr['r_trace']:+.3f}"
    )


def main() -> None:
    res = compute_micro_and_infraslow(
        detector=DETECTOR,
        trace_stem=TRACE_STEM,
        trace_window_s=TRACE_WINDOW_S,
        fs_grid=FS_GRID,
        eeg_channel=EEG_CHANNEL,
    )

    fig = plt.figure(figsize=(14.4, 10.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.35], hspace=0.38, wspace=0.23)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    trace_gs = gs[1, :].subgridspec(3, 1, height_ratios=[1.0, 0.72, 0.32], hspace=0.08)
    ax_c = fig.add_subplot(trace_gs[0, 0])
    ax_c_hr = fig.add_subplot(trace_gs[1, 0], sharex=ax_c)
    ax_c_events = fig.add_subplot(trace_gs[2, 0], sharex=ax_c)

    plot_panel_a(ax_a, res)
    plot_panel_b(ax_b, res)
    plot_panel_c(ax_c, ax_c_hr, ax_c_events, res)

    fig.suptitle(
        f"Cardiac & Parietal ({EEG_CHANNEL}) Sigma Infraslow (~60 s) Coupling Across N2 vs. SWS ({DETECTOR.upper()}, All 14 EDFs)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.095, right=0.93, top=0.905, bottom=0.075)
    savefig_with_caption(
        fig, OUT_PATH, *PLOT_CAPTIONS["ecg_spindle_micro_and_infraslow"], dpi=160
    )
    print(f"Saved {OUT_PATH}")
    if "--show" in sys.argv:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
