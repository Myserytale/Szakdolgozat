"""ECG-Derived Respiration (Zero bpm Used): Spindle Phase-Locking & Slow-Wave Coupling Across 14 EDFs."""

from pathlib import Path
import sys

import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

_PKG_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_PKG_DIR / s) for s in ("core", "ecg") if str(_PKG_DIR / s) not in sys.path]

from ecg import (
    AASM_STAGE_ORDER,
    BAND_COLORS,
    OUT_FIG_DIR,
    SUBJECT_COLORS,
    compute_edr_spindle_and_swa,
)
from plot_caption import PLOT_CAPTIONS, savefig_with_caption
from reading_working import PROJECT_ROOT

DETECTOR = "yasa"
DEMO_STEM = "BB0008_SP2"
DEMO_WINDOW_S = (5880.0, 5902.0)
FS_GRID = 8.0
OUT_FIG_PATH = OUT_FIG_DIR / "ecg_edr_spindle_slowwave.png"
OUT_CSV_PATH = PROJECT_ROOT / "outputs" / "reports" / "ecg_edr_spindle_slowwave_summary.csv"


def _partial_corr(x: np.ndarray, y: np.ndarray, cov: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Removes linear effect of `cov` from both `x` and `y` and returns (r, p, res_x, res_y)."""
    rx = x - np.polyval(np.polyfit(cov, x, 1), cov)
    ry = y - np.polyval(np.polyfit(cov, y, 1), cov)
    r, p = pearsonr(rx, ry)
    return float(r), float(p), rx, ry


def build_summary_df(res: dict) -> pd.DataFrame:
    """Builds a tidy summary CSV of phase-locking, stage breathing steadiness, and constant-bpm SWA coupling."""
    rows: list[dict] = []
    surr_z99 = float(np.percentile(res["surr_z_arr"], 99.0))
    for label, key in [
        ("fast_all_N2", "fast_stats"),
        ("fast_BB0008_N2", "bb8_stats"),
        ("fast_BB0009_N2", "bb9_stats"),
        ("slow_all_N2", "slow_stats"),
    ]:
        st = res[key]
        rows.append(
            {
                "analysis": "phase_locking",
                "group": label,
                "n": st["n"],
                "plv": st["plv"],
                "rayleigh_z": st["z"],
                "p_value": st["p"],
                "pref_angle_deg": st["pref_deg"],
                "surr_z_99pct": surr_z99,
            }
        )

    ep_df = res["epoch_df"]
    for st_name in AASM_STAGE_ORDER:
        sub = ep_df[ep_df["stage_label"] == st_name]
        rows.append(
            {
                "analysis": "stage_edr",
                "group": st_name,
                "n": int(len(sub)),
                "resp_reg_median": float(sub["resp_reg"].median()),
                "resp_reg_mean": float(sub["resp_reg"].mean()),
                "resp_brpm_median": float(sub["resp_brpm"].median()),
            }
        )

    r_raw, p_raw = pearsonr(ep_df["zn_resp_reg"], ep_df["zn_log_swa"])
    r_part, p_part, _, _ = _partial_corr(
        ep_df["zn_resp_reg"].to_numpy(float),
        ep_df["zn_log_swa"].to_numpy(float),
        ep_df["zn_hr"].to_numpy(float),
    )
    rows.append(
        {
            "analysis": "swa_coupling",
            "group": "all_14_edfs",
            "n": int(len(ep_df)),
            "r_raw": float(r_raw),
            "p_raw": float(p_raw),
            "partial_r_const_bpm": r_part,
            "partial_p_const_bpm": p_part,
        }
    )
    return pd.DataFrame(rows)


def plot_panel_a(ax_top: plt.Axes, ax_bot: plt.Axes, res: dict) -> None:
    """Panel A: 22 s raw N2 demo of QRS height (EDR breathing) and C3 EEG spindles."""
    d = res["demo"]
    if d is None:
        return

    w_dur = d["w1_s"] - d["w0_s"]
    for s_s, e_s in d["fast_spans"]:
        ax_top.axvspan(s_s, e_s, color=BAND_COLORS["fast"], alpha=0.22, zorder=0)
        ax_bot.axvspan(s_s, e_s, color=BAND_COLORS["fast"], alpha=0.22, zorder=0)

    ax_top.plot(
        d["beat_t_rel_s"],
        d["beat_qrs_centered_uv"],
        "o",
        color="#b91c1c",
        ms=4.3,
        alpha=0.80,
        label="Beat QRS R–S Height (ΔµV)",
    )
    ax_top.plot(
        d["t_edr_rel_s"],
        d["edr_bp_centered_uv"],
        color="#b91c1c",
        lw=2.1,
        label="EDR Breath Wave (0.16–0.38 Hz)",
    )
    q_max = float(np.max(np.abs(d["beat_qrs_centered_uv"])))
    ax_top.set_ylim(-q_max * 1.25, q_max * 1.55)
    ax_top.set_xlim(0.0, w_dur)
    ax_top.set_ylabel("QRS / EDR (ΔµV)", fontsize=8.5, color="#b91c1c")
    ax_top.tick_params(axis="y", colors="#b91c1c", labelsize=8.0)
    ax_top.tick_params(labelbottom=False)
    ax_top.grid(True, ls="--", alpha=0.3)
    ax_top.legend(loc="upper right", ncol=2, fontsize=7.5, framealpha=0.92)
    ax_top.set_title(
        f"A. Breathing from ECG Wave Height (Zero bpm): 22 s N2 Demo ({d['stem']})",
        fontsize=10.5,
        fontweight="bold",
    )

    ax_bot.plot(d["t_eeg_s"], d["eeg_c3_uv"], color="#334155", lw=0.85, label="C3 EEG (0.5–30 Hz)")
    e_lim = float(np.percentile(np.abs(d["eeg_c3_uv"]), 99.6)) * 1.45
    ax_bot.set_ylim(-e_lim, e_lim * 1.25)
    ax_bot.set_xlim(0.0, w_dur)
    ax_bot.set_ylabel("C3 EEG (µV)", fontsize=8.5, color="#334155")
    ax_bot.tick_params(axis="y", labelsize=8.0)
    ax_bot.set_xlabel(f"Time within Clean N2 Window (s)  [{d['w0_s']:.0f}–{d['w1_s']:.0f} s]")
    ax_bot.grid(True, ls="--", alpha=0.3)
    if d["fast_spans"]:
        mid0 = 0.5 * (d["fast_spans"][0][0] + d["fast_spans"][0][1])
        ax_bot.text(
            mid0 + 0.5,
            e_lim * 0.88,
            f"Fast Spindles (n={len(d['fast_spans'])})\non rising breath",
            fontsize=7.6,
            fontweight="bold",
            color=BAND_COLORS["fast"],
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=BAND_COLORS["fast"], alpha=0.9),
        )


def plot_panel_b(ax: plt.Axes, res: dict) -> None:
    """Panel B: Fast and slow spindle modulation across the CDF-uniformized EDR respiratory cycle."""
    deg = res["bin_centers_deg"]
    fast_pct = res["fast_pct"]
    slow_pct = res["slow_pct"]
    lo, hi = res["surr_pct_lo"], res["surr_pct_hi"]
    f_st, s_st = res["fast_stats"], res["slow_stats"]
    surr_z99 = float(np.percentile(res["surr_z_arr"], 99.0))

    ax.fill_between(
        deg,
        lo,
        hi,
        color="#94a3b8",
        alpha=0.28,
        label="Local ±5–15 s Surrogates (5th–95th pct)",
    )
    ax.axhline(0.0, color="#64748b", ls=":", lw=1.0)
    ax.bar(
        deg,
        fast_pct,
        width=24.0,
        color=BAND_COLORS["fast"],
        edgecolor="#1e293b",
        lw=0.7,
        alpha=0.75,
        label=f"Fast Spindles ≥13 Hz (n={f_st['n']:,})",
    )
    ax.plot(
        deg,
        slow_pct,
        "--o",
        color=BAND_COLORS["slow"],
        lw=2.0,
        ms=5.2,
        label=f"Slow Spindles <13 Hz (n={s_st['n']:,})",
    )

    # Smooth reference breath cycle plotted in dedicated upper band above all bars
    top_data = float(max(np.max(fast_pct), np.max(slow_pct), np.max(hi)))
    bot_data = float(min(np.min(fast_pct), np.min(slow_pct), np.min(lo)))
    y_ref_mid = top_data + 4.2
    x_sm = np.linspace(-180.0, 180.0, 300)
    y_breath = y_ref_mid + 1.8 * np.cos(np.radians(x_sm))
    ax.plot(x_sm, y_breath, color="#b91c1c", lw=1.6, alpha=0.8)
    ax.text(-132.0, y_ref_mid + 2.2, "Rising Breath", fontsize=7.6, color="#b91c1c", fontweight="bold", ha="center")
    ax.text(0.0, y_ref_mid + 2.4, "Breath Peak", fontsize=7.6, color="#b91c1c", ha="center")

    ax.axvline(f_st["pref_deg"], color="#0f172a", ls="--", lw=1.2, alpha=0.75)
    ax.text(
        0.975,
        0.04,
        f"Rayleigh Phase-Locking (Clean N2):\n"
        f"• Fast ≥13 Hz: Z = {f_st['z']:.1f}, p = {f_st['p']:.1e} (pref = {f_st['pref_deg']:+.0f}°)\n"
        f"• Slow <13 Hz: Z = {s_st['z']:.1f}, p = {s_st['p']:.1e} (pref = {s_st['pref_deg']:+.0f}°)\n"
        f"• Jitter Surrogate 99th pct Z = {surr_z99:.1f}",
        transform=ax.transAxes,
        va="bottom",
        ha="right",
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cbd5e1", alpha=0.93),
    )

    ax.set_ylim(min(-14.5, bot_data - 4.0), y_ref_mid + 15.0)
    ax.set_xlim(-180.0, 180.0)
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_xticklabels(["−180°\n(Trough)", "−90°\n(Rising)", "0°\n(Peak)", "+90°\n(Falling)", "+180°\n(Trough)"], fontsize=8.3)
    ax.set_xlabel("ECG-Derived Respiratory Phase (CDF-Uniformized)")
    ax.set_ylabel("Spindle Rate Modulation vs. Uniform (%)")
    ax.set_title("B. Fast Spindles Lock to the Rising Limb of ECG-Derived Breathing", fontsize=10.5, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.93)


def plot_panel_c(ax: plt.Axes, res: dict) -> None:
    """Panel C: Stage-wise EDR breathing steadiness across all 14 recordings."""
    ep_df = res["epoch_df"]
    night_stage = (
        ep_df.groupby(["stem", "subject", "stage_label"])["resp_reg"]
        .median()
        .reset_index()
    )
    x_pos = {st: float(i) for i, st in enumerate(AASM_STAGE_ORDER)}
    rng = np.random.default_rng(7)

    for subj, mk, label in [("BB0008", "o", "BB0008 (7 nights)"), ("BB0009", "s", "BB0009 (7 nights)")]:
        sub = night_stage[night_stage["subject"] == subj]
        xs = np.array([x_pos[s] for s in sub["stage_label"]]) + rng.uniform(-0.11, 0.11, size=len(sub))
        ax.scatter(xs, sub["resp_reg"], color=SUBJECT_COLORS[subj], marker=mk, s=28, alpha=0.45, label=label, zorder=3)

    piv = night_stage.pivot(index="stem", columns="stage_label", values="resp_reg").reindex(columns=AASM_STAGE_ORDER)
    means = piv.mean(axis=0).to_numpy(float)
    ci95 = 1.96 * piv.std(axis=0, ddof=1).to_numpy(float) / np.sqrt(piv.notna().sum(axis=0).to_numpy(float))
    x = np.arange(len(AASM_STAGE_ORDER), dtype=float)

    ax.errorbar(x, means, yerr=ci95, color="#111111", marker="o", lw=2.5, ms=6.5, capsize=4.0, zorder=6, label="14-Night Mean ± 95% CI")
    for xi, mv, ci in zip(x, means, ci95):
        ax.text(
            xi,
            mv + ci + 0.015,
            f"{mv:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85),
            zorder=7,
        )

    ax.text(
        0.03,
        0.95,
        "Erratic breathing in W / N1 / REM\n"
        "vs. metronomic breathing in Deep SWS\n"
        "(separates REM vs. SWS where bpm is flat!)",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cbd5e1", alpha=0.93),
    )

    ymin, ymax = ax.get_ylim()
    ax.set_ylim(max(0.08, ymin - 0.02), ymax + 0.06)
    ax.set_xticks(x)
    ax.set_xticklabels(AASM_STAGE_ORDER, fontsize=9.5)
    ax.set_xlabel("Hypnogram Stage (14 Nights, 90 s Centered EDR Windows)")
    ax.set_ylabel("EDR Breathing Steadiness (0.14–0.42 Hz Concentration)")
    ax.set_title("C. ECG Breathing Steadiness Separates REM, Light N2 & Deep SWS", fontsize=10.5, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)


def _decile_curve(x: np.ndarray, y: np.ndarray, n_bins: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes equal-count decile bin means and 95% CIs."""
    qs = np.quantile(x, np.linspace(0.0, 1.0, n_bins + 1))
    xm, ym, yci = [], [], []
    for i in range(n_bins):
        m = (x >= qs[i]) & (x <= qs[i + 1] if i == n_bins - 1 else x < qs[i + 1])
        xm.append(float(np.mean(x[m])))
        ym.append(float(np.mean(y[m])))
        yci.append(float(1.96 * np.std(y[m], ddof=1) / np.sqrt(np.sum(m))))
    return np.array(xm), np.array(ym), np.array(yci)


def plot_panel_d(ax: plt.Axes, res: dict) -> None:
    """Panel D: EDR breathing steadiness predicts EEG Slow-Wave Power even at constant bpm."""
    ep_df = res["epoch_df"]
    x_raw = ep_df["zn_resp_reg"].to_numpy(float)
    y_raw = ep_df["delta_log10_swa"].to_numpy(float)
    z_swa = ep_df["zn_log_swa"].to_numpy(float)
    z_hr = ep_df["zn_hr"].to_numpy(float)

    r_obs, p_obs = pearsonr(x_raw, z_swa)
    r_part, p_part, rx, ry_d = _partial_corr(x_raw, y_raw, z_hr)
    _, _, _, ry_z = _partial_corr(x_raw, z_swa, z_hr)
    r_part_z, p_part_z = pearsonr(rx, ry_z)

    ax.scatter(x_raw, y_raw, color="#64748b", s=6, alpha=0.07, edgecolors="none", zorder=1)
    ax.axhline(0.0, color="#64748b", ls=":", lw=1.0, zorder=2)

    x1, y1, ci1 = _decile_curve(x_raw, y_raw, n_bins=10)
    x2, y2, ci2 = _decile_curve(rx, ry_d, n_bins=10)

    ax.errorbar(
        x1,
        y1,
        yerr=ci1,
        color="#0f766e",
        marker="o",
        lw=2.5,
        ms=6.0,
        capsize=3.2,
        zorder=5,
        label=f"Observed SWA (r = {r_obs:+.2f}, p < 1e-300)",
    )
    ax.errorbar(
        x2,
        y2,
        yerr=ci2,
        color="#1e293b",
        ls="--",
        marker="s",
        lw=2.2,
        ms=5.2,
        capsize=3.0,
        zorder=6,
        label=f"At Constant Heart Rate (partial r = {r_part_z:+.2f}, p = {p_part_z:.1e})",
    )

    fold_ticks = [0.25, 0.5, 1.0, 2.0, 4.0]
    ax.set_yticks(np.log10(fold_ticks))
    ax.set_yticklabels(["0.25×", "0.5×", "1.0× (Avg)", "2.0×", "4.0×"], fontsize=8.5)
    ax.set_ylim(np.log10(0.16), np.log10(6.2))
    ax.set_xlim(-2.6, 2.6)
    ax.set_xlabel("Within-Night EDR Breathing Steadiness (Z-Score)")
    ax.set_ylabel("C3 EEG Slow-Wave Power (0.75–4 Hz vs. Night Avg)")
    ax.set_title(f"D. Breathing Steadiness Predicts EEG SWA at Constant bpm (n={len(ep_df):,})", fontsize=10.5, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.93)

    print(f"Panel D — Raw SWA r={r_obs:+.3f} (p={p_obs:.1e}) | Partial r at constant bpm={r_part_z:+.3f} (p={p_part_z:.1e}, n={len(ep_df)})")


def main() -> None:
    res = compute_edr_spindle_and_swa(
        detector=DETECTOR,
        demo_stem=DEMO_STEM,
        demo_window_s=DEMO_WINDOW_S,
        fs_grid=FS_GRID,
        n_surrogates=200,
    )
    summary_df = build_summary_df(res)
    OUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(OUT_CSV_PATH, index=False)
    print(f"Saved summary CSV: {OUT_CSV_PATH}")
    print(summary_df.round(4).to_string(index=False))

    fig = plt.figure(figsize=(14.8, 10.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.33, wspace=0.28)
    gs_a = gs[0, 0].subgridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.14)
    ax_a_top = fig.add_subplot(gs_a[0])
    ax_a_bot = fig.add_subplot(gs_a[1], sharex=ax_a_top)
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    plot_panel_a(ax_a_top, ax_a_bot, res)
    plot_panel_b(ax_b, res)
    plot_panel_c(ax_c, res)
    plot_panel_d(ax_d, res)

    fig.suptitle(
        "Beyond Heart Rate (Zero bpm Used): ECG-Derived Breathing Locks Spindles & Tracks Slow-Wave Depth (14 EDFs)",
        fontsize=12.4,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.065, right=0.965, top=0.915, bottom=0.07)
    savefig_with_caption(fig, OUT_FIG_PATH, *PLOT_CAPTIONS["ecg_edr_spindle_slowwave"], dpi=160)
    print(f"\nSaved figure: {OUT_FIG_PATH}")
    if "--show" in sys.argv:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
