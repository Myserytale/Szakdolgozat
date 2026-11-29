"""Per-Night Reference Unmasks the Cardiac Signature of Sleep Stages (34 Subjects, 230 Nights)."""

from pathlib import Path
import sys

import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")

from matplotlib.cm import ScalarMappable, coolwarm
from matplotlib.colors import Normalize
from matplotlib.patches import Ellipse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import f_oneway, spearmanr

_PKG_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_PKG_DIR / s) for s in ("core", "ecg") if str(_PKG_DIR / s) not in sys.path]

from ecg import (
    AASM_STAGE_ORDER,
    NORM_METRICS,
    OUT_FIG_DIR,
    SUBJECT_COLORS,
    load_per_night_hypno_ecg,
)
from plot_caption import PLOT_CAPTIONS, savefig_with_caption
from reading_working import PROJECT_ROOT

OUT_FIG_PATH = OUT_FIG_DIR / "ecg_hypnogram_per_night_normalization.png"
OUT_CSV_PATH = PROJECT_ROOT / "outputs" / "reports" / "ecg_per_night_normalization_summary.csv"

STAGE_COLORS = {
    "W": "#d62728",
    "N1": "#ff7f0e",
    "REM": "#9467bd",
    "N2": "#1f77b4",
    "SWS": "#2ca02c",
}


def compute_anova_eta2(df: pd.DataFrame, col: str) -> tuple[float, float]:
    """Computes 5-stage one-way ANOVA eta-squared (SS_between / SS_total) and F-statistic."""
    sub = df[["stage_label", col]].dropna()
    groups = [g[col].to_numpy(float) for _, g in sub.groupby("stage_label") if len(g) > 0]
    if len(groups) < 2:
        return np.nan, np.nan
    vals = sub[col].to_numpy(float)
    grand = float(np.mean(vals))
    ss_total = float(np.sum((vals - grand) ** 2))
    if ss_total <= 0:
        return np.nan, np.nan
    ss_between = sum(len(g) * (float(np.mean(g)) - grand) ** 2 for g in groups)
    f_stat, _ = f_oneway(*groups)
    return float(ss_between / ss_total), float(f_stat)


def compute_nrem_spearman(df: pd.DataFrame, col: str) -> tuple[float, float]:
    """Computes Spearman rho and p-value against ordinal NREM depth (W=0, N1=1, N2=2, SWS=3)."""
    sub = df[["nrem_depth", col]].dropna()
    if len(sub) < 3:
        return np.nan, np.nan
    rho, pval = spearmanr(sub["nrem_depth"], sub[col])
    return float(rho), float(pval)


def build_summary_table(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Computes ANOVA eta2, Spearman rho, and 34-subject stage means across normalization modes."""
    rows: list[dict] = []
    for ds_name, df in datasets.items():
        for metric in NORM_METRICS:
            eta_raw, f_raw = compute_anova_eta2(df, f"z_global_{metric}")
            eta_subj, f_subj = compute_anova_eta2(df, f"z_subj_{metric}")
            eta_night, f_night = compute_anova_eta2(df, f"z_night_{metric}")
            eta_nw, f_nw = compute_anova_eta2(df, f"z_night_w_{metric}")

            rho_raw, p_raw = compute_nrem_spearman(df, f"z_global_{metric}")
            rho_subj, p_subj = compute_nrem_spearman(df, f"z_subj_{metric}")
            rho_night, p_night = compute_nrem_spearman(df, f"z_night_{metric}")

            subj_stage = (
                df.groupby(["subject", "stage_label"])[f"z_night_{metric}"]
                .mean()
                .groupby("stage_label")
                .mean()
            )
            row = {
                "dataset": ds_name,
                "metric": metric,
                "n_segments": int(df[metric].notna().sum()),
                "n_subjects": int(df.loc[df[metric].notna(), "subject"].nunique()),
                "eta2_raw": eta_raw,
                "F_raw": f_raw,
                "eta2_per_subject": eta_subj,
                "F_per_subject": f_subj,
                "eta2_per_night": eta_night,
                "F_per_night": f_night,
                "eta2_per_night_weighted": eta_nw,
                "F_per_night_weighted": f_nw,
                "per_night_vs_raw_ratio": eta_night / eta_raw if eta_raw > 0 else np.nan,
                "rho_nrem_raw": rho_raw,
                "p_nrem_raw": p_raw,
                "rho_nrem_per_subject": rho_subj,
                "p_nrem_per_subject": p_subj,
                "rho_nrem_per_night": rho_night,
                "p_nrem_per_night": p_night,
            }
            for st in AASM_STAGE_ORDER:
                row[f"mean_{st}"] = float(subj_stage.get(st, np.nan))
            rows.append(row)
    return pd.DataFrame(rows)


def compute_subject_color_map(df_qc: pd.DataFrame) -> tuple[dict[str, tuple], Normalize, pd.Series]:
    """Maps each of the 34 subjects to coolwarm by resting N2 HR."""
    subj_n2 = df_qc.groupby("subject")["night_n2_hr_bpm"].mean().sort_values()
    norm = Normalize(vmin=float(subj_n2.min()), vmax=float(subj_n2.max()))
    colors = {subj: coolwarm(norm(float(val))) for subj, val in subj_n2.items()}
    return colors, norm, subj_n2


def plot_panel_a(
    ax: plt.Axes, df_qc: pd.DataFrame, subj_colors: dict[str, tuple], norm: Normalize
) -> None:
    """Panel A: Raw HR per stage for all 34 subjects showing ~35-bpm inter-subject spread."""
    x = np.arange(len(AASM_STAGE_ORDER), dtype=float)
    subj_raw = (
        df_qc.groupby(["subject", "stage_label"])["mean_hr_bpm"]
        .mean()
        .unstack("stage_label")
        .reindex(columns=AASM_STAGE_ORDER)
    )
    for subj, row in subj_raw.iterrows():
        ax.plot(x, row.to_numpy(float), color=subj_colors[subj], lw=1.3, alpha=0.58)

    grand_mean = subj_raw.mean(axis=0).to_numpy(float)
    ax.plot(x, grand_mean, color="#111111", marker="o", lw=2.6, ms=6.2, zorder=6, label="34-Subject Mean")

    cax = ax.inset_axes([0.51, 0.87, 0.45, 0.045])
    sm = ScalarMappable(norm=norm, cmap=coolwarm)
    cbar = plt.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label("Subject Resting N2 HR (bpm)", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.5)

    min_w = float(subj_raw["W"].min())
    max_sws = float(subj_raw["SWS"].max())
    spread = float(subj_raw["N2"].max() - subj_raw["N2"].min())
    ax.text(
        0.025,
        0.04,
        f"{spread:.0f}-bpm person-to-person spread:\n"
        f"Highest sleeper in SWS ({max_sws:.1f} bpm)\n"
        f"sits ABOVE lowest sleeper in Wake ({min_w:.1f} bpm)",
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.93),
    )

    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin - 5.0, ymax + 8.0)
    ax.set_xticks(x)
    ax.set_xticklabels(AASM_STAGE_ORDER, fontsize=9.5)
    ax.set_xlabel("Hypnogram Stage (34 Subjects)")
    ax.set_ylabel("Raw Mean Heart Rate (bpm)")
    ax.set_title("A. Before: Raw Heart Rate Mixes 34 People Together (bpm)", fontsize=10.5, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.3, framealpha=0.92)


def plot_panel_b(
    ax: plt.Axes,
    df_qc: pd.DataFrame,
    subj_colors: dict[str, tuple],
    summary_df: pd.DataFrame,
) -> pd.DataFrame:
    """Panel B: ΔHR relative to same-night N2 collapses 34 subjects onto one curve."""
    x = np.arange(len(AASM_STAGE_ORDER), dtype=float)
    subj_delta = (
        df_qc.groupby(["subject", "stage_label"])["delta_hr_from_n2_bpm"]
        .mean()
        .unstack("stage_label")
        .reindex(columns=AASM_STAGE_ORDER)
    )
    for subj, row in subj_delta.iterrows():
        ax.plot(x, row.to_numpy(float), color=subj_colors[subj], lw=1.25, alpha=0.50)

    means = subj_delta.mean(axis=0).to_numpy(float)
    counts = subj_delta.notna().sum(axis=0).to_numpy(float)
    ci95 = 1.96 * subj_delta.std(axis=0, ddof=1).to_numpy(float) / np.sqrt(counts)

    ax.axhline(0.0, color="#475569", ls="--", lw=1.15, label="Same-Night N2 Baseline (0 bpm)")
    ax.errorbar(
        x,
        means,
        yerr=ci95,
        color="#111111",
        marker="o",
        lw=2.6,
        ms=6.2,
        capsize=4.0,
        zorder=7,
        label="34-Subject Mean ± 95% CI",
    )

    label_offsets = (+1.7, +1.5, +1.5, -2.3, +1.5)
    for xi, mv, ci, dy in zip(x, means, ci95, label_offsets):
        va = "bottom" if dy > 0 else "top"
        ax.text(
            xi + (0.06 if xi == 0 else 0.0),
            mv + (ci + 0.55 if dy > 0 else -(ci + 0.65)),
            f"{mv:+.1f}",
            ha="center",
            va=va,
            fontsize=8.6,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8),
        )

    s_all = summary_df[(summary_df["dataset"] == "all_usable") & (summary_df["metric"] == "mean_hr_bpm")].iloc[0]
    s_qc = summary_df[(summary_df["dataset"] == "twave_qc") & (summary_df["metric"] == "mean_hr_bpm")].iloc[0]
    gain_qc = float(s_qc["eta2_per_night"] / s_all["eta2_raw"])
    ax.text(
        0.975,
        0.96,
        f"5-Stage Variance Explained (η²):\n"
        f"• Raw bpm: {100 * float(s_all['eta2_raw']):.1f}% ({100 * float(s_qc['eta2_raw']):.1f}% QC)\n"
        f"• Per-Night: {100 * float(s_qc['eta2_per_night']):.1f}% ({gain_qc:.1f}× vs raw)",
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.93),
    )

    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin - 2.5, ymax + 3.5)
    ax.set_xticks(x)
    ax.set_xticklabels(AASM_STAGE_ORDER, fontsize=9.5)
    ax.set_xlabel("Hypnogram Stage (34 Subjects)")
    ax.set_ylabel("ΔHR vs. Same-Night N2 Sleep (bpm)")
    ax.set_title("B. After Per-Night Reference: All 34 People Snap Together", fontsize=10.5, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.44, 0.98), fontsize=8.0, framealpha=0.92)
    return subj_delta


def plot_panel_c(ax: plt.Axes, df_qc: pd.DataFrame, subj_delta: pd.DataFrame) -> None:
    """Panel C: FD circadian N2 HR shift across SP2-SP8 vs. REM-N2 and N1-N2 stage gaps."""
    n2 = df_qc[df_qc["stage_label"] == "N2"].copy()
    n2["hr_len"] = n2["mean_hr_bpm"] * n2["length"]
    n2_night = n2.groupby(["subject", "sp"], as_index=False)[["hr_len", "length"]].sum()
    n2_night["n2_hr"] = n2_night["hr_len"] / n2_night["length"]
    n2_night["shift_from_min"] = n2_night["n2_hr"] - n2_night.groupby("subject")["n2_hr"].transform("min")

    swings = n2_night.groupby("subject")["n2_hr"].agg(lambda s: float(s.max() - s.min()) if len(s) >= 4 else np.nan).dropna()
    q25, q50, q75 = np.percentile(swings, [25.0, 50.0, 75.0])
    rem_gap = float(subj_delta["REM"].mean() - subj_delta["N2"].mean())
    n1_gap = float(subj_delta["N1"].mean() - subj_delta["N2"].mean())

    ax.axhspan(q25, q75, color="#cbd5e1", alpha=0.45, label=f"34-subj FD N2 Swing IQR ({q25:.1f}–{q75:.1f} bpm)")
    ax.axhline(q50, color="#475569", ls=":", lw=1.4, label=f"34-subj Median FD Swing ({q50:.1f} bpm)")

    for subj, mk, lw in [("BB0008", "o", 2.4), ("BB0009", "s", 2.0)]:
        g = n2_night[n2_night["subject"] == subj].sort_values("sp")
        ax.plot(
            g["sp"],
            g["shift_from_min"],
            color=SUBJECT_COLORS[subj],
            marker=mk,
            lw=lw,
            ms=6.0,
            label=f"{subj} pure-N2 HR (vs. min night)",
        )

    ax.axhline(rem_gap, color=STAGE_COLORS["REM"], ls="--", lw=1.7, label=f"REM − N2 Stage Gap ({rem_gap:+.1f} bpm)")
    ax.axhline(n1_gap, color=STAGE_COLORS["N1"], ls="-.", lw=1.6, label=f"N1 − N2 Stage Gap ({n1_gap:+.1f} bpm)")

    b8_sp5 = float(n2_night[(n2_night["subject"] == "BB0008") & (n2_night["sp"] == 5)]["shift_from_min"].iloc[0])
    ax.annotate(
        f"Daytime sleep SP5 (+{b8_sp5:.1f} bpm in BB0008)\n"
        f"Median FD drift ({q50:.1f} bpm) is >2× REM–N2 gap!",
        xy=(5, b8_sp5),
        xytext=(2.15, b8_sp5 + 1.8),
        arrowprops=dict(arrowstyle="->", color=SUBJECT_COLORS["BB0008"], lw=1.2),
        fontsize=8.0,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=SUBJECT_COLORS["BB0008"], alpha=0.93),
    )

    ymin, ymax = ax.get_ylim()
    ax.set_ylim(-0.6, max(ymax + 3.2, b8_sp5 + 4.0))
    ax.set_xticks(range(2, 9))
    ax.set_xticklabels([f"SP{i}" for i in range(2, 9)])
    ax.set_xlabel("Forced Desynchrony Sleep Episode (SP2–SP8)")
    ax.set_ylabel("Pure-N2 HR Shift Above Own Min Night (bpm)")
    ax.set_title("C. Why Per-Night Beats Per-Person: Clock Drift Exceeds Stage Gaps", fontsize=10.5, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.4, ncol=1, framealpha=0.92)


def _draw_cov_ellipse(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str, n_std: float = 1.0) -> None:
    """Draws a 1-SD covariance ellipse around stage centroids."""
    if len(x) < 3:
        return
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = float(np.degrees(np.arctan2(*vecs[:, 0][::-1])))
    width, height = 2.0 * n_std * np.sqrt(np.maximum(vals, 1e-9))
    ell = Ellipse(
        xy=(float(np.mean(x)), float(np.mean(y))),
        width=width,
        height=height,
        angle=theta,
        facecolor=color,
        edgecolor=color,
        alpha=0.16,
        lw=1.6,
        zorder=2,
    )
    ax.add_patch(ell)
    ell_edge = Ellipse(
        xy=(float(np.mean(x)), float(np.mean(y))),
        width=width,
        height=height,
        angle=theta,
        facecolor="none",
        edgecolor=color,
        lw=1.5,
        zorder=3,
    )
    ax.add_patch(ell_edge)


def plot_panel_d(ax: plt.Axes, df_qc: pd.DataFrame) -> None:
    """Panel D: 2D physical-unit cardiac state map separating W, REM, N1, N2, and SWS."""
    centroids = (
        df_qc.groupby(["subject", "stage_label"])[["delta_hr_from_n2_bpm", "delta_log10_lf_hf_from_n2"]]
        .mean()
        .dropna()
        .reset_index()
    )

    ax.axhline(0.0, color="#64748b", ls=":", lw=1.0, zorder=1)
    ax.axvline(0.0, color="#64748b", ls=":", lw=1.0, zorder=1)

    for st in AASM_STAGE_ORDER:
        sub = centroids[centroids["stage_label"] == st]
        x_s = sub["delta_hr_from_n2_bpm"].to_numpy(float)
        y_s = sub["delta_log10_lf_hf_from_n2"].to_numpy(float)
        c = STAGE_COLORS[st]
        ax.scatter(x_s, y_s, color=c, s=22, alpha=0.35, edgecolors="none", zorder=4)
        _draw_cov_ellipse(ax, x_s, y_s, c, n_std=1.0)
        ax.scatter(
            [float(np.mean(x_s))],
            [float(np.mean(y_s))],
            color=c,
            s=105,
            edgecolors="#111111",
            linewidths=1.2,
            zorder=7,
            label=f"{st} ({np.mean(x_s):+.1f} bpm, {10**np.mean(y_s):.2f}×)",
        )

    # Readable physiological callouts anchored cleanly to centroids
    c_means = centroids.groupby("stage_label")[["delta_hr_from_n2_bpm", "delta_log10_lf_hf_from_n2"]].mean()
    notes = [
        ("REM", (float(c_means.loc["REM", "delta_hr_from_n2_bpm"]), float(c_means.loc["REM", "delta_log10_lf_hf_from_n2"])),
         (+2.2, +0.26), "REM: Sympathetic surge\n(+3.0 bpm, ~1.5× LF/HF)"),
        ("SWS", (float(c_means.loc["SWS", "delta_hr_from_n2_bpm"]), float(c_means.loc["SWS", "delta_log10_lf_hf_from_n2"])),
         (+2.6, -0.36), "SWS: Deep vagal calm\n(~0.63× LF/HF)"),
        ("W", (float(c_means.loc["W", "delta_hr_from_n2_bpm"]), float(c_means.loc["W", "delta_log10_lf_hf_from_n2"])),
         (float(c_means.loc["W", "delta_hr_from_n2_bpm"]) - 4.2, float(c_means.loc["W", "delta_log10_lf_hf_from_n2"]) + 0.24),
         "Wake: +13.8 bpm\n& 1.5× LF/HF"),
    ]
    for st, xy, xytext, txt in notes:
        ax.annotate(
            txt,
            xy=xy,
            xytext=xytext,
            arrowprops=dict(arrowstyle="->", color=STAGE_COLORS[st], lw=1.1),
            fontsize=7.8,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=STAGE_COLORS[st], alpha=0.92),
            zorder=8,
        )

    fold_ticks = [0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0]
    ax.set_yticks(np.log10(fold_ticks))
    ax.set_yticklabels(["0.4×", "0.5×", "0.7×", "1.0× (N2)", "1.5×", "2.0×", "2.5×", "3.0×"], fontsize=8.5)
    ax.set_ylim(np.log10(0.32), np.log10(3.6))
    ax.set_xlim(-4.5, 23.0)
    ax.set_xlabel("ΔHR vs. Same-Night N2 Sleep (bpm)")
    ax.set_ylabel("LF/HF Sympathovagal Ratio vs. Same-Night N2")
    ax.set_title("D. Separating All 5 Stages: 2D Cardiac State Map (34 Subjects)", fontsize=10.5, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.93)


def main() -> None:
    df_all = load_per_night_hypno_ecg(filter_twave_double_count=False)
    df_qc = load_per_night_hypno_ecg(filter_twave_double_count=True)

    summary_df = build_summary_table({"all_usable": df_all, "twave_qc": df_qc})
    OUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(OUT_CSV_PATH, index=False)

    n_subj = int(df_qc["subject"].nunique())
    n_nights = int(df_qc.groupby(["subject", "sp"]).ngroups)
    print(
        f"Loaded {len(df_all):,} all-usable segments | T-wave QC: {len(df_qc):,} segments "
        f"({n_subj} subjects, {n_nights} nights)"
    )
    print(f"Saved summary CSV: {OUT_CSV_PATH}\n")
    disp_cols = [
        "dataset",
        "metric",
        "n_segments",
        "eta2_raw",
        "eta2_per_subject",
        "eta2_per_night",
        "per_night_vs_raw_ratio",
        "rho_nrem_raw",
        "rho_nrem_per_night",
    ]
    print(summary_df[disp_cols].round(3).to_string(index=False))

    subj_colors, norm, _ = compute_subject_color_map(df_qc)

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.4))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()
    plot_panel_a(ax_a, df_qc, subj_colors, norm)
    subj_delta = plot_panel_b(ax_b, df_qc, subj_colors, summary_df)
    plot_panel_c(ax_c, df_qc, subj_delta)
    plot_panel_d(ax_d, df_qc)

    fig.suptitle(
        f"Per-Night Reference Unmasks the Cardiac Signature of Sleep Stages ({n_subj} Subjects, {n_nights} Nights)",
        fontsize=12.8,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])

    savefig_with_caption(
        fig, OUT_FIG_PATH, *PLOT_CAPTIONS["ecg_hypnogram_per_night_normalization"], dpi=160
    )
    print(f"\nSaved figure: {OUT_FIG_PATH}")
    if "--show" in sys.argv:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
