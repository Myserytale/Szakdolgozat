"""Slow ECG heart-rate phase coupling to N2 sleep spindles: ~50 s wave vs. 5–55 min wave.

Inputs
------
- `outputs/coupling_dataset/timeseries_1s.csv` (1 s uniform grid with `infraslow_phase_rad`
  from 0.01–0.04 Hz Hilbert phase, `ulf_phase_rad` from 0.3–3 mHz Hilbert phase,
  `hr_bpm`, `has_spindle`, and `sigma_power_uv2`).

Outputs
-------
- `outputs/figures/coupling/ecg_phase_spindle_coupling_main.png`: 3x2 figure comparing
  spindle rate (% change vs. N2 mean) and C3 sigma power (% change) across 12 30° phase slices
  of the ~50 s HR wave (Panel A) vs. the 5–55 min HR wave (Panel B), plus a 14-night
  per-subject proof strip (HR Peak half minus Low-HR half) with circular-shift surrogates.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from scipy.stats import wilcoxon

from initial_edf_parsing.core.constants import SUBJECT_COLORS
from initial_edf_parsing.core.paths import COUPLING_DATASET_DIR, COUPLING_FIG_DIR
from initial_edf_parsing.coupling.stats import label_n2_bouts

# Target sleep stage (N2), number of 30° phase slices, and circular-shift surrogate parameters
STAGE = 2
N_BINS = 12
N_SURROGATES = 200
SEED = 42


@dataclass(frozen=True)
class NightPhaseEffect:
    """Single-night difference between the HR-Peak half (|phase| < 90°) and Low-HR half."""

    subject_id: str
    recording_id: str
    peak_minus_low_pct: float
    p_surr: float


def load_n2_phase_table(csv_path: Path) -> pd.DataFrame:
    """Load 1 s coupling timeseries, keep N2 bouts, and compute bout- and night-centered ΔHR.

    Parameters
    ----------
    csv_path : Path
        Path to `timeseries_1s.csv`.

    Returns
    -------
    pd.DataFrame
        Clean N2 rows with `bout_id`, `dhr_bout` (HR minus bout mean, bpm), and
        `dhr_rec` (HR minus recording mean, bpm).
    """
    # Step 1: Read only the N2-coupling columns we need from the 1-second grid
    ts = pd.read_csv(
        csv_path,
        usecols=[
            "subject_id",
            "recording_id",
            "t_start_s",
            "stage_code",
            "has_spindle",
            "sigma_power_uv2",
            "hr_bpm",
            "infraslow_phase_rad",
            "ulf_phase_rad",
        ],
    )
    # Step 2: Keep only Stage N2 (code 2) and label each continuous N2 bout with a unique bout_id
    n2 = label_n2_bouts(ts, stage_code=STAGE)

    # Step 3: Subtract baseline HR so we measure relative heart-rate swings (Δ bpm):
    # - For the fast ~50 s wave, subtract each N2 bout's own average HR (`dhr_bout`)
    # - For the slow 5–55 min wave, subtract the whole night's N2 average HR (`dhr_rec`)
    n2["dhr_bout"] = n2["hr_bpm"] - n2.groupby("bout_id")["hr_bpm"].transform("mean")
    n2["dhr_rec"] = n2["hr_bpm"] - n2.groupby("recording_id")["hr_bpm"].transform("mean")

    return n2


def compute_band_phase_summary(
    n2: pd.DataFrame,
    phase_col: str,
    dhr_col: str,
    min_shift_s: int,
    n_bins: int = N_BINS,
    n_surrogates: int = N_SURROGATES,
    seed: int = SEED,
) -> dict[str, object]:
    """Bin N2 spindle rate, sigma power, and ΔHR by ECG-wave phase + 14-night proof stats.

    Parameters
    ----------
    n2 : pd.DataFrame
        N2 table from `load_n2_phase_table`.
    phase_col : str
        Phase column in radians `[-pi, pi]` (`"infraslow_phase_rad"` or `"ulf_phase_rad"`).
    dhr_col : str
        Centered HR column in bpm (`"dhr_bout"` or `"dhr_rec"`).
    min_shift_s : int
        Minimum circular shift (seconds) for surrogate null generation (60 s for ISO, 600 s for ULF).
    n_bins : int, optional
        Number of equal phase slices spanning `[-180°, +180°]` (default: 12 -> 30° per slice).
    n_surrogates : int, optional
        Number of circular-shift surrogates per recording (default: 200).
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    dict[str, object]
        12-element arrays across recordings (`deg`, `dhr_q25/med/q75`, `sp_q25/med/q75`, `sig_med`,
        `occ_med`, `null_q025/q975`) plus per-night proof fields (`night_effects`, `peak_low_med`,
        `peak_low_q25`, `peak_low_q75`, `wilcoxon_p`).
    """
    # Step 1: Divide the full heart-rate cycle [-180°, +180°] into 12 equal 30° slices
    # (0 rad = HR peak; -pi / +pi rad = HR trough / Low HR)
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    centers_deg = np.degrees((edges[:-1] + edges[1:]) / 2)
    rng = np.random.default_rng(seed)

    # Keep only 1-second N2 rows where phase, ΔHR, spindle flag, and sigma power are all valid
    valid = n2.dropna(subset=[phase_col, dhr_col, "has_spindle", "sigma_power_uv2"])
    dhr_rows, sp_rows, sig_rows, occ_rows, surr_rows = [], [], [], [], []
    night_effects: list[NightPhaseEffect] = []

    # Step 2: Compute phase-slice rates and circular-shift chance tests separately for each night
    for rec_id, rec_df in valid.groupby("recording_id", sort=True):
        subj_id = str(rec_df["subject_id"].iloc[0])
        phase_rad = rec_df[phase_col].to_numpy(dtype=float)

        # Map each 1-second phase value (radians) to its 30° slice index [0 .. 11]
        pbin = np.clip(np.digitize(phase_rad, edges) - 1, 0, n_bins - 1)
        has_sp = rec_df["has_spindle"].to_numpy(dtype=float)
        dhr = rec_df[dhr_col].to_numpy(dtype=float)
        sigma = rec_df["sigma_power_uv2"].to_numpy(dtype=float)

        # Night-wide N2 averages (used to express each slice as % above or below this night's mean)
        base_sp = float(has_sp.mean())
        base_sig = float(sigma.mean())
        total_seconds = float(len(rec_df))

        occ_pct = np.zeros(n_bins, dtype=float)
        dhr_bin = np.full(n_bins, np.nan, dtype=float)
        sp_rel_pct = np.full(n_bins, np.nan, dtype=float)
        sig_rel_pct = np.full(n_bins, np.nan, dtype=float)

        # Step 3: For each of the 12 phase slices, compute N2 occupancy, ΔHR, spindle rate %Δ, and sigma %Δ
        bin_masks = [pbin == bin_idx for bin_idx in range(n_bins)]
        for bin_idx, in_bin in enumerate(bin_masks):
            n_seconds = int(np.sum(in_bin))
            # % of this night's N2 time spent in this 30° phase slice
            occ_pct[bin_idx] = 100.0 * n_seconds / total_seconds
            if n_seconds == 0:
                continue

            # Mean ΔHR (bpm) in this slice
            dhr_bin[bin_idx] = float(np.mean(dhr[in_bin]))
            # Occupancy-normalized spindle rate = (spindle seconds in slice) / (total N2 seconds in slice)
            bin_spindle_rate = float(np.mean(has_sp[in_bin]))
            sp_rel_pct[bin_idx] = 100.0 * (bin_spindle_rate - base_sp) / base_sp
            # Average C3 sigma power (uV^2) in this slice, expressed as % change vs. night mean
            bin_sigma = float(np.mean(sigma[in_bin]))
            sig_rel_pct[bin_idx] = 100.0 * (bin_sigma - base_sig) / base_sig

        # Step 4: Compute single-number per-night effect: HR-Peak half (|phase| < 90°) minus Low-HR half
        # Positive = more spindles during high HR; Negative = more spindles during low HR
        in_peak_half = np.abs(phase_rad) < (np.pi / 2.0)
        in_low_half = ~in_peak_half
        obs_half_diff = (
            100.0 * (float(np.mean(has_sp[in_peak_half])) - float(np.mean(has_sp[in_low_half]))) / base_sp
        )

        # Step 5: Run 200 circular-shift surrogates to measure what happens by pure chance
        # We shift the spindle 0/1 train by at least `min_shift_s` seconds while keeping HR phase fixed
        n_len = len(has_sp)
        lo = max(1, min(min_shift_s, n_len // 4))
        hi = n_len - lo
        rec_null = np.full((n_surrogates, n_bins), np.nan, dtype=float)
        null_half_diffs = np.full(n_surrogates, np.nan, dtype=float)
        for k in range(n_surrogates):
            sh = int(rng.integers(lo, hi + 1))
            hs = np.roll(has_sp, sh)
            for bin_idx, in_bin in enumerate(bin_masks):
                if np.any(in_bin):
                    shifted_rate = float(np.mean(hs[in_bin]))
                    rec_null[k, bin_idx] = 100.0 * (shifted_rate - base_sp) / base_sp
            null_half_diffs[k] = (
                100.0 * (float(np.mean(hs[in_peak_half])) - float(np.mean(hs[in_low_half]))) / base_sp
            )

        # Two-sided empirical p-value: fraction of chance shifts with |Peak-Low| >= |observed|
        p_surr = float((1 + np.sum(np.abs(null_half_diffs) >= abs(obs_half_diff))) / (n_surrogates + 1))
        night_effects.append(
            NightPhaseEffect(
                subject_id=subj_id,
                recording_id=str(rec_id),
                peak_minus_low_pct=obs_half_diff,
                p_surr=p_surr,
            )
        )

        occ_rows.append(occ_pct)
        dhr_rows.append(dhr_bin)
        sp_rows.append(sp_rel_pct)
        sig_rows.append(sig_rel_pct)
        surr_rows.append(rec_null)

    # Step 6: Aggregate across all 14 nights (median, IQR, 95% chance band, and Wilcoxon signed-rank test)
    dhr_matrix = np.vstack(dhr_rows)
    sp_matrix = np.vstack(sp_rows)
    sig_matrix = np.vstack(sig_rows)
    occ_matrix = np.vstack(occ_rows)
    grp_null = np.nanmedian(np.stack(surr_rows, axis=0), axis=0)

    night_diffs = np.array([e.peak_minus_low_pct for e in night_effects], dtype=float)
    # Wilcoxon signed-rank test checks whether the 14 per-night Peak-minus-Low differences differ from 0
    wilcoxon_p = float(wilcoxon(night_diffs).pvalue) if len(night_diffs) >= 2 and np.any(night_diffs != 0) else np.nan

    return {
        "deg": centers_deg,
        "dhr_q25": np.nanpercentile(dhr_matrix, 25, axis=0),
        "dhr_med": np.nanmedian(dhr_matrix, axis=0),
        "dhr_q75": np.nanpercentile(dhr_matrix, 75, axis=0),
        "sp_q25": np.nanpercentile(sp_matrix, 25, axis=0),
        "sp_med": np.nanmedian(sp_matrix, axis=0),
        "sp_q75": np.nanpercentile(sp_matrix, 75, axis=0),
        "sig_med": np.nanmedian(sig_matrix, axis=0),
        "occ_med": np.nanmedian(occ_matrix, axis=0),
        "null_q025": np.nanpercentile(grp_null, 2.5, axis=0),
        "null_q975": np.nanpercentile(grp_null, 97.5, axis=0),
        "night_effects": night_effects,
        "peak_low_med": float(np.median(night_diffs)),
        "peak_low_q25": float(np.percentile(night_diffs, 25)),
        "peak_low_q75": float(np.percentile(night_diffs, 75)),
        "wilcoxon_p": wilcoxon_p,
    }


def _wrap_circular(deg: np.ndarray, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Append wrapped slice values at -195° and +195° so curves connect smoothly across ±180°."""
    x_ext = np.concatenate([[deg[-1] - 360.0], deg, [deg[0] + 360.0]])
    y_ext = np.concatenate([[arr[-1]], arr, [arr[0]]])
    return x_ext, y_ext


def _format_p(p_val: float) -> str:
    """Format p-values cleanly in plain English without scientific notation clutter."""
    if not np.isfinite(p_val):
        return "p = n/a"
    if p_val < 0.001:
        return f"p = {p_val:.4f}"
    return f"p = {p_val:.3f}"


def plot_slow_ecg_phase_figure1(
    iso: dict[str, object],
    ulf: dict[str, object],
    output_path: Path,
) -> Path:
    """Render 3x2 plain-English figure: HR wave + spindle response + 14-night proof strip.

    Parameters
    ----------
    iso : dict[str, object]
        Phase summary dict for the ~50 s (0.01–0.04 Hz) HR wave.
    ulf : dict[str, object]
        Phase summary dict for the 5–55 min (0.3–3 mHz) HR wave.
    output_path : Path
        Destination PNG file path.

    Returns
    -------
    Path
        Path to the saved PNG figure.
    """
    c_hr = "#334155"   # slate charcoal: heart-rate wave (bpm)
    c_sp = "#1f77b4"   # blue: spindle rate (% vs. N2 mean)
    c_sig = "#d95f02"  # orange: C3 sigma power (% vs. N2 mean)

    # Step 1: Set up 3-row x 2-column figure layout (Row 1: HR wave, Row 2: Spindle %, Row 3: 14-night proof)
    fig = plt.figure(figsize=(12.8, 8.6))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[2.95, 1.15], hspace=0.34)
    gs_top = gs_outer[0].subgridspec(2, 2, height_ratios=[0.85, 2.05], hspace=0.12, wspace=0.18)
    gs_bot = gs_outer[1].subgridspec(1, 2, wspace=0.18)

    ax_hr_l = fig.add_subplot(gs_top[0, 0])
    ax_hr_r = fig.add_subplot(gs_top[0, 1], sharey=ax_hr_l)
    ax_mod_l = fig.add_subplot(gs_top[1, 0], sharex=ax_hr_l)
    ax_mod_r = fig.add_subplot(gs_top[1, 1], sharex=ax_hr_r, sharey=ax_mod_l)
    ax_prf_l = fig.add_subplot(gs_bot[0, 0])
    ax_prf_r = fig.add_subplot(gs_bot[0, 1], sharey=ax_prf_l)

    cols = [
        (
            ax_hr_l,
            ax_mod_l,
            ax_prf_l,
            iso,
            "A. Fast ~50 s HR wave (0.01–0.04 Hz) — spindles rise at HR peak",
            False,
        ),
        (
            ax_hr_r,
            ax_mod_r,
            ax_prf_r,
            ulf,
            "B. Slow 5–55 min HR wave (0.3–3 mHz) — spindles dip at HR peak",
            True,
        ),
    ]

    for col_idx, (ax_hr, ax_mod, ax_prf, data, col_title, is_ulf) in enumerate(cols):
        deg = np.asarray(data["deg"], dtype=float)
        sp_med_arr = np.asarray(data["sp_med"], dtype=float)

        # Wrap endpoints across ±180° so lines and shaded ribbons join seamlessly at the edges
        x_w, dhr_lo = _wrap_circular(deg, np.asarray(data["dhr_q25"], dtype=float))
        _, dhr_med = _wrap_circular(deg, np.asarray(data["dhr_med"], dtype=float))
        _, dhr_hi = _wrap_circular(deg, np.asarray(data["dhr_q75"], dtype=float))
        _, sp_lo = _wrap_circular(deg, np.asarray(data["sp_q25"], dtype=float))
        _, sp_med = _wrap_circular(deg, sp_med_arr)
        _, sp_hi = _wrap_circular(deg, np.asarray(data["sp_q75"], dtype=float))
        _, sig_med = _wrap_circular(deg, np.asarray(data["sig_med"], dtype=float))
        _, null_lo = _wrap_circular(deg, np.asarray(data["null_q025"], dtype=float))
        _, null_hi = _wrap_circular(deg, np.asarray(data["null_q975"], dtype=float))

        # Step 2: Row 1 — Heart-rate wave reference (bpm) showing Low HR (-180°) vs. HR Peak (0°)
        ax_hr.axhline(0.0, color="0.65", linewidth=0.9, zorder=1)
        ax_hr.axvline(0.0, color="0.35", linestyle="--", linewidth=1.0, zorder=2)
        ax_hr.fill_between(x_w, dhr_lo, dhr_hi, color=c_hr, alpha=0.18, linewidth=0.0, zorder=2)
        ax_hr.plot(x_w, dhr_med, color=c_hr, linewidth=2.2, zorder=3)
        ax_hr.set_title(col_title, loc="left", fontsize=10.5, fontweight="bold", pad=8)
        ax_hr.grid(alpha=0.22)
        ax_hr.spines[["top", "right"]].set_visible(False)
        plt.setp(ax_hr.get_xticklabels(), visible=False)

        # Step 3: Row 2 — Spindle rate & C3 sigma power % change vs. 95% chance band
        ax_mod.axhline(0.0, color="0.45", linewidth=1.0, zorder=1)
        ax_mod.axvline(0.0, color="0.35", linestyle="--", linewidth=1.0, zorder=2)
        ax_mod.fill_between(x_w, null_lo, null_hi, color="0.82", alpha=0.58, linewidth=0.0, zorder=1)
        ax_mod.fill_between(x_w, sp_lo, sp_hi, color=c_sp, alpha=0.22, linewidth=0.0, zorder=3)
        ax_mod.plot(x_w, sp_med, color=c_sp, linewidth=2.5, zorder=4)
        ax_mod.scatter(
            deg, sp_med_arr, color=c_sp, edgecolors="white", linewidths=0.5, s=26, zorder=5
        )
        ax_mod.plot(x_w, sig_med, color=c_sig, linestyle="--", linewidth=1.65, zorder=5)

        if not is_ulf:
            # Direct plain-English callouts for the ~50 s HR peak (+16%) and Low-HR trough (-17%)
            ax_mod.annotate(
                f"Peak: {sp_med_arr[6]:+.0f}%",
                xy=(float(deg[6]), float(sp_med_arr[6])),
                xytext=(58.0, 23.0),
                fontsize=8.8,
                fontweight="bold",
                color="#0f4c81",
                arrowprops={"arrowstyle": "->", "color": "#0f4c81", "lw": 1.1},
                bbox={"facecolor": "white", "edgecolor": c_sp, "boxstyle": "round,pad=0.22", "alpha": 0.92},
                zorder=6,
            )
            ax_mod.annotate(
                f"Low HR: {sp_med_arr[0]:+.0f}%",
                xy=(float(deg[0]), float(sp_med_arr[0])),
                xytext=(-132.0, -30.5),
                fontsize=8.8,
                fontweight="bold",
                color="#0f4c81",
                arrowprops={"arrowstyle": "->", "color": "#0f4c81", "lw": 1.1},
                bbox={"facecolor": "white", "edgecolor": c_sp, "boxstyle": "round,pad=0.22", "alpha": 0.92},
                zorder=6,
            )
        else:
            # Highlight the slow-wave peak zone (-30°..+30°) where N2 spends less time
            occ_med = np.asarray(data["occ_med"], dtype=float)
            min_occ = float(np.min(occ_med[[5, 6]]))
            for ax in (ax_hr, ax_mod):
                ax.axvspan(-30.0, 30.0, color="#fde68a", alpha=0.32, zorder=0)
            ax_mod.text(
                0.0,
                26.5,
                f"Less N2 time here\n(~{min_occ:.0f}% per slice)",
                ha="center",
                va="top",
                fontsize=8.2,
                fontweight="bold",
                color="#92400e",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "#f59e0b",
                    "boxstyle": "round,pad=0.24",
                    "alpha": 0.92,
                },
                zorder=6,
            )
            ax_mod.annotate(
                f"Peak: {sp_med_arr[6]:+.0f}%",
                xy=(float(deg[6]), float(sp_med_arr[6])),
                xytext=(-108.0, -29.5),
                fontsize=8.8,
                fontweight="bold",
                color="#0f4c81",
                arrowprops={"arrowstyle": "->", "color": "#0f4c81", "lw": 1.1},
                bbox={"facecolor": "white", "edgecolor": c_sp, "boxstyle": "round,pad=0.22", "alpha": 0.92},
                zorder=6,
            )
            ax_mod.annotate(
                f"Low HR: {sp_med_arr[0]:+.0f}%",
                xy=(float(deg[0]), float(sp_med_arr[0])),
                xytext=(-126.0, 20.5),
                fontsize=8.8,
                fontweight="bold",
                color="#0f4c81",
                arrowprops={"arrowstyle": "->", "color": "#0f4c81", "lw": 1.1},
                bbox={"facecolor": "white", "edgecolor": c_sp, "boxstyle": "round,pad=0.22", "alpha": 0.92},
                zorder=6,
            )

        ax_mod.set_xlim(-180.0, 180.0)
        ax_mod.set_xticks(
            [-180.0, -90.0, 0.0, 90.0, 180.0],
            ["Low HR\n(-180°)", "Rising\n(-90°)", "HR Peak\n(0°)", "Falling\n(+90°)", "Low HR\n(+180°)"],
        )
        ax_mod.set_xlabel("Position in heart-rate wave")
        ax_mod.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%"))
        ax_mod.grid(alpha=0.22)
        ax_mod.spines[["top", "right"]].set_visible(False)

        if col_idx == 0:
            ax_hr.set_ylabel("Heart rate\n(Δ bpm)", color=c_hr, fontweight="bold")
            ax_mod.set_ylabel("Spindle rate vs.\nN2 average (%)", fontweight="bold")
        else:
            plt.setp(ax_hr.get_yticklabels(), visible=False)
            plt.setp(ax_mod.get_yticklabels(), visible=False)

        # Step 4: Row 3 — 14-night per-subject proof strip (HR-Peak half minus Low-HR half)
        effects: list[NightPhaseEffect] = list(data["night_effects"])  # type: ignore[arg-type]
        med_diff = float(data["peak_low_med"])
        q25_diff = float(data["peak_low_q25"])
        q75_diff = float(data["peak_low_q75"])
        w_p = float(data["wilcoxon_p"])

        ax_prf.axvline(0.0, color="0.35", linestyle="--", linewidth=1.1, zorder=1)
        ax_prf.axvspan(q25_diff, q75_diff, color=c_sp, alpha=0.14, zorder=1)
        ax_prf.axvline(med_diff, color="#0f172a", linewidth=2.2, zorder=4)

        # Plot each of the 14 nights on its participant row (BB0008 top, BB0009 bottom)
        subj_order = [("BB0008", 1.0, "o"), ("BB0009", 0.0, "s")]
        offsets = np.linspace(-0.22, 0.22, 7)
        subj_counts: dict[str, tuple[int, int]] = {}
        for subj, y_base, marker in subj_order:
            sub_eff = [e for e in effects if e.subject_id == subj]
            color = SUBJECT_COLORS[subj]
            for idx_n, eff in enumerate(sub_eff):
                y_val = y_base + float(offsets[idx_n % len(offsets)])
                is_sig = eff.p_surr < 0.05
                ax_prf.scatter(
                    eff.peak_minus_low_pct,
                    y_val,
                    marker=marker,
                    s=46,
                    facecolor=color if is_sig else "white",
                    edgecolor=color,
                    linewidths=1.4,
                    alpha=0.92,
                    zorder=5,
                )
            if not is_ulf:
                n_dir = sum(1 for e in sub_eff if e.peak_minus_low_pct > 0)
            else:
                n_dir = sum(1 for e in sub_eff if e.peak_minus_low_pct < 0)
            subj_counts[subj] = (n_dir, len(sub_eff))

        n_tot = len(effects)
        n_dir_all = sum(c[0] for c in subj_counts.values())
        n_surr_sig = sum(1 for e in effects if e.p_surr < 0.05)

        if not is_ulf:
            ax_prf.set_xlim(-22.0, 34.0)
            badge_x, badge_ha = 0.03, "left"
            dir_word = "higher at HR peak"
        else:
            ax_prf.set_xlim(-56.0, 44.0)
            badge_x, badge_ha = 0.97, "right"
            dir_word = "lower at HR peak"

        badge_text = (
            f"{n_dir_all}/{n_tot} nights {dir_word}\n"
            f"Median: {med_diff:+.1f}%  ({_format_p(w_p)})\n"
            f"BB0008: {subj_counts['BB0008'][0]}/{subj_counts['BB0008'][1]}  |  "
            f"BB0009: {subj_counts['BB0009'][0]}/{subj_counts['BB0009'][1]}\n"
            f"{n_surr_sig}/{n_tot} nights singly p < 0.05"
        )
        ax_prf.text(
            badge_x,
            0.50,
            badge_text,
            transform=ax_prf.transAxes,
            ha=badge_ha,
            va="center",
            fontsize=8.3,
            bbox={"facecolor": "white", "edgecolor": "#cbd5e1", "boxstyle": "round,pad=0.32", "alpha": 0.94},
            zorder=6,
        )

        ax_prf.set_ylim(-0.55, 1.55)
        ax_prf.set_yticks([0.0, 1.0])
        ax_prf.set_yticklabels(["BB0009\n(7 nights)", "BB0008\n(7 nights)"], fontsize=8.8)
        if col_idx == 1:
            plt.setp(ax_prf.get_yticklabels(), visible=False)
        ax_prf.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%"))
        ax_prf.set_xlabel("HR Peak half minus Low-HR half (% of N2 mean)")
        ax_prf.set_title("Per-night proof (1 dot = 1 night)", loc="left", fontsize=9.6, fontweight="bold", pad=6)
        ax_prf.grid(axis="x", alpha=0.22)
        ax_prf.spines[["top", "right"]].set_visible(False)

    ax_hr_l.set_ylim(-3.4, 2.5)
    ax_mod_l.set_ylim(-38.0, 30.0)

    fig.suptitle(
        "At ~50 s HR peaks, spindles rise (+16%); at slow 5–55 min HR peaks, they dip (−18%)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.945,
        "14 nights (2 subjects, clean N2)  |  Normalized for N2 time in each phase slice  |  Gray band = 95% chance range",
        ha="center",
        va="center",
        fontsize=9.0,
        color="0.32",
    )

    handles = [
        (
            Patch(facecolor=c_hr, alpha=0.22, edgecolor="none"),
            Line2D([0], [0], color=c_hr, linewidth=2.2),
        ),
        (
            Patch(facecolor=c_sp, alpha=0.24, edgecolor="none"),
            Line2D([0], [0], color=c_sp, linewidth=2.5),
        ),
        Line2D([0], [0], color=c_sig, linestyle="--", linewidth=1.65),
        Patch(facecolor="0.82", alpha=0.65, edgecolor="none"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#475569", markeredgecolor="#475569", markersize=6.5),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#475569", markeredgewidth=1.4, markersize=6.5),
    ]
    labels = [
        "Heart rate (Δ bpm, median & IQR)",
        "Spindle rate (%, median & IQR)",
        "C3 sigma power (11–16 Hz, median)",
        "95% chance band (shifted)",
        "Night: p < 0.05",
        "Night: p ≥ 0.05",
    ]
    fig.legend(
        handles=handles,
        labels=labels,
        loc="lower center",
        ncol=6,
        fontsize=8.2,
        frameon=True,
        bbox_to_anchor=(0.5, 0.008),
    )
    fig.subplots_adjust(left=0.085, right=0.98, top=0.89, bottom=0.115)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    n2 = load_n2_phase_table(COUPLING_DATASET_DIR / "timeseries_1s.csv")
    iso = compute_band_phase_summary(n2, "infraslow_phase_rad", "dhr_bout", min_shift_s=60)
    ulf = compute_band_phase_summary(n2, "ulf_phase_rad", "dhr_rec", min_shift_s=600)
    plot_slow_ecg_phase_figure1(
        iso, ulf, COUPLING_FIG_DIR / "ecg_phase_spindle_coupling_main.png"
    )
