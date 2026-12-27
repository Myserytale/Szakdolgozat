"""Slow ECG heart-rate phase coupling to N2 sleep spindles: Infraslow (~50 s) vs. ULF (5–55 min).

Inputs
------
- `outputs/coupling_dataset/timeseries_1s.csv` (1 s uniform grid with `infraslow_phase_rad`
  from 0.01–0.04 Hz Hilbert phase, `ulf_phase_rad` from 0.3–3 mHz Hilbert phase,
  `hr_bpm`, `has_spindle`, and `sigma_power_uv2`).

Outputs
-------
- `outputs/figures/coupling/ecg_phase_spindle_coupling_main.png`: 2x2 figure comparing
  occupancy-normalized spindle rate (%Δ) and C3 sigma power (%Δ) across 12 30° phase bins
  of the ~50 s infraslow HR cycle (Panel A) vs. the 5–55 min ULF HR cycle (Panel B),
  against empirical ECG ΔHR rulers and 95% circular-shift surrogate null bands.
"""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from initial_edf_parsing.core.paths import COUPLING_DATASET_DIR, COUPLING_FIG_DIR
from initial_edf_parsing.coupling.stats import label_n2_bouts

# Target sleep stage (N2), number of 30° phase bins, and circular-shift surrogate parameters
STAGE = 2
N_BINS = 12
N_SURROGATES = 200
SEED = 42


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
    n2 = label_n2_bouts(ts, stage_code=STAGE)

    # Infraslow (~50 s) ΔHR is centered per N2 bout; ULF (5–55 min) ΔHR is centered per night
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
) -> dict[str, np.ndarray]:
    """Bin N2 spindle rate, sigma power, and ΔHR by ECG-cycle phase with circular-shift nulls.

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
        Number of equal phase bins spanning `[-180°, +180°]` (default: 12 -> 30° per bin).
    n_surrogates : int, optional
        Number of circular-shift surrogates per recording (default: 200).
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    dict[str, np.ndarray]
        12-element arrays across recordings: `deg` (bin centers in degrees), `dhr_q25/med/q75` (bpm),
        `sp_q25/med/q75` (%Δ spindle rate), `sig_med` (%Δ sigma power), `occ_med` (% N2 time in bin),
        and `null_q025/q975` (2.5th–97.5th percentile of group-median circular-shift null).
    """
    # Partition [-pi, +pi] into n_bins equal intervals (0 rad = wave peak, +-pi = trough)
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    centers_deg = np.degrees((edges[:-1] + edges[1:]) / 2)
    rng = np.random.default_rng(seed)

    valid = n2.dropna(subset=[phase_col, dhr_col, "has_spindle", "sigma_power_uv2"])
    dhr_rows, sp_rows, sig_rows, occ_rows, surr_rows = [], [], [], [], []

    for _, rec_df in valid.groupby("recording_id", sort=True):
        # Assign each 1 s sample to its 30° phase bin index [0 .. n_bins-1]
        pbin = np.clip(np.digitize(rec_df[phase_col], edges) - 1, 0, n_bins - 1)
        has_sp = rec_df["has_spindle"].to_numpy(dtype=float)
        dhr = rec_df[dhr_col].to_numpy(dtype=float)
        sigma = rec_df["sigma_power_uv2"].to_numpy(dtype=float)

        # Recording-level N2 baselines used to express each bin as % change (%Δ)
        base_sp = float(has_sp.mean())
        base_sig = float(sigma.mean())
        total_seconds = float(len(rec_df))

        occ_pct = np.zeros(n_bins, dtype=float)
        dhr_bin = np.full(n_bins, np.nan, dtype=float)
        sp_rel_pct = np.full(n_bins, np.nan, dtype=float)
        sig_rel_pct = np.full(n_bins, np.nan, dtype=float)

        bin_masks = [pbin == bin_idx for bin_idx in range(n_bins)]
        for bin_idx, in_bin in enumerate(bin_masks):
            n_seconds = int(np.sum(in_bin))
            occ_pct[bin_idx] = 100.0 * n_seconds / total_seconds
            if n_seconds == 0:
                continue

            # Occupancy-normalized rates: divide by seconds spent in this bin
            dhr_bin[bin_idx] = float(np.mean(dhr[in_bin]))
            bin_spindle_rate = float(np.mean(has_sp[in_bin]))
            sp_rel_pct[bin_idx] = 100.0 * (bin_spindle_rate - base_sp) / base_sp
            bin_sigma = float(np.mean(sigma[in_bin]))
            sig_rel_pct[bin_idx] = 100.0 * (bin_sigma - base_sig) / base_sig

        # Circular-shift surrogate: roll the spindle binary train by >= min_shift_s
        # while holding the cardiac phase series fixed to preserve autocorrelation
        n_len = len(has_sp)
        lo = max(1, min(min_shift_s, n_len // 4))
        hi = n_len - lo
        rec_null = np.full((n_surrogates, n_bins), np.nan, dtype=float)
        for k in range(n_surrogates):
            sh = int(rng.integers(lo, hi + 1))
            hs = np.roll(has_sp, sh)
            for bin_idx, in_bin in enumerate(bin_masks):
                if np.any(in_bin):
                    shifted_rate = float(np.mean(hs[in_bin]))
                    rec_null[k, bin_idx] = 100.0 * (shifted_rate - base_sp) / base_sp

        occ_rows.append(occ_pct)
        dhr_rows.append(dhr_bin)
        sp_rows.append(sp_rel_pct)
        sig_rows.append(sig_rel_pct)
        surr_rows.append(rec_null)

    # Stack across all 14 recordings and take the group median at each surrogate iteration
    dhr_matrix = np.vstack(dhr_rows)
    sp_matrix = np.vstack(sp_rows)
    sig_matrix = np.vstack(sig_rows)
    occ_matrix = np.vstack(occ_rows)
    grp_null = np.nanmedian(np.stack(surr_rows, axis=0), axis=0)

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
    }


def _wrap_circular(deg: np.ndarray, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Append wrapped bin values at -195° and +195° so curves connect smoothly across ±180°."""
    x_ext = np.concatenate([[deg[-1] - 360.0], deg, [deg[0] + 360.0]])
    y_ext = np.concatenate([[arr[-1]], arr, [arr[0]]])
    return x_ext, y_ext


def plot_slow_ecg_phase_figure1(
    iso: dict[str, np.ndarray],
    ulf: dict[str, np.ndarray],
    output_path: Path,
) -> Path:
    """Render Figure 1: 2x2 grid (height ratio 1 : 2.2) comparing Infraslow (~50 s) vs. ULF (5–55 min).

    Parameters
    ----------
    iso : dict[str, np.ndarray]
        Phase summary dict for the 0.01–0.04 Hz infraslow band.
    ulf : dict[str, np.ndarray]
        Phase summary dict for the 0.3–3 mHz ULF band.
    output_path : Path
        Destination PNG file path.

    Returns
    -------
    Path
        Path to the saved PNG figure.
    """
    c_hr = "#334155"   # slate charcoal: empirical ECG ΔHR ruler
    c_sp = "#1f77b4"   # blue: occupancy-normalized spindle rate %Δ (solid + IQR ribbon)
    c_sig = "#d95f02"  # orange: C3 sigma power %Δ (thin dashed, no ribbon)

    fig = plt.figure(figsize=(12.2, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 2.2], hspace=0.14, wspace=0.12)

    ax_hr_l = fig.add_subplot(gs[0, 0])
    ax_hr_r = fig.add_subplot(gs[0, 1], sharey=ax_hr_l)
    ax_mod_l = fig.add_subplot(gs[1, 0], sharex=ax_hr_l)
    ax_mod_r = fig.add_subplot(gs[1, 1], sharex=ax_hr_r, sharey=ax_mod_l)

    cols = [
        (
            ax_hr_l,
            ax_mod_l,
            iso,
            "A. Infraslow HR cycle (0.01–0.04 Hz, ~50 s)",
            False,
        ),
        (
            ax_hr_r,
            ax_mod_r,
            ulf,
            "B. Ultra-low-frequency HR cycle (0.3–3 mHz, 5–55 min)",
            True,
        ),
    ]

    for col_idx, (ax_hr, ax_mod, data, col_title, is_ulf) in enumerate(cols):
        deg = data["deg"]
        # Wrap endpoints across ±180° so lines and shaded ribbons join seamlessly at the edges
        x_w, dhr_lo = _wrap_circular(deg, data["dhr_q25"])
        _, dhr_med = _wrap_circular(deg, data["dhr_med"])
        _, dhr_hi = _wrap_circular(deg, data["dhr_q75"])
        _, sp_lo = _wrap_circular(deg, data["sp_q25"])
        _, sp_med = _wrap_circular(deg, data["sp_med"])
        _, sp_hi = _wrap_circular(deg, data["sp_q75"])
        _, sig_med = _wrap_circular(deg, data["sig_med"])
        _, null_lo = _wrap_circular(deg, data["null_q025"])
        _, null_hi = _wrap_circular(deg, data["null_q975"])

        # Top row: empirical ECG ΔHR reference ruler showing what phase 0° vs ±180° mean in bpm
        ax_hr.axhline(0.0, color="0.65", linewidth=0.9, zorder=1)
        ax_hr.axvline(0.0, color="0.35", linestyle="--", linewidth=1.0, zorder=2)
        ax_hr.fill_between(x_w, dhr_lo, dhr_hi, color=c_hr, alpha=0.18, linewidth=0.0, zorder=2)
        ax_hr.plot(x_w, dhr_med, color=c_hr, linewidth=2.2, zorder=3)
        ax_hr.set_title(col_title, loc="left", fontsize=10.4, fontweight="bold", pad=8)
        ax_hr.grid(alpha=0.22)
        ax_hr.spines[["top", "right"]].set_visible(False)
        plt.setp(ax_hr.get_xticklabels(), visible=False)

        # Bottom row: occupancy-normalized spindle rate %Δ + dashed C3 sigma %Δ + 95% null band
        ax_mod.axhline(0.0, color="0.45", linewidth=1.0, zorder=1)
        ax_mod.axvline(0.0, color="0.35", linestyle="--", linewidth=1.0, zorder=2)
        ax_mod.fill_between(
            x_w, null_lo, null_hi, color="0.82", alpha=0.58, linewidth=0.0, zorder=1
        )
        ax_mod.fill_between(x_w, sp_lo, sp_hi, color=c_sp, alpha=0.22, linewidth=0.0, zorder=3)
        ax_mod.plot(x_w, sp_med, color=c_sp, linewidth=2.5, zorder=4)
        ax_mod.scatter(
            deg, data["sp_med"], color=c_sp, edgecolors="white", linewidths=0.5, s=26, zorder=5
        )
        ax_mod.plot(x_w, sig_med, color=c_sig, linestyle="--", linewidth=1.65, zorder=5)

        if is_ulf:
            # Highlight the ULF peak zone (-30°..+30°) where N2 occupancy is naturally sparse
            min_occ = float(np.min(data["occ_med"][[5, 6]]))
            for ax in (ax_hr, ax_mod):
                ax.axvspan(-30.0, 30.0, color="#fde68a", alpha=0.32, zorder=0)
            ax_mod.text(
                0.0,
                26.0,
                f"Sparse N2 zone\n(Low N2 time: {min_occ:.1f}%)",
                ha="center",
                va="top",
                fontsize=8.2,
                fontweight="bold",
                color="#92400e",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "#f59e0b",
                    "boxstyle": "round,pad=0.25",
                    "alpha": 0.90,
                },
                zorder=6,
            )

        ax_mod.set_xlim(-180.0, 180.0)
        ax_mod.set_xticks(
            [-180.0, -90.0, 0.0, 90.0, 180.0],
            ["Trough\n(-180°)", "Rise\n(-90°)", "Peak\n(0°)", "Fall\n(+90°)", "Trough\n(+180°)"],
        )
        ax_mod.set_xlabel("ECG heart-rate wave phase")
        ax_mod.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%"))
        ax_mod.grid(alpha=0.22)
        ax_mod.spines[["top", "right"]].set_visible(False)

        if col_idx == 0:
            ax_hr.set_ylabel("ECG ΔHR\n(bpm)", color=c_hr, fontweight="bold")
            ax_mod.set_ylabel("Occupancy-normalized\nchange vs. N2 mean (%Δ)", fontweight="bold")
        else:
            plt.setp(ax_hr.get_yticklabels(), visible=False)
            plt.setp(ax_mod.get_yticklabels(), visible=False)

    ax_hr_l.set_ylim(-3.4, 2.5)
    ax_mod_l.set_ylim(-38.0, 30.0)

    fig.suptitle(
        "Opposite spindle coupling across slow ECG rhythms: ~50 s crest locking vs. 5–55 min trough preference",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.935,
        "14 nights (2 subjects, clean N2)  |  14-night median & IQR vs. 95% circular-shift null band",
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
    ]
    labels = [
        "Empirical ECG ΔHR (median & IQR)",
        "Spindle rate %Δ (median & IQR)",
        "C3 sigma power %Δ (11–16 Hz, median)",
        "95% circular-shift null band",
    ]
    fig.legend(
        handles=handles,
        labels=labels,
        loc="lower center",
        ncol=4,
        fontsize=8.3,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.subplots_adjust(left=0.085, right=0.98, top=0.87, bottom=0.16)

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
