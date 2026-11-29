"""
Full-Night EEG Spectral Evolution & Slow-Wave / Spindle Relationship
====================================================================
Computes 30-second epoch Welch PSDs across the Lights-Off -> Lights-On sleep window
and visualizes:
1. Hypnogram (Wake, REM, N1, N2, N3, N4).
2. Full-night spectrogram (0.5-20 Hz, dB scale), interpolating only short (<=2 epoch)
   artifact gaps and masking extended Wake/movement blocks in neutral dark gray.
3. Slow Waves (0.75-4 Hz power, uV^2) vs. YASA Sleep Spindles (spindles/min) across the night.
4. Sleep Spindle Beat Map (11-16 Hz), lighting up each spindle as a narrow glowing pulse.
"""

from datetime import datetime
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

_PKG_DIR = Path(__file__).resolve().parents[1]
for _sub in ("core", "spindles"):
    _p = str(_PKG_DIR / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plot_caption import NIGHT_EVOL_FIG_DIR, PLOT_CAPTIONS, savefig_with_caption
from reading_working import DATA_DIR, load_recording
from spindle_beatmap import build_spindle_beat_map
from spindles import detect_yasa_spindles

# ==============================================================================
# 1. Settings & Load Data (Cropped to Lights-Off -> Lights-On)
# ==============================================================================
edf_name = "BB0008_SP3.edf"
channel = "C3"
epoch_sec = 30
welch_sec = 4
max_interp_gap_epochs = 2


def _parse_dt(date_str: str, time_str: str) -> datetime:
    text = f"{date_str.strip()} {time_str.strip()}"
    for fmt in ("%d-%b-%y %H:%M:%S", "%d-%b-%y %H:%M"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            pass
    raise ValueError(f"Unrecognized date/time format: {text!r}")


def get_sleep_window_sec(bed_wake_csv: Path, stem: str) -> tuple[float, float]:
    """Returns (lights_off_sec, lights_on_sec) relative to EDF start."""
    subj, night = stem.split("_SP")
    for line in bed_wake_csv.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split(";")
        if len(parts) >= 8 and parts[0].strip() == subj and parts[1].strip() == night:
            t0 = _parse_dt(parts[2], parts[3])
            toff = _parse_dt(parts[4], parts[5])
            ton = _parse_dt(parts[6], parts[7])
            return (toff - t0).total_seconds(), (ton - t0).total_seconds()
    raise ValueError(f"{stem} not found in {bed_wake_csv}")


def interpolate_short_gaps(
    arr_2d: np.ndarray, valid_mask: np.ndarray, max_gap: int = 2
) -> np.ndarray:
    """Linearly interpolates interior invalid runs of length <= `max_gap` along axis 0."""
    out = arr_2d.copy()
    n = len(valid_mask)
    diff = np.diff(np.concatenate(([0], (~valid_mask).astype(np.int8), [0])))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]

    for s, e in zip(starts, ends):
        if s > 0 and e < n and (e - s) <= max_gap:
            left = out[s - 1]
            right = out[e]
            gap = e - s
            for k in range(gap):
                alpha = (k + 1) / (gap + 1)
                out[s + k] = (1.0 - alpha) * left + alpha * right
    return out


def rolling_nanmean(arr: np.ndarray, win: int = 5) -> np.ndarray:
    """Centered rolling mean ignoring NaN values."""
    half = win // 2
    out = np.full_like(arr, np.nan)
    for idx in range(len(arr)):
        chunk = arr[max(0, idx - half) : min(len(arr), idx + half + 1)]
        if np.any(np.isfinite(chunk)):
            out[idx] = np.nanmean(chunk)
    return out


print(f"Loading {edf_name} ({channel})...")
signal, fs, hypnogram, artefacts, art_idx = load_recording(edf_name, channel)
art_mask = artefacts[:, art_idx] != 0

off_s, on_s = get_sleep_window_sec(
    DATA_DIR / "Bed-Wake_times_25MAY2010_final.csv", Path(edf_name).stem
)
first_sample = max(0, int(round(off_s * fs)))
last_sample = min(len(signal), int(round(on_s * fs)))

print("Detecting YASA sleep spindles...")
yasa_spindles = detect_yasa_spindles(
    signal, fs, hypnogram, artefacts, art_idx, stage_code=(2, 3, 4)
)

signal = signal[first_sample:last_sample]
hypnogram = hypnogram[first_sample:last_sample]
art_mask = art_mask[first_sample:last_sample]

epoch_len = fs * epoch_sec
n_epochs = len(signal) // epoch_len
nperseg = fs * welch_sec
step = nperseg // 2  # 50% overlap between 4s sub-windows
freqs = np.fft.rfftfreq(nperseg, 1.0 / fs)

# ==============================================================================
# 2. Epoch-Wise Welch PSD & Spindle Rate Across the Sleep Window
# ==============================================================================
Sxx_spec = np.full((n_epochs, len(freqs)), np.nan, dtype=np.float64)
hyp_epochs = hypnogram[: n_epochs * epoch_len : epoch_len].astype(float)

for ep in range(n_epochs):
    s = ep * epoch_len
    e = s + epoch_len

    # Average clean 4s sub-windows within this 30s epoch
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

t_hours = np.arange(n_epochs) * epoch_sec / 3600.0
valid_spec = ~np.isnan(Sxx_spec[:, 0])

if not np.any(valid_spec):
    raise RuntimeError("No clean 4s sub-windows found in the sleep window.")

Sxx_short_interp = interpolate_short_gaps(
    Sxx_spec, valid_spec, max_gap=max_interp_gap_epochs
)
interp_valid = ~np.isnan(Sxx_short_interp[:, 0])
n_short_filled = int(np.sum(interp_valid) - np.sum(valid_spec))
n_masked_long = int(np.sum(~interp_valid))
print(
    f"Sleep window ({off_s:.0f}-{on_s:.0f}s): {int(np.sum(valid_spec))}/{n_epochs} epochs "
    f"with clean sub-windows, {n_short_filled} short-gap epochs interpolated, "
    f"{n_masked_long} extended artifact epochs masked."
)

# Slow-wave band power (0.75-4 Hz) and YASA spindle rate (spindles/min) across the night
slow_wave_mask = (freqs >= 0.75) & (freqs <= 4.0)
slow_wave_power = np.full(n_epochs, np.nan, dtype=np.float64)
slow_wave_power[interp_valid] = np.trapezoid(
    Sxx_short_interp[interp_valid][:, slow_wave_mask], freqs[slow_wave_mask], axis=1
)
slow_wave_smooth = rolling_nanmean(slow_wave_power, win=5)

spindle_counts = np.zeros(n_epochs, dtype=np.float64)
sp_t_list: list[float] = []
sp_f_list: list[float] = []
sp_a_list: list[float] = []
for sp in yasa_spindles:
    mid_s = 0.5 * (sp["start"] + sp["end"]) / fs
    if off_s <= mid_s <= on_s:
        ep_idx = int(np.floor((mid_s - off_s) / epoch_sec))
        if 0 <= ep_idx < n_epochs:
            spindle_counts[ep_idx] += 1.0
        sp_t_list.append((mid_s - off_s) / 3600.0)
        sp_f_list.append(float(sp["freq"]))
        sp_a_list.append(float(sp["peak_amp"]))

sp_t_hours = np.asarray(sp_t_list, dtype=np.float64)
sp_freqs = np.asarray(sp_f_list, dtype=np.float64)
sp_amps = np.asarray(sp_a_list, dtype=np.float64)

spindle_rate = spindle_counts * (60.0 / epoch_sec)
spindle_rate_smooth = rolling_nanmean(spindle_rate, win=5)
print(f"Detected {int(np.sum(spindle_counts))} clean YASA spindles in sleep window (N2-N4).")

beat_map = build_spindle_beat_map(
    sp_t_hours, sp_freqs, sp_amps, t_max_h=float(t_hours[-1])
)
vmax_amp = float(np.percentile(sp_amps, 98)) if len(sp_amps) else 1.0

mid_hour = t_hours[n_epochs // 2]

# ==============================================================================
# 3. 4-Row Visualization
# ==============================================================================
fig = plt.figure(figsize=(14, 10.8))
gs = fig.add_gridspec(4, 1, height_ratios=[0.85, 1.70, 1.30, 1.45], hspace=0.38)

# Row 1: Hypnogram (Guildford codes: 5=Wake, 0=REM, 1=N1, 2=N2, 3=N3, 4=N4)
ax_hyp = fig.add_subplot(gs[0])
stage_to_y = {5: 0.0, 0: 1.0, 1: 2.0, 2: 3.0, 3: 4.0, 4: 5.0}
hyp_plot = np.full(len(hyp_epochs), np.nan, dtype=float)
for code, y_val in stage_to_y.items():
    hyp_plot[hyp_epochs == code] = y_val
ax_hyp.step(t_hours, hyp_plot, where="post", color="#222222", linewidth=1.2, zorder=2)

ax_hyp.axvline(mid_hour, color="#555555", linestyle="--", linewidth=1.1, alpha=0.8)
ax_hyp.set_yticks([0, 1, 2, 3, 4, 5])
ax_hyp.set_yticklabels(["W", "REM", "N1", "N2", "N3", "N4"], fontsize=8.5)
ax_hyp.set_ylim(-0.4, 5.4)
ax_hyp.invert_yaxis()
ax_hyp.set_xlim(0, t_hours[-1])
ax_hyp.set_title(
    f"{edf_name} ({channel}) — Full-Night Spectral Evolution (Lights-Off to Lights-On)",
    fontsize=12,
    fontweight="bold",
)
ax_hyp.set_ylabel("Stage")
ax_hyp.grid(True, linestyle="--", alpha=0.3)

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
cax = ax_spec.inset_axes([1.01, 0.0, 0.014, 1.0])
cbar = fig.colorbar(pcm, cax=cax)
cbar.set_label(r"PSD (dB $\mu V^2 / Hz$)", fontsize=8.5)

# Row 3: Slow Waves (0.75-4 Hz) vs. YASA Spindle Rate (spindles/min)
ax_sw = fig.add_subplot(gs[2], sharex=ax_hyp)
ax_sp = ax_sw.twinx()

l1 = ax_sw.plot(
    t_hours,
    slow_wave_smooth,
    color="#1f77b4",
    linewidth=1.6,
    label="Slow Waves (0.75–4 Hz, 2.5m avg)",
)
l2 = ax_sp.plot(
    t_hours,
    spindle_rate_smooth,
    color="#ff7f0e",
    linewidth=1.6,
    label="YASA Spindles (/min, 2.5m avg)",
)
ax_sw.axvline(mid_hour, color="#555555", linestyle="--", linewidth=1.1, alpha=0.8)
ax_sw.set_ylabel(r"Slow Waves 0.75–4 Hz ($\mu V^2$)", color="#1f77b4")
ax_sp.set_ylabel("Spindle Rate (spindles / min)", color="#ff7f0e")
ax_sw.tick_params(axis="y", colors="#1f77b4")
ax_sp.tick_params(axis="y", colors="#ff7f0e")
ax_sw.set_title(
    "Slow Waves (0.75–4 Hz) vs. Sleep Spindle Rate (YASA, 2.5-min avg)",
    fontsize=10.5,
    fontweight="bold",
)
ax_sw.grid(True, linestyle="--", alpha=0.3)
lines = l1 + l2
labels = [ln.get_label() for ln in lines]
ax_sw.legend(lines, labels, loc="upper right", fontsize=8.5, ncol=2)

# Row 4: Sleep Spindle Beat Map (11-16 Hz)
ax_beat = fig.add_subplot(gs[3], sharex=ax_hyp)
im_beat = ax_beat.imshow(
    beat_map,
    origin="lower",
    aspect="auto",
    extent=[0.0, float(t_hours[-1]), 10.75, 16.25],
    cmap="inferno",
    vmin=0.0,
    vmax=vmax_amp,
    interpolation="bilinear",
)
ax_beat.axvline(mid_hour, color="white", linestyle="--", linewidth=1.1, alpha=0.75)
ax_beat.grid(True, axis="y", color="white", linestyle=":", alpha=0.22)
ax_beat.set_ylabel("Spindle Freq (Hz)")
ax_beat.set_xlabel("Time from Lights-Off (hours)")
ax_beat.set_title(
    f"Sleep Spindle Beat Map (11–16 Hz, n={len(sp_t_hours)} YASA spindles)",
    fontsize=10.5,
    fontweight="bold",
)
cax_beat = ax_beat.inset_axes([1.01, 0.0, 0.014, 1.0])
cbar_beat = fig.colorbar(im_beat, cax=cax_beat)
cbar_beat.set_label("Amplitude (µV)", fontsize=8.5)

out_path = NIGHT_EVOL_FIG_DIR / "night_spectrum_evolution.png"
fig.subplots_adjust(left=0.07, right=0.92, top=0.95, bottom=0.06)
savefig_with_caption(fig, out_path, *PLOT_CAPTIONS["night_spectrum_evolution"], dpi=150)
print(f"Saved figure to {out_path}")

if __name__ == "__main__":
    plt.show()
