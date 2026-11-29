"""Amplitude-coded time-frequency rendering for detected sleep spindles."""

import numpy as np


def build_spindle_beat_map(
    t_hours_sp: np.ndarray,
    freqs_sp: np.ndarray,
    amps_sp: np.ndarray,
    t_max_h: float,
    f_min: float = 10.75,
    f_max: float = 16.25,
    n_x: int = 1800,
    n_y: int = 140,
    sigma_x_px: float = 1.15,
    sigma_y_hz: float = 0.16,
) -> np.ndarray:
    """Render spindles as amplitude-weighted Gaussian glows on a time-frequency grid.

    The vertical Gaussian has sigma ``sigma_y_hz`` (0.16 Hz by default), with
    visible support of approximately +/-0.56 Hz. Overlapping events use a
    maximum composite so a dense spindle population forms a continuous ribbon
    without its displayed amplitude growing merely from event count.
    """
    t_grid = np.linspace(0.0, t_max_h, n_x)
    f_grid = np.linspace(f_min, f_max, n_y)
    canvas = np.zeros((n_y, n_x), dtype=np.float64)
    dt = t_max_h / (n_x - 1)
    df = (f_max - f_min) / (n_y - 1)
    rx = int(np.ceil(4.0 * sigma_x_px))
    ry = int(np.ceil(3.5 * sigma_y_hz / df))

    for t_i, f_i, a_i in zip(t_hours_sp, freqs_sp, amps_sp):
        if not (0.0 <= t_i <= t_max_h and np.isfinite(f_i) and np.isfinite(a_i)):
            continue
        cx = int(round(t_i / dt))
        cy = int(round((f_i - f_min) / df))
        x0, x1 = max(0, cx - rx), min(n_x, cx + rx + 1)
        y0, y1 = max(0, cy - ry), min(n_y, cy + ry + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        gx = np.exp(-0.5 * ((t_grid[x0:x1] - t_i) / (sigma_x_px * dt)) ** 2)
        gy = np.exp(-0.5 * ((f_grid[y0:y1] - f_i) / sigma_y_hz) ** 2)
        canvas[y0:y1, x0:x1] = np.maximum(
            canvas[y0:y1, x0:x1], a_i * np.outer(gy, gx)
        )
    return canvas
