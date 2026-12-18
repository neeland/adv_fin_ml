"""Memory and roughness: how the size of a move grows with the time you wait (AFML ch. 5, 19).

For a self-similar process E|X_{t+Δ} - X_t|² ∝ Δ^{2H}. H = ½ is a random walk, H > ½
persistent (long memory), H < ½ rough (mean-reverting increments).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


def structure_function(x, lags) -> np.ndarray:
    """m(Δ) = mean of (x_{t+Δ} - x_t)² for each lag, ignoring pairs with a missing value."""
    x = np.asarray(x, dtype=float)
    return np.array([np.nanmean((x[k:] - x[:-k]) ** 2) for k in lags])


def hurst(x, lags=(1, 2, 3, 4, 6, 8, 12)) -> float:
    """H from the log-log slope of the structure function: slope = 2H."""
    return float(np.polyfit(np.log(lags), np.log(structure_function(x, lags)), 1)[0] / 2)


def mixed_hurst(x, lags) -> float:
    """H of a persistent process buried in a random walk: m(Δ) = a·Δ + b·Δ^{2H}, a, b ≥ 0.

    A plain log-log slope averages the two parts and lands too close to ½. Fitted by
    non-negative least squares on relative errors, over a grid of H.

    **Only meaningful if persistence is there.** On a pure random walk b = 0, H is not
    identified, and the fit returns some arbitrary number, often around 0.8. Check first that
    the plain :func:`hurst` is clearly above that of shuffled increments.
    """
    lags = np.asarray(lags, dtype=float)
    m = structure_function(x, lags.astype(int))
    grid = np.arange(0.51, 0.995, 0.005)
    errors = [nnls(np.c_[lags, lags ** (2 * h)] / m[:, None], np.ones(len(m)))[1] for h in grid]
    return float(grid[int(np.argmin(errors))])


def simulate_log_vol_ou(n_windows: int, returns_per_window: int, kappa: float, sd: float,
                        rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A market whose volatility is *not* rough: log σ is an Ornstein-Uhlenbeck diffusion (H = ½).

    ``kappa`` is the mean reversion per window, ``sd`` the stationary standard deviation of log σ².
    Returns (log spot variance at each window's start, log realised variance of each window).
    """
    n = n_windows * returns_per_window
    a = np.exp(-kappa / returns_per_window)
    shocks = rng.standard_normal(n) * sd * np.sqrt(1 - a**2)
    shocks[0] = rng.standard_normal() * sd
    from scipy.signal import lfilter

    log_var = lfilter([1.0], [1.0, -a], shocks).reshape(n_windows, returns_per_window)
    r2 = np.exp(log_var) * rng.standard_normal(log_var.shape) ** 2
    return log_var[:, 0], np.log(r2.sum(axis=1))
