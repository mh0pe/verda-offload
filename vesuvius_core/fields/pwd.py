"""Plane-wave destruction (PWD) local slope-field estimation.

Estimates the local slope field ``sigma[r, t]`` satisfying the local plane-wave
differential equation ``dP/dt + sigma * dP/dr = 0`` via damped Gauss-Newton
refinement with separable Gaussian shaping regularization.

Reference
---------
Fomel, S. (2010), "Predictive painting of 3D seismic volumes",
*Geophysics* 75(3):A25-A30.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

__all__ = ["slope_field"]


def _local_average(x: np.ndarray, radius_smooth: float, angle_smooth: float) -> np.ndarray:
    """Separable Gaussian shaping-regularization smoothing operator ``<.>``.

    Applies edge-replicated smoothing (``mode="nearest"``) along axis 0 (radius)
    and periodic wrap smoothing (``mode="wrap"``) along axis 1 (angle).
    """
    out = gaussian_filter1d(x, sigma=radius_smooth, axis=0, mode="nearest")
    out = gaussian_filter1d(out, sigma=angle_smooth, axis=1, mode="wrap")
    return out


def _central_diff_t(polar: np.ndarray) -> np.ndarray:
    """Central difference along the periodic angle axis (axis 1)."""
    return (np.roll(polar, -1, axis=1) - np.roll(polar, 1, axis=1)) / 2.0


def _central_diff_r(polar: np.ndarray) -> np.ndarray:
    """Central difference along the non-periodic radius axis (axis 0) with edge replication."""
    padded = np.pad(polar, ((1, 1), (0, 0)), mode="edge")
    return (padded[2:, :] - padded[:-2, :]) / 2.0


def slope_field(
    polar: np.ndarray,
    *,
    radius_smooth: float = 2.0,
    angle_smooth: float = 2.0,
    n_iter: int = 8,
    slope_bound: float = 4.0,
) -> np.ndarray:
    """Estimate local slope ``sigma[r, t]`` (+r samples shifted per +1 step in t).

    Parameters
    ----------
    polar : (R, T) array_like
        2-D field on a polar or trace-gather grid where axis 0 is non-periodic
        radius/depth and axis 1 is periodic angle.
    radius_smooth, angle_smooth : float, optional
        Gaussian standard deviations (in samples) along axis 0 and axis 1 used
        in the shaping-regularized normal equations.
    n_iter : int, optional
        Number of Gauss-Newton refinement steps following the initial estimate.
    slope_bound : float, optional
        Symmetric clip bound applied to ``sigma`` after each update.

    Returns
    -------
    sigma : (R, T) float64 ndarray
        Bounded local slope estimate in ``[-slope_bound, +slope_bound]``.
        A wave ``P[r, t] = f(r - sigma * t)`` yields ``+sigma``.
    """
    polar_arr = np.asarray(polar, dtype=np.float64)
    if polar_arr.ndim != 2:
        raise ValueError(f"slope_field expects a 2-D array, got shape {polar_arr.shape!r}")
    if n_iter < 0:
        raise ValueError(f"n_iter must be non-negative, got {n_iter}")
    if slope_bound < 0.0:
        raise ValueError(f"slope_bound must be non-negative, got {slope_bound}")

    d_t = _central_diff_t(polar_arr)
    d_r = _central_diff_r(polar_arr)

    eps = 1e-12 * float(np.mean(d_r**2)) + 1e-30
    denom = _local_average(d_r * d_r, radius_smooth, angle_smooth) + eps

    sigma = -_local_average(d_t * d_r, radius_smooth, angle_smooth) / denom
    sigma = np.clip(sigma, -slope_bound, slope_bound)

    for _ in range(n_iter):
        res = d_t + sigma * d_r
        delta = -_local_average(res * d_r, radius_smooth, angle_smooth) / denom
        sigma = np.clip(sigma + delta, -slope_bound, slope_bound)

    return sigma
