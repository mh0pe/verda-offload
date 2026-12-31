"""Orientation-scanned fault likelihood, strike ridge thinning, and throw estimation.

Operates on non-periodic 2-D Cartesian grids (axis 0 = row, axis 1 = column,
edge-clamped bilinear sampling). For a strike angle ``a`` in radians, the
along-fault unit vector is ``u = (sin a, cos a)`` and the across-fault unit
vector is ``v = (cos a, -sin a)``.

Includes both two-sided cross-correlation likelihood (:func:`fault_likelihood`)
and multi-trace semblance likelihood (:func:`semblance_likelihood`) paired with
gradient-covariance band-crossing angle selection (:func:`band_restricted_angles`)
to prevent orientation-scan saturation along quasi-periodic layering.

Reference
---------
Hale, D. (2013), "Methods to compute fault images, extract fault surfaces, and
estimate fault throws from seismic images", *Geophysics* 78(2):O33-O43.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter, map_coordinates

__all__ = [
    "fault_likelihood",
    "ridge_thin",
    "estimate_throw",
    "semblance_likelihood",
    "band_restricted_angles",
]


def _directional_mean(
    field: np.ndarray,
    direction: tuple[float, float],
    offsets: np.ndarray,
) -> np.ndarray:
    """Average ``field`` sampled at ``p + k * direction`` over ``k in offsets``."""
    h, w = field.shape
    rows, cols = np.indices((h, w), dtype=np.float64)
    dr, dc = direction
    acc = np.zeros(field.shape, dtype=np.float64)
    for k in offsets:
        coords = np.stack([rows + k * dr, cols + k * dc])
        acc += map_coordinates(field, coords, order=1, mode="nearest")
    return acc / len(offsets)


def fault_likelihood(
    image: np.ndarray,
    *,
    angles: Sequence[float] | np.ndarray | None = None,
    window: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Scan candidate strike orientations for maximum two-sided local incoherence.

    Returns ``(likelihood, strike)`` where ``likelihood`` lies in ``[0, 1]``
    and ``strike`` gives the maximizing angle in radians.
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"fault_likelihood expects a 2-D image, got shape {img.shape!r}")
    if angles is None:
        angles_arr = np.linspace(0.0, np.pi, 12, endpoint=False)
    else:
        angles_arr = np.atleast_1d(np.asarray(angles, dtype=np.float64))

    half = window // 2
    box_offsets = np.arange(-half, half + 1)
    side_offsets = np.arange(1, window + 1)

    eps = 1e-12 * float(np.mean(img**2)) + 1e-30

    best_incoherence = np.full(img.shape, -np.inf, dtype=np.float64)
    best_angle = np.zeros(img.shape, dtype=np.float64)

    for a in angles_arr:
        u = (float(np.sin(a)), float(np.cos(a)))
        v = (float(np.cos(a)), float(-np.sin(a)))
        neg_v = (-v[0], -v[1])

        a_field = _directional_mean(img, v, side_offsets)
        b_field = _directional_mean(img, neg_v, side_offsets)

        ab_s = _directional_mean(a_field * b_field, u, box_offsets)
        aa_s = _directional_mean(a_field * a_field, u, box_offsets)
        bb_s = _directional_mean(b_field * b_field, u, box_offsets)

        s = ab_s / np.sqrt(aa_s * bb_s + eps)
        incoherence = 1.0 - s

        better = incoherence > best_incoherence
        best_incoherence = np.where(better, incoherence, best_incoherence)
        best_angle = np.where(better, float(a), best_angle)

    likelihood = np.clip(best_incoherence, 0.0, 1.0)
    return likelihood, best_angle


def ridge_thin(
    likelihood: np.ndarray,
    strike: np.ndarray,
    *,
    threshold: float = 0.0,
) -> np.ndarray:
    """Extract boolean ridge mask of strict local maxima across the local strike."""
    like_arr = np.asarray(likelihood, dtype=np.float64)
    strike_arr = np.asarray(strike, dtype=np.float64)
    if like_arr.ndim != 2 or strike_arr.shape != like_arr.shape:
        raise ValueError(
            f"ridge_thin expects matching 2-D arrays, got {like_arr.shape!r} and {strike_arr.shape!r}"
        )
    h, w = like_arr.shape
    rows, cols = np.indices((h, w), dtype=np.float64)
    v_row = np.cos(strike_arr)
    v_col = -np.sin(strike_arr)

    plus = map_coordinates(like_arr, [rows + v_row, cols + v_col], order=1, mode="nearest")
    minus = map_coordinates(like_arr, [rows - v_row, cols - v_col], order=1, mode="nearest")

    return (like_arr > plus) & (like_arr > minus) & (like_arr > threshold)


def estimate_throw(
    image: np.ndarray,
    ridge: np.ndarray,
    strike: np.ndarray,
    *,
    max_throw: int = 8,
    gather: int = 5,
    smooth_along_fault: float = 2.0,
) -> np.ndarray:
    """Estimate signed fault throw (in samples) along ``+u`` at ridge pixels, 0 elsewhere.

    Compares side profile ``A`` (at ``-v``) shifted by ``s in [-max_throw, max_throw]``
    along ``+u`` against side profile ``B`` (at ``+v``), then applies normalized
    Gaussian smoothing restricted to the ridge mask.
    """
    img = np.asarray(image, dtype=np.float64)
    ridge_arr = np.asarray(ridge, dtype=bool)
    strike_arr = np.asarray(strike, dtype=np.float64)
    if img.ndim != 2 or ridge_arr.shape != img.shape or strike_arr.shape != img.shape:
        raise ValueError(
            "estimate_throw expects matching 2-D image, ridge, and strike arrays"
        )
    rows, cols = np.indices(img.shape, dtype=np.float64)

    half = gather // 2
    m_offsets = np.arange(gather) - half

    u_row, u_col = np.sin(strike_arr), np.cos(strike_arr)
    v_row, v_col = np.cos(strike_arr), -np.sin(strike_arr)

    base_a_row, base_a_col = rows - v_row, cols - v_col
    base_b_row, base_b_col = rows + v_row, cols + v_col

    b_samples = np.stack(
        [
            map_coordinates(
                img,
                [base_b_row + m * u_row, base_b_col + m * u_col],
                order=1,
                mode="nearest",
            )
            for m in m_offsets
        ],
        axis=0,
    )

    best_cost = np.full(img.shape, np.inf, dtype=np.float64)
    best_shift = np.zeros(img.shape, dtype=np.float64)

    for s in range(-max_throw, max_throw + 1):
        cost = np.zeros(img.shape, dtype=np.float64)
        for idx, m in enumerate(m_offsets):
            mm = m + s
            a_val = map_coordinates(
                img,
                [base_a_row + mm * u_row, base_a_col + mm * u_col],
                order=1,
                mode="nearest",
            )
            cost += (a_val - b_samples[idx]) ** 2
        cost /= gather
        better = cost < best_cost
        best_cost = np.where(better, cost, best_cost)
        best_shift = np.where(better, float(s), best_shift)

    raw_throw = np.where(ridge_arr, best_shift, 0.0)

    mask = ridge_arr.astype(np.float64)
    num = gaussian_filter(raw_throw * mask, sigma=smooth_along_fault, mode="nearest")
    den = gaussian_filter(mask, sigma=smooth_along_fault, mode="nearest")
    smoothed = num / (den + 1e-12)

    return np.where(ridge_arr, smoothed, 0.0)


def semblance_likelihood(
    image: np.ndarray,
    *,
    angles: Sequence[float] | np.ndarray | None = None,
    gather: int = 5,
    window: int = 9,
    spacing: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Hale-style ``1 - semblance`` fault likelihood over a ``J``-trace gather.

    For quasi-periodic layered media, pass :func:`band_restricted_angles` as
    ``angles`` so orientation scanning tests planes that cut across the layering
    rather than planes parallel to the bands.
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"semblance_likelihood expects a 2-D image, got shape {img.shape!r}")
    if angles is None:
        angles_arr = np.linspace(0.0, np.pi, 12, endpoint=False)
    else:
        angles_arr = np.atleast_1d(np.asarray(angles, dtype=np.float64))

    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    best = np.zeros_like(img)
    best_angle = np.zeros_like(img)
    for a in angles_arr:
        u = np.array([np.sin(a), np.cos(a)], dtype=np.float64)
        v = np.array([np.cos(a), -np.sin(a)], dtype=np.float64)
        gathered = [
            ndimage.map_coordinates(
                img,
                [yy + k * spacing * v[0], xx + k * spacing * v[1]],
                order=1,
                mode="nearest",
            )
            for k in range(-(gather // 2), gather // 2 + 1)
        ]
        stack = np.stack(gathered, axis=0)

        def along(arr: np.ndarray) -> np.ndarray:
            acc = np.zeros_like(arr)
            for m in range(-(window // 2), window // 2 + 1):
                acc += ndimage.map_coordinates(
                    arr, [yy + m * u[0], xx + m * u[1]], order=1, mode="nearest"
                )
            return acc / window

        num = along(stack.sum(axis=0) ** 2)
        den = stack.shape[0] * along((stack**2).sum(axis=0))
        s = np.clip((num + 1e-12) / (den + 1e-12), 0.0, 1.0)
        inc = 1.0 - s
        upd = inc > best
        best = np.where(upd, inc, best)
        best_angle = np.where(upd, float(a), best_angle)
    return best, best_angle


def band_restricted_angles(
    image: np.ndarray,
    *,
    spread: float = 0.0,
    n: int = 1,
) -> np.ndarray:
    """Return strike angles cutting across layered bands from the gradient-covariance normal."""
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"band_restricted_angles expects a 2-D image, got shape {img.shape!r}")
    grads = np.gradient(img)
    stack = np.stack([g.ravel() for g in grads], axis=0)
    cov = (stack @ stack.T) / stack.shape[1]
    vals, vecs = np.linalg.eigh(cov)
    ny, nx = vecs[:, int(np.argmax(vals))]
    centre = float(np.arctan2(ny, nx))
    if n <= 1 or spread <= 0.0:
        return np.array([centre], dtype=np.float64)
    return centre + np.linspace(-spread, spread, n)
