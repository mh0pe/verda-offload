"""Polar ``(r, theta)`` and local band-aligned 3-D volume resampling utilities.

Defines a shared coordinate convention for 2-D polar gathers:
- Axis 0: non-periodic radial distance ``r`` from ``center`` in ``[0, r_max]``.
- Axis 1: periodic azimuth ``t = 0 .. n_theta - 1`` mapping to
  ``theta = 2 * pi * t / n_theta``.

For 3-D subvolumes where no winding center lies inside the crop, provides
gradient-covariance principal-normal estimation (``band_normal_axes``) and
orthorhombic local across-band / along-band resampling (``band_aligned_gather``).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

__all__ = [
    "to_polar",
    "from_polar",
    "band_normal_axes",
    "band_aligned_gather",
]


def to_polar(
    image: np.ndarray,
    *,
    center: tuple[float, float] | None = None,
    n_r: int | None = None,
    n_theta: int | None = None,
    r_max: float | None = None,
) -> np.ndarray:
    """Resample a 2-D Cartesian image onto a ``(n_r, n_theta)`` polar grid."""
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"to_polar expects a 2-D image, got shape {img.shape!r}")
    h, w = img.shape
    if center is None:
        center = ((h - 1) / 2.0, (w - 1) / 2.0)
    if r_max is None:
        r_max = min(center[0], center[1], h - 1 - center[0], w - 1 - center[1])
    if n_r is None:
        n_r = int(np.floor(r_max)) + 1
    if n_theta is None:
        n_theta = max(1, int(round(2.0 * np.pi * r_max)))

    r = np.linspace(0.0, r_max, n_r)[:, None]
    t = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)[None, :]
    yy = center[0] + r * np.sin(t)
    xx = center[1] + r * np.cos(t)
    return ndimage.map_coordinates(img, [yy, xx], order=1, mode="nearest")


def from_polar(
    polar: np.ndarray,
    shape: tuple[int, int],
    *,
    center: tuple[float, float] | None = None,
    r_max: float | None = None,
    fill: float = np.nan,
) -> np.ndarray:
    """Invert :func:`to_polar` onto a 2-D Cartesian grid of ``shape``.

    Cartesian coordinates with radius greater than ``r_max`` are assigned ``fill``
    rather than extrapolated.
    """
    polar_arr = np.asarray(polar, dtype=np.float64)
    if polar_arr.ndim != 2:
        raise ValueError(f"from_polar expects a 2-D polar array, got shape {polar_arr.shape!r}")
    n_r, n_theta = polar_arr.shape
    h, w = shape
    if center is None:
        center = ((h - 1) / 2.0, (w - 1) / 2.0)
    if r_max is None:
        r_max = min(center[0], center[1], h - 1 - center[0], w - 1 - center[1])

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    dy = yy - center[0]
    dx = xx - center[1]
    rr = np.hypot(dy, dx)
    tt = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)

    r_step = r_max / max(n_r - 1, 1) if r_max > 0.0 else 1.0
    r_idx = rr / r_step
    t_idx = tt / (2.0 * np.pi / n_theta)
    wrapped = np.concatenate([polar_arr, polar_arr[:, :1]], axis=1)
    out = ndimage.map_coordinates(wrapped, [r_idx, t_idx], order=1, mode="nearest")
    return np.where(rr <= r_max, out, fill)


def band_normal_axes(
    volume: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Estimate orthonormal ``(normal, tangent1, tangent2)`` from gradient covariance.

    The dominant eigenvector of the spatial-gradient outer-product covariance
    points across locally layered bands. For 2-D inputs ``tangent2`` is ``None``;
    for 3-D inputs ``(normal, tangent1, tangent2)`` forms a right-handed basis.
    """
    v = np.asarray(volume, dtype=np.float64)
    if v.ndim not in (2, 3):
        raise ValueError(f"band_normal_axes expects a 2-D or 3-D array, got {v.ndim}-D")
    grads = np.gradient(v)
    stack = np.stack([g.ravel() for g in grads], axis=0)
    cov = (stack @ stack.T) / stack.shape[1]
    vals, vecs = np.linalg.eigh(cov)
    normal = vecs[:, int(np.argmax(vals))]
    helper = np.eye(len(normal))[int(np.argmin(np.abs(normal)))]
    if len(normal) == 3:
        t1 = np.cross(normal, helper)
        t1 = t1 / (np.linalg.norm(t1) + 1e-30)
        t2: np.ndarray | None = np.cross(normal, t1)
    else:
        t1 = np.array([-normal[1], normal[0]], dtype=np.float64)
        t1 = t1 / (np.linalg.norm(t1) + 1e-30)
        t2 = None
    return normal, t1, t2


def band_aligned_gather(
    volume: np.ndarray,
    *,
    n_across: int | None = None,
    n_along: int | None = None,
    n_slices: int | None = None,
) -> np.ndarray:
    """Resample an inscribed 3-D subvolume onto ``(across_band, along_band, slice)`` axes."""
    v = np.asarray(volume, dtype=np.float64)
    if v.ndim != 3:
        raise ValueError(f"band_aligned_gather expects a 3-D volume, got {v.ndim}-D")
    normal, t1, t2 = band_normal_axes(v)
    assert t2 is not None
    shape = np.array(v.shape, dtype=np.float64)
    centre = (shape - 1.0) / 2.0
    half = float(np.min(shape)) / 2.0 / np.sqrt(3.0)

    n_across = n_across or max(2, int(2.0 * half))
    n_along = n_along or max(2, int(2.0 * half))
    n_slices = n_slices or max(2, int(2.0 * half))

    a = np.linspace(-half, half, n_across)[:, None, None]
    b = np.linspace(-half, half, n_along)[None, :, None]
    c = np.linspace(-half, half, n_slices)[None, None, :]
    coords = [centre[i] + a * normal[i] + b * t1[i] + c * t2[i] for i in range(3)]
    return ndimage.map_coordinates(v, coords, order=1, mode="nearest")
