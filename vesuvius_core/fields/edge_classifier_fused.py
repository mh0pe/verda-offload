"""Fused pure-NumPy N-D intensity-valley crossing-edge classification and sub-voxel parabolic refinement.

Classifies adjacent voxel-pair edges along each coordinate axis in ascending
axis-major C-order when the 1-D scanline descends into a local minimum at the
left endpoint ``i`` (``v[i] - v[i - 1] < 0``) and ascends or stays flat across
the edge ``(i, i + 1)`` (``v[i + 1] - v[i] >= 0``).

:func:`parabolic_valley_refinement_fused` fits a 3-point parabola through
``(v[i - 1], v[i], v[i + 1])`` in single-pass IEEE-754 ``float64`` vectorised
arithmetic (without FMA contraction or subnormal flushing) to refine both the
sub-voxel valley offset in ``[-0.5, 0.5]`` and the interpolated valley depth.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "parabolic_valley_refinement_fused",
    "parabolic_valley_refinement",
    "intensity_valley_edges",
    "intensity_valley_edges_depth_weighted",
]


def _sl(ndim: int, axis: int, lo: int, hi: int) -> tuple[slice, ...]:
    out = [slice(None)] * ndim
    out[axis] = slice(lo, hi)
    return tuple(out)


def _validate_volume(
    volume: np.ndarray,
    grid_shape: tuple[int, ...],
    caller: str,
) -> np.ndarray:
    volume_arr = np.asarray(volume)
    if not np.all(np.isfinite(volume_arr)):
        raise ValueError(
            f"{caller} refuses a volume containing NaN/Inf: non-finite inputs "
            "must not produce a fabricated crossing-edge classification"
        )
    shape_tuple = tuple(grid_shape)
    if tuple(volume_arr.shape) != shape_tuple:
        raise ValueError(f"volume shape {volume_arr.shape!r} != grid_shape {shape_tuple!r}")
    if len(shape_tuple) == 0 or any(dim < 1 for dim in shape_tuple):
        raise ValueError(
            f"{caller} requires non-empty positive grid_shape dimensions, got {shape_tuple!r}"
        )
    return volume_arr.astype(np.float64, copy=False)


def parabolic_valley_refinement_fused(
    volume: np.ndarray,
    grid_shape: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify local-minimum crossing edges and compute sub-voxel parabolic offset and depth.

    Parameters
    ----------
    volume : ndarray
        Finite N-D scalar intensity field matching ``grid_shape``.
    grid_shape : tuple[int, ...]
        Expected N-D grid shape (all dimensions ``>= 1``).

    Returns
    -------
    has_cross : 1-D bool ndarray
        Concatenated axis-major crossing flags (``size - 1`` edges along each axis).
    subvoxel_offset : 1-D float64 ndarray
        Fitted parabola minimum offset in ``[-0.5, 0.5]`` voxels relative to ``i``
        at marked edges, ``0.0`` elsewhere.
    parabolic_depth : 1-D float64 ndarray
        Symmetric depth ``0.5 * (v[i - 1] + v[i + 1]) - v_interp_min`` at marked
        edges, ``0.0`` elsewhere.
    """
    v64 = _validate_volume(volume, grid_shape, "parabolic_valley_refinement_fused")
    ndim = v64.ndim

    has_cross_axes: list[np.ndarray] = []
    offset_axes: list[np.ndarray] = []
    depth_axes: list[np.ndarray] = []

    with np.errstate(all="ignore"):
        for axis in range(ndim):
            size = v64.shape[axis]
            if size == 1:
                has_cross_axes.append(np.empty(0, dtype=np.bool_))
                offset_axes.append(np.empty(0, dtype=np.float64))
                depth_axes.append(np.empty(0, dtype=np.float64))
                continue

            f_minus = v64[_sl(ndim, axis, 0, size - 2)]
            f_zero = v64[_sl(ndim, axis, 1, size - 1)]
            f_plus = v64[_sl(ndim, axis, 2, size)]

            d_prev = np.subtract(f_zero, f_minus)
            d_next = np.subtract(f_plus, f_zero)
            valley_at_i = np.less(d_prev, 0.0) & np.greater_equal(d_next, 0.0)

            two_f0 = np.multiply(2.0, f_zero)
            denom = np.add(np.subtract(f_minus, two_f0), f_plus)
            safe_denom = np.where(np.not_equal(denom, 0.0), denom, 1.0)
            flank_difference = np.subtract(f_minus, f_plus)
            offset = np.clip(
                np.true_divide(np.multiply(0.5, flank_difference), safe_denom),
                -0.5,
                0.5,
            )
            correction = np.multiply(np.multiply(0.25, flank_difference), offset)
            f_interp_min = np.subtract(f_zero, correction)
            half_flanks = np.multiply(0.5, np.add(f_minus, f_plus))
            depth = np.subtract(half_flanks, f_interp_min)

            pad = [(0, 0)] * ndim
            pad[axis] = (1, 0)
            has_cross_axes.append(np.pad(valley_at_i, pad, constant_values=False).ravel())
            offset_axes.append(
                np.pad(np.where(valley_at_i, offset, 0.0), pad, constant_values=0.0).ravel()
            )
            depth_axes.append(
                np.pad(np.where(valley_at_i, depth, 0.0), pad, constant_values=0.0).ravel()
            )

    return (
        np.array(np.concatenate(has_cross_axes), dtype=np.bool_, copy=True),
        np.array(np.concatenate(offset_axes), dtype=np.float64, copy=True),
        np.array(np.concatenate(depth_axes), dtype=np.float64, copy=True),
    )


def parabolic_valley_refinement(
    volume: np.ndarray,
    grid_shape: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Alias for :func:`parabolic_valley_refinement_fused`."""
    return parabolic_valley_refinement_fused(volume, grid_shape)


def intensity_valley_edges(
    volume: np.ndarray,
    grid_shape: tuple[int, ...],
    periodic_axes: tuple[int, ...] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Classify local-minimum crossing edges with binary confidence ``1.0`` (supports ``periodic_axes``)."""
    v64 = _validate_volume(volume, grid_shape, "intensity_valley_edges")
    ndim = v64.ndim
    periodic_set = set(periodic_axes)
    if any(ax < 0 or ax >= ndim for ax in periodic_set):
        raise ValueError(f"periodic_axes {periodic_axes!r} out of range for {ndim}-D volume")

    has_cross_axes: list[np.ndarray] = []
    conf_axes: list[np.ndarray] = []

    with np.errstate(all="ignore"):
        for axis in range(ndim):
            size = v64.shape[axis]
            d = np.diff(v64, axis=axis)
            if size == 1:
                has_cross_axes.append(np.empty(0, dtype=np.bool_))
                conf_axes.append(np.empty(0, dtype=np.float64))
            else:
                d_head = d[_sl(ndim, axis, 0, size - 2)]
                d_tail = d[_sl(ndim, axis, 1, size - 1)]
                valley_inner = np.less(d_head, 0.0) & np.greater_equal(d_tail, 0.0)
                pad = [(0, 0)] * ndim
                pad[axis] = (1, 0)
                valley = np.pad(valley_inner, pad, constant_values=False)
                flat = valley.ravel()
                has_cross_axes.append(flat)
                conf_axes.append(flat.astype(np.float64))

            if axis in periodic_set:
                if size == 1:
                    wrap_shape = v64.shape[:axis] + v64.shape[axis + 1 :]
                    wrap_valley = np.zeros(wrap_shape, dtype=np.bool_)
                else:
                    d_wrap = np.subtract(
                        np.take(v64, 0, axis=axis),
                        np.take(v64, size - 1, axis=axis),
                    )
                    d_before_wrap = np.take(d, size - 2, axis=axis)
                    wrap_valley = np.less(d_before_wrap, 0.0) & np.greater_equal(d_wrap, 0.0)
                wrap_flat = wrap_valley.ravel()
                has_cross_axes.append(wrap_flat)
                conf_axes.append(wrap_flat.astype(np.float64))

    return (
        np.array(np.concatenate(has_cross_axes), dtype=np.bool_, copy=True),
        np.array(np.concatenate(conf_axes), dtype=np.float64, copy=True),
    )


def intensity_valley_edges_depth_weighted(
    volume: np.ndarray,
    grid_shape: tuple[int, ...],
    periodic_axes: tuple[int, ...] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Classify local-minimum crossing edges with normalized discrete depth-squared confidence."""
    if periodic_axes:
        raise NotImplementedError(
            "intensity_valley_edges_depth_weighted does not support non-empty periodic_axes"
        )
    v64 = _validate_volume(volume, grid_shape, "intensity_valley_edges_depth_weighted")
    ndim = v64.ndim

    has_cross_axes: list[np.ndarray] = []
    depth_axes: list[np.ndarray] = []

    with np.errstate(all="ignore"):
        for axis in range(ndim):
            size = v64.shape[axis]
            if size == 1:
                has_cross_axes.append(np.empty(0, dtype=np.bool_))
                depth_axes.append(np.empty(0, dtype=np.float64))
                continue
            d = np.diff(v64, axis=axis)
            d_head = d[_sl(ndim, axis, 0, size - 2)]
            d_tail = d[_sl(ndim, axis, 1, size - 1)]
            valley_inner = np.less(d_head, 0.0) & np.greater_equal(d_tail, 0.0)
            depth_inner = np.where(valley_inner, np.minimum(np.negative(d_head), d_tail), 0.0)
            pad = [(0, 0)] * ndim
            pad[axis] = (1, 0)
            has_cross_axes.append(np.pad(valley_inner, pad, constant_values=False).ravel())
            depth_axes.append(np.pad(depth_inner, pad, constant_values=0.0).ravel())

    has_cross = np.array(np.concatenate(has_cross_axes), dtype=np.bool_, copy=True)
    depth = np.array(np.concatenate(depth_axes), dtype=np.float64, copy=True)
    max_depth = float(depth.max()) if bool(depth.any()) else 0.0
    normalized = depth / max_depth if max_depth > 0.0 else depth
    conf_edge = np.asarray(normalized**2, dtype=np.float64)
    return has_cross, conf_edge
