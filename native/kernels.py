"""Native CPU operations for traces, spatial-hash neighbor lookups, and scan layers."""
import ctypes as ct
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

library = Path(__file__).resolve().with_name("libjoin_native.so")
lib = ct.CDLL(str(library))
pointer, size = ct.c_void_p, ct.c_int64
lib.find_all_native.argtypes = [pointer, pointer, size, pointer, pointer]
lib.find_all_native.restype = None
lib.trilinear_sample_cpu_bounds.argtypes = (
    [pointer, size, size, size, pointer, pointer, pointer] + [size] * 8 + [pointer]
)
lib.trilinear_sample_cpu_bounds.restype = None
lib.keys_cpu_f32.argtypes = [pointer, size, pointer]
lib.keys_cpu_f32.restype = None
lib.keys_cpu_f64.argtypes = [pointer, size, pointer]
lib.keys_cpu_f64.restype = None
lib.nearest_hash_cpu_f32.argtypes = [pointer, size, pointer, size, pointer, pointer, size, ct.c_double, pointer]
lib.nearest_hash_cpu_f32.restype = None
lib.nearest_hash_cpu.argtypes = [pointer, size, pointer, size, pointer, pointer, size, ct.c_double, pointer]
lib.nearest_hash_cpu.restype = None


def _array(values, dtype):
    return np.require(values, dtype=dtype, requirements=["C", "A"])


def _points(values, dtype):
    pts = _array(values, dtype)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("Points must be an N x 3 array of z, y, x coordinates")
    if pts.size and (not np.isfinite(pts).all() or pts.min() <= -(2**62) or pts.max() >= 2**62):
        raise ValueError("Coordinates must be finite and within (-2**62, 2**62)")
    return pts


def roots(parents, turn_offsets):
    """Resolve each parent chain and sum turn offsets along it."""
    parents, turn_offsets = (_array(a, np.int64) for a in (parents, turn_offsets))
    if parents.ndim != 1 or parents.shape != turn_offsets.shape:
        raise ValueError("Parent indices and offsets must be matching vectors")
    n = len(parents)
    if n and (parents.min() < 0 or parents.max() >= n):
        raise ValueError("A parent index lies outside the forest")
    root, offset = np.empty(n, np.int64), np.empty(n, np.int64)
    lib.find_all_native(parents.ctypes.data, turn_offsets.ctypes.data,
                        n, root.ctypes.data, offset.ctypes.data)
    if np.any(parents[root] != root):
        raise ValueError("Parent links contain a cycle")
    return root, offset


def cell_keys(points):
    """Return int64 8-voxel cell keys ((z//8)<<40 | (y//8)<<20 | (x//8)) for non-negative N x 3 points."""
    raw = np.asarray(points)
    dtype = np.float32 if raw.dtype == np.float32 else np.float64
    pts = _points(raw, dtype)
    out = np.empty(len(pts), np.int64)
    if len(pts):
        fn = lib.keys_cpu_f32 if dtype == np.float32 else lib.keys_cpu_f64
        fn(pts.ctypes.data, len(pts), out.ctypes.data)
    return out


def nearest_neighbors(queries, points, sorted_keys=None, sorted_indices=None, *, reach=5.5):
    """Find the closest index in points within reach for each query, or -1 if none.

    Coordinates are expected to be non-negative CT voxel coordinates.
    If sorted_keys and sorted_indices are omitted, they are built from cell_keys(points)
    using a stable sort. Searches the query's 8-voxel cell and its 26 neighbors.
    """
    q_raw, p_raw = np.asarray(queries), np.asarray(points)
    dtype = np.float32 if (q_raw.dtype == np.float32 and p_raw.dtype == np.float32) else np.float64
    q_arr, p_arr = _points(q_raw, dtype), _points(p_raw, dtype)
    reach = float(reach)
    if not np.isfinite(reach) or reach < 0:
        raise ValueError("reach must be finite and non-negative")
    if (sorted_keys is None) != (sorted_indices is None):
        raise ValueError("Provide both sorted_keys and sorted_indices, or neither")
    if sorted_keys is None:
        raw_keys = cell_keys(p_arr)
        order = np.argsort(raw_keys, kind="mergesort").astype(np.int64, copy=False)
        keys = _array(raw_keys[order], np.int64)
        idx = _array(order, np.int64)
    else:
        keys = _array(sorted_keys, np.int64)
        idx = _array(sorted_indices, np.int64)
        if keys.ndim != 1 or keys.shape != idx.shape:
            raise ValueError("sorted_keys and sorted_indices must be matching vectors")
        if idx.size and (idx.min() < 0 or idx.max() >= len(p_arr)):
            raise ValueError("Point index in sorted_indices lies outside points")
    out = np.full(len(q_arr), -1, np.int64)
    if len(q_arr) and len(keys):
        fn = lib.nearest_hash_cpu_f32 if dtype == np.float32 else lib.nearest_hash_cpu
        fn(q_arr.ctypes.data, len(q_arr), p_arr.ctypes.data, len(p_arr), keys.ctypes.data,
           idx.ctypes.data, len(keys), reach, out.ctypes.data)
    return out


def sample_layers(volume, points, normals, depths, *, origin=(0, 0, 0), limit=None,
                  allow_partial_boundary=False):
    """Return uint8 layers of shape (len(depths), len(points)).

    Points and normals use local z, y, x coordinates. Origin and limit
    describe the tile's global offset and the volume's exclusive upper bound.
    When limit is None and allow_partial_boundary is True, limit expands by 2 voxels
    per axis so boundary samples in [shape-1, shape) use the missing-corner fallback.
    """
    volume = np.asarray(volume)
    if volume.ndim != 3 or 0 in volume.shape or volume.dtype != np.uint8:
        raise ValueError("Volume must be a nonempty Z x Y x X array of uint8 voxels")
    volume = _array(volume, np.uint8)
    points, normals, depths = (_array(a, np.float64) for a in (points, normals, depths))
    if points.ndim != 2 or points.shape[1] != 3 or points.shape != normals.shape or depths.ndim != 1:
        raise ValueError("Points and normals must be matching N x 3 arrays, with a vector of depths")
    origin = tuple(int(v) for v in origin)
    pad = 2 if allow_partial_boundary else 0
    limit = tuple(int(v) for v in limit) if limit is not None else tuple(
        a + b + pad for a, b in zip(origin, volume.shape)
    )
    if len(origin) != 3 or len(limit) != 3 or any(
        a < 0 or a + b > c or c >= 2**53
        for a, b, c in zip(origin, volume.shape, limit)
    ):
        raise ValueError("The tile must lie inside the specified volume bounds")
    out = np.empty((len(depths), len(points)), np.uint8)
    lib.trilinear_sample_cpu_bounds(
        volume.ctypes.data, *volume.shape, points.ctypes.data, normals.ctypes.data,
        depths.ctypes.data, len(points), len(depths), *origin, *limit, out.ctypes.data
    )
    return out


cells = cell_keys


def nearest(queries, points, keys_sorted=None, idx_sorted=None, reach=5.5):
    """Compatibility alias matching cut-and-rejoin native_neighbors.nearest."""
    return nearest_neighbors(queries, points, keys_sorted, idx_sorted, reach=reach)
