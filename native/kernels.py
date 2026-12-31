"""Native CPU operations for traces and scan layers."""
import ctypes as ct
from pathlib import Path

import numpy as np

library = Path(__file__).resolve().with_name("libjoin_native.so")
lib = ct.CDLL(str(library))
pointer, size = ct.c_void_p, ct.c_int64
lib.find_all_native.argtypes = [pointer, pointer, size, pointer, pointer]
lib.find_all_native.restype = None
lib.trilinear_sample_cpu_bounds.argtypes = (
    [pointer, size, size, size, pointer, pointer, pointer] + [size] * 8 + [pointer]
)
lib.trilinear_sample_cpu_bounds.restype = None


def _array(values, dtype):
    return np.require(values, dtype=dtype, requirements=["C", "A"])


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


def sample_layers(volume, points, normals, depths, *, origin=(0, 0, 0), limit=None):
    """Return uint8 layers of shape (len(depths), len(points)).

    Points and normals use local z, y, x coordinates. Origin and limit
    describe the tile's global offset and the volume's exclusive upper bound.
    """
    volume = np.asarray(volume)
    if volume.ndim != 3 or 0 in volume.shape or volume.dtype != np.uint8:
        raise ValueError("Volume must be a nonempty Z × Y × X array of uint8 voxels")
    volume = _array(volume, np.uint8)
    points, normals, depths = (_array(a, np.float64) for a in (points, normals, depths))
    if points.ndim != 2 or points.shape[1] != 3 or points.shape != normals.shape or depths.ndim != 1:
        raise ValueError("Points and normals must be matching N × 3 arrays, with a vector of depths")
    origin = tuple(int(v) for v in origin)
    limit = tuple(int(v) for v in limit) if limit is not None else tuple(
        a + b for a, b in zip(origin, volume.shape)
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
