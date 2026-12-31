"""Thin ctypes binding for native/libtps_v3.so (thin-plate-spline batch solver)."""
from __future__ import annotations

import ctypes as ct
from pathlib import Path
from typing import Optional

import numpy as np

_DEFAULT_SO = Path(__file__).resolve().parent.parent / "native" / "libtps_v3.so"
_LIB: Optional[ct.CDLL] = None


def _load(so_path: Optional[Path] = None) -> ct.CDLL:
    global _LIB
    path = Path(so_path) if so_path is not None else _DEFAULT_SO
    if _LIB is None or so_path is not None:
        lib = ct.CDLL(str(path))
        lib.tps_solve_batch.argtypes = [
            ct.c_void_p,  # dsysv callback
            ct.c_int32,   # n_b
            ct.c_int32,   # k
            ct.c_int32,   # s
            ct.c_void_p,  # A_y
            ct.c_void_p,  # A_x
            ct.c_void_p,  # X
            ct.c_void_p,  # b_y
            ct.c_void_p,  # b_x
            ct.c_void_p,  # idx
            ct.c_void_p,  # lut
            ct.c_int32,   # lut_max
            ct.c_double,  # sm
            ct.c_void_p,  # out
            ct.c_void_p,  # status
        ]
        lib.tps_solve_batch.restype = ct.c_int
        if so_path is None:
            _LIB = lib
        return lib
    return _LIB


def available(so_path: Optional[Path] = None) -> bool:
    try:
        _load(so_path)
        return True
    except OSError:
        return False


def tps_solve_batch(
    dsysv_ptr: int,
    a_y: np.ndarray,
    a_x: np.ndarray,
    x_vals: np.ndarray,
    b_y: np.ndarray,
    b_x: np.ndarray,
    idx: np.ndarray,
    lut: np.ndarray,
    smoothing: float = 0.0,
    so_path: Optional[Path] = None,
):
    """Run libtps_v3.so tps_solve_batch and return (ok_count, out, status)."""
    lib = _load(so_path)
    a_y = np.require(a_y, dtype=np.int64, requirements=["C", "A"])
    a_x = np.require(a_x, dtype=np.int64, requirements=["C", "A"])
    x_vals = np.require(x_vals, dtype=np.float64, requirements=["C", "A"])
    b_y = np.require(b_y, dtype=np.int64, requirements=["C", "A"])
    b_x = np.require(b_x, dtype=np.int64, requirements=["C", "A"])
    idx = np.require(idx, dtype=np.int64, requirements=["C", "A"])
    lut = np.require(lut, dtype=np.float64, requirements=["C", "A"])
    n_b, k = idx.shape
    s = x_vals.shape[1]
    out = np.empty((n_b, s), dtype=np.float64)
    status = np.empty((n_b,), dtype=np.int32)
    ok = lib.tps_solve_batch(
        ct.c_void_p(int(dsysv_ptr)),
        n_b,
        k,
        s,
        a_y.ctypes.data,
        a_x.ctypes.data,
        x_vals.ctypes.data,
        b_y.ctypes.data,
        b_x.ctypes.data,
        idx.ctypes.data,
        lut.ctypes.data,
        len(lut),
        float(smoothing),
        out.ctypes.data,
        status.ctypes.data,
    )
    return int(ok), out, status
