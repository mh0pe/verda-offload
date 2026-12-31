"""Thin ctypes loader for native/libfast_search.so (shared with vesuvius-hunt-skill)."""
from __future__ import annotations

import ctypes as ct
from pathlib import Path
from typing import Optional

_DEFAULT_SO = Path(__file__).resolve().parent.parent / "native" / "libfast_search.so"


def load_lib(so_path: Optional[Path] = None) -> Optional[ct.CDLL]:
    path = Path(so_path) if so_path is not None else _DEFAULT_SO
    if not path.is_file():
        return None
    lib = ct.CDLL(str(path))
    ptr = ct.c_void_p
    lib.rowsum.argtypes = [ptr, ptr, ptr, ct.c_int, ct.c_int, ptr, ct.c_long, ct.c_long, ct.c_long, ptr]
    lib.rowsum.restype = None
    lib.widen.argtypes = [ptr, ct.c_long, ptr]
    lib.widen.restype = None
    lib.together.argtypes = [ptr, ptr, ct.c_long, ptr, ptr, ct.c_int, ct.c_long, ct.c_int, ct.c_int, ptr]
    lib.together.restype = None
    lib.top_and_sum.argtypes = [ptr, ct.c_long, ct.POINTER(ct.c_double)]
    lib.top_and_sum.restype = ct.c_float
    lib.atleast.argtypes = [ptr, ct.c_long, ct.c_float]
    lib.atleast.restype = ct.c_long
    return lib


def available(so_path: Optional[Path] = None) -> bool:
    try:
        return load_lib(so_path) is not None
    except OSError:
        return False
