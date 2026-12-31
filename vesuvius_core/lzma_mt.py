"""Thin ctypes wrapper for native/liblzma_mt.so (multi-threaded XZ compress/decompress)."""
from __future__ import annotations

import ctypes as ct
from pathlib import Path
from typing import Optional

_DEFAULT_SO = Path(__file__).resolve().parent.parent / "native" / "liblzma_mt.so"
_LIB: Optional[ct.CDLL] = None


def _load(so_path: Optional[Path] = None) -> ct.CDLL:
    global _LIB
    path = Path(so_path) if so_path is not None else _DEFAULT_SO
    if _LIB is None or so_path is not None:
        lib = ct.CDLL(str(path))
        lib.lzma_mt_compress.argtypes = [
            ct.c_char_p,
            ct.c_size_t,
            ct.POINTER(ct.c_void_p),
            ct.POINTER(ct.c_size_t),
            ct.c_uint32,
            ct.c_uint32,
            ct.c_uint64,
        ]
        lib.lzma_mt_compress.restype = ct.c_int
        lib.lzma_mt_decompress.argtypes = [
            ct.c_char_p,
            ct.c_size_t,
            ct.POINTER(ct.c_void_p),
            ct.POINTER(ct.c_size_t),
            ct.c_uint32,
        ]
        lib.lzma_mt_decompress.restype = ct.c_int
        lib.lzma_mt_free.argtypes = [ct.c_void_p]
        lib.lzma_mt_free.restype = None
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


def compress(
    data: bytes,
    preset: int = 3,
    threads: int = 0,
    block_size: int = 0,
    so_path: Optional[Path] = None,
) -> bytes:
    """Compress bytes into an XZ stream using liblzma_mt.so."""
    lib = _load(so_path)
    out_ptr = ct.c_void_p()
    out_len = ct.c_size_t(0)
    rc = lib.lzma_mt_compress(
        data,
        len(data),
        ct.byref(out_ptr),
        ct.byref(out_len),
        int(preset),
        int(threads),
        int(block_size),
    )
    if rc != 0:
        raise RuntimeError(f"lzma_mt_compress failed with code {rc}")
    try:
        return ct.string_at(out_ptr, out_len.value) if out_len.value else b""
    finally:
        if out_ptr.value:
            lib.lzma_mt_free(out_ptr)


def decompress(data: bytes, threads: int = 0, so_path: Optional[Path] = None) -> bytes:
    """Decompress an XZ stream using liblzma_mt.so."""
    lib = _load(so_path)
    out_ptr = ct.c_void_p()
    out_len = ct.c_size_t(0)
    rc = lib.lzma_mt_decompress(
        data,
        len(data),
        ct.byref(out_ptr),
        ct.byref(out_len),
        int(threads),
    )
    if rc != 0:
        raise RuntimeError(f"lzma_mt_decompress failed with code {rc}")
    try:
        return ct.string_at(out_ptr, out_len.value) if out_len.value else b""
    finally:
        if out_ptr.value:
            lib.lzma_mt_free(out_ptr)
