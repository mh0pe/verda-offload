"""Portable oriented-slab extraction, Zarr v3 coalesced box reading, and layer diagnostics.

Provides scroll-agnostic CPU readers and geometric helpers that bridge 3D scan
volumes (in-memory arrays, ``vesuvius_core.scans.Scan``, or sharded Zarr v3
``.vcd3d.zarr`` stores) directly into :func:`wrap_clamped_tracer.trace_wrap_clamped`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import math
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, minimum_filter

PUBLIC_STORE_URL = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
_NONE_U64 = (1 << 64) - 1

RangeFetcher = Callable[[str, Optional[int], Optional[int]], Optional[bytes]]
Decompressor = Callable[[bytes, int], bytes | bytearray | memoryview | np.ndarray]


def rotate_axis_angle(
    vec: Sequence[float] | np.ndarray,
    axis: Sequence[float] | np.ndarray,
    deg: float,
) -> np.ndarray:
    """Rotate a 3D vector around ``axis`` by ``deg`` degrees (Rodrigues' formula)."""
    v = np.asarray(vec, dtype=np.float64)
    k = np.asarray(axis, dtype=np.float64)
    if v.shape != (3,) or k.shape != (3,):
        raise ValueError("vec and axis must be 3-element vectors")
    kn = float(np.linalg.norm(k))
    if kn <= 1e-12:
        raise ValueError("axis must be non-zero")
    k_unit = k / kn
    rad = math.radians(float(deg))
    ca = math.cos(rad)
    sa = math.sin(rad)
    return v * ca + np.cross(k_unit, v) * sa + k_unit * float(k_unit @ v) * (1.0 - ca)


def frame_from_normal(
    normal_zyx: Sequence[float] | np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct a right-handed orthonormal ``(u, v, w)`` frame in ``(z, y, x)`` order.

    ``w`` is the unit normal along ``normal_zyx``. ``u`` aligns with the ``+z``
    axis projected perpendicular to ``w`` (falling back to ``+y`` when ``|w_z| > 0.9``),
    and ``v = w x u`` completes the right-handed basis (``u x v = w``).
    """
    n = np.asarray(normal_zyx, dtype=np.float64)
    if n.shape != (3,):
        raise ValueError("normal_zyx must be a 3-element vector")
    nn = float(np.linalg.norm(n))
    if nn <= 1e-12:
        raise ValueError("normal_zyx must be non-zero")
    w = n / nn
    anchor = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(anchor @ w)) > 0.9:
        anchor = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = anchor - w * float(anchor @ w)
    u /= float(np.linalg.norm(u))
    v = np.cross(w, u)
    v /= float(np.linalg.norm(v))
    return u, v, w


def _validate_box_bounds(z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> Tuple[int, int, int, int, int, int]:
    iz0, iz1 = int(z0), int(z1)
    iy0, iy1 = int(y0), int(y1)
    ix0, ix1 = int(x0), int(x1)
    if iz1 < iz0 or iy1 < iy0 or ix1 < ix0:
        raise ValueError(
            f"Invalid half-open box bounds: [{iz0}:{iz1}, {iy0}:{iy1}, {ix0}:{ix1}]"
        )
    return iz0, iz1, iy0, iy1, ix0, ix1


class ArrayBoxReader:
    """In-memory 3D ``uint8`` volume reader with zero-padded out-of-bounds clamping."""

    def __init__(self, volume: np.ndarray) -> None:
        arr = np.asarray(volume)
        if arr.ndim != 3:
            raise ValueError(f"volume must be 3D, got shape {arr.shape}")
        if arr.dtype == np.uint8:
            self.volume = arr
        else:
            self.volume = np.asarray(np.clip(arr, 0, 255), dtype=np.uint8)
        self.shape: Tuple[int, int, int] = (
            int(self.volume.shape[0]),
            int(self.volume.shape[1]),
            int(self.volume.shape[2]),
        )

    def close(self) -> None:
        """No-op close hook matching remote/disk box readers."""

    def __enter__(self) -> ArrayBoxReader:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def read_box(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Return ``uint8`` subvolume over ``[z0:z1, y0:y1, x0:x1]`` with zero padding outside ``shape``."""
        iz0, iz1, iy0, iy1, ix0, ix1 = _validate_box_bounds(z0, z1, y0, y1, x0, x1)
        out = np.zeros((iz1 - iz0, iy1 - iy0, ix1 - ix0), dtype=np.uint8)
        if out.size == 0:
            return out
        Z, Y, X = self.shape
        z0c, z1c = max(0, iz0), min(Z, iz1)
        y0c, y1c = max(0, iy0), min(Y, iy1)
        x0c, x1c = max(0, ix0), min(X, ix1)
        if z1c > z0c and y1c > y0c and x1c > x0c:
            out[z0c - iz0 : z1c - iz0, y0c - iy0 : y1c - iy0, x0c - ix0 : x1c - ix0] = (
                self.volume[z0c:z1c, y0c:y1c, x0c:x1c]
            )
        return out


class ScanBoxReader:
    """Adapter wrapping :class:`vesuvius_core.scans.Scan` (or any ``.box(corner, size)`` object)."""

    def __init__(self, scan_or_path: Any, level: int = 0) -> None:
        self.level = int(level)
        if isinstance(scan_or_path, (str, os.PathLike)):
            from vesuvius_core.scans import Scan

            self.scan = Scan(os.fspath(scan_or_path), level=self.level)
        else:
            if not hasattr(scan_or_path, "box"):
                raise TypeError(
                    "scan_or_path must be a path or an object exposing .box(corner, size)"
                )
            self.scan = scan_or_path

        raw_shape = getattr(self.scan, "shape", None)
        self.shape: Optional[Tuple[int, int, int]] = (
            (int(raw_shape[0]), int(raw_shape[1]), int(raw_shape[2]))
            if raw_shape is not None
            else None
        )

    def forget(self) -> None:
        """Clear underlying scan chunk cache if supported."""
        forget_fn = getattr(self.scan, "forget", None)
        if callable(forget_fn):
            forget_fn()

    def close(self) -> None:
        """Release cached chunks on close."""
        self.forget()

    def __enter__(self) -> ScanBoxReader:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def read_box(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Read ``[z0:z1, y0:y1, x0:x1]`` as ``uint8`` with zero-padded bounds clamping."""
        iz0, iz1, iy0, iy1, ix0, ix1 = _validate_box_bounds(z0, z1, y0, y1, x0, x1)
        dz, dy, dx = iz1 - iz0, iy1 - iy0, ix1 - ix0
        if dz == 0 or dy == 0 or dx == 0:
            return np.zeros((dz, dy, dx), dtype=np.uint8)
        if self.shape is None:
            return np.asarray(self.scan.box((iz0, iy0, ix0), (dz, dy, dx)), dtype=np.uint8)

        Z, Y, X = self.shape
        out = np.zeros((dz, dy, dx), dtype=np.uint8)
        z0c, z1c = max(0, iz0), min(Z, iz1)
        y0c, y1c = max(0, iy0), min(Y, iy1)
        x0c, x1c = max(0, ix0), min(X, ix1)
        if z1c > z0c and y1c > y0c and x1c > x0c:
            sub = self.scan.box(
                (z0c, y0c, x0c),
                (z1c - z0c, y1c - y0c, x1c - x0c),
            )
            out[z0c - iz0 : z1c - iz0, y0c - iy0 : y1c - iy0, x0c - ix0 : x1c - ix0] = (
                np.asarray(sub, dtype=np.uint8)
            )
        return out


def coalesce_byte_spans(
    entries: Sequence[Tuple[Any, int, int]],
    max_gap_bytes: int = 262144,
) -> List[Tuple[int, int, List[Tuple[Any, int, int]]]]:
    """Sort ``(id, offset, length)`` items and merge spans separated by ``<= max_gap_bytes``.

    Returns a list of ``(span_start, span_end_exclusive, grouped_entries)`` tuples.
    """
    if max_gap_bytes < 0:
        raise ValueError("max_gap_bytes must be non-negative")
    valid = [(cid, int(off), int(ln)) for cid, off, ln in entries if int(ln) > 0]
    if not valid:
        return []
    valid.sort(key=lambda item: (item[1], item[2]))
    groups: List[Tuple[int, int, List[Tuple[Any, int, int]]]] = []
    i = 0
    n = len(valid)
    while i < n:
        s0 = valid[i][1]
        s1 = s0 + valid[i][2]
        j = i + 1
        while j < n and valid[j][1] <= s1 + max_gap_bytes:
            s1 = max(s1, valid[j][1] + valid[j][2])
            j += 1
        groups.append((s0, s1, valid[i:j]))
        i = j
    return groups


def _make_default_decompressor() -> Decompressor:
    """Create the default ``vc-delta3d`` chunk decompressor (shared library or Python package)."""
    lib_path = os.environ.get("VC_DELTA3D_LIB")
    if lib_path:
        fn = ctypes.CDLL(lib_path).vc_decompress
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
        fn.restype = ctypes.c_int

        def _ctypes_decompress(raw_bytes: bytes, out_bytes: int) -> bytes:
            dst = np.empty(out_bytes, dtype=np.uint8)
            rc = fn(raw_bytes, len(raw_bytes), dst.ctypes.data, out_bytes)
            if rc not in (1, out_bytes):
                raise ValueError(f"vc_decompress failed with return code {rc}")
            return dst.tobytes()

        return _ctypes_decompress

    from vc_delta3d import Delta3D

    codec = Delta3D()

    def _py_decompress(raw_bytes: bytes, out_bytes: int) -> bytes:
        decoded = bytes(codec.decode(raw_bytes))
        if len(decoded) != out_bytes:
            raise ValueError(
                f"vc_delta3d decoded {len(decoded)} bytes, expected {out_bytes}"
            )
        return decoded

    return _py_decompress


class CoalescedVcd3dBoxReader:
    """Zarr v3 ``.vcd3d.zarr`` reader with shard-index caching and coalesced range reads.

    Parameters
    ----------
    vol_url_or_path:
        Local directory path, ``https://`` URL, or relative public-store key pointing
        to a Zarr v3 ``sharding_indexed`` array level (or root group containing level ``0``).
    max_gap_bytes:
        Maximum byte gap between sorted inner chunks in the same shard that will be
        merged into a single byte-range request (default ``262144`` = 256 KiB).
    threads:
        Maximum worker threads used across distinct shards in :meth:`read_box`.
    range_fetcher:
        Optional callable ``range_fetcher(key, start, end) -> bytes`` where:
        - ``start=None, end=None`` fetches the full object,
        - ``start < 0, end=None`` fetches the last ``-start`` bytes,
        - ``start >= 0, end >= start`` fetches inclusive byte range ``[start, end]``.
    decompressor:
        Optional callable ``decompressor(raw_bytes, out_bytes) -> bytes | np.ndarray``
        decoding a single inner chunk into ``out_bytes`` ``uint8`` values. Defaults to
        ``vc_delta3d`` (or ``$VC_DELTA3D_LIB``).
    """

    def __init__(
        self,
        vol_url_or_path: str | os.PathLike[str],
        *,
        max_gap_bytes: int = 262144,
        threads: int = 4,
        range_fetcher: Optional[RangeFetcher] = None,
        decompressor: Optional[Decompressor] = None,
    ) -> None:
        if max_gap_bytes < 0:
            raise ValueError("max_gap_bytes must be non-negative")
        if threads < 1:
            raise ValueError("threads must be >= 1")

        raw_path = os.fspath(vol_url_or_path)
        if raw_path.startswith("file://"):
            raw_path = raw_path[len("file://") :]
        self.vol_path = raw_path.rstrip("/") or "/"
        self.max_gap_bytes = int(max_gap_bytes)
        self.threads = int(threads)
        self._is_local = (not self.vol_path.startswith(("http://", "https://"))) and (
            self.vol_path.startswith(("/", "./", "../")) or os.path.exists(self.vol_path)
        )
        self._range_fetcher: RangeFetcher = (
            range_fetcher if range_fetcher is not None else self._default_range_fetcher
        )
        self._decompressor: Optional[Decompressor] = decompressor
        self._lock = threading.Lock()
        self.pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=self.threads) if self.threads > 1 else None
        )

        self.bytes_fetched = 0
        self.requests_made = 0
        self.nonzero_chunks = 0

        zj_raw = self._fetch_range(f"{self.vol_path}/zarr.json", None, None)
        if not zj_raw:
            self.close()
            raise FileNotFoundError(f"Missing zarr.json at {self.vol_path}/zarr.json")
        zj = json.loads(zj_raw.decode("utf-8"))
        if zj.get("node_type") == "group" and "shape" not in zj:
            sub_path = f"{self.vol_path}/0"
            sub_raw = self._fetch_range(f"{sub_path}/zarr.json", None, None)
            if not sub_raw:
                self.close()
                raise FileNotFoundError(
                    f"Group zarr.json at {self.vol_path} has no level-0 zarr.json"
                )
            self.vol_path = sub_path
            zj = json.loads(sub_raw.decode("utf-8"))

        try:
            shape_raw = zj["shape"]
            shard_raw = zj["chunk_grid"]["configuration"]["chunk_shape"]
            sharding_cfg = next(
                c["configuration"]
                for c in zj.get("codecs", [])
                if isinstance(c, dict)
                and isinstance(c.get("configuration"), dict)
                and "chunk_shape" in c["configuration"]
            )
            chunk_raw = sharding_cfg["chunk_shape"]
        except (KeyError, StopIteration, TypeError) as exc:
            self.close()
            raise ValueError(f"Unsupported Zarr v3 sharded metadata at {self.vol_path}") from exc

        if len(shape_raw) != 3 or len(shard_raw) != 3 or len(chunk_raw) != 3:
            self.close()
            raise ValueError("Expected 3D Zarr v3 array, shard, and inner chunk shapes")

        self.shape: Tuple[int, int, int] = (int(shape_raw[0]), int(shape_raw[1]), int(shape_raw[2]))
        self.shard_shape: Tuple[int, int, int] = (
            int(shard_raw[0]),
            int(shard_raw[1]),
            int(shard_raw[2]),
        )
        self.chunk_shape: Tuple[int, int, int] = (
            int(chunk_raw[0]),
            int(chunk_raw[1]),
            int(chunk_raw[2]),
        )
        if any(c <= 0 or s <= 0 or s % c != 0 for s, c in zip(self.shard_shape, self.chunk_shape)):
            self.close()
            raise ValueError(
                f"Shard shape {self.shard_shape} must be a positive multiple of chunk shape {self.chunk_shape}"
            )

        self.grid_shape: Tuple[int, int, int] = (
            self.shard_shape[0] // self.chunk_shape[0],
            self.shard_shape[1] // self.chunk_shape[1],
            self.shard_shape[2] // self.chunk_shape[2],
        )
        self.shard_dim = self.shard_shape[0]
        self.chunk_dim = self.chunk_shape[0]
        self.r = self.grid_shape[0]
        self.index_location = str(sharding_cfg.get("index_location", "end"))
        n_inner = self.grid_shape[0] * self.grid_shape[1] * self.grid_shape[2]
        self.idx_len = 16 * n_inner + 4

        cke = zj.get("chunk_key_encoding", {})
        cke_name = cke.get("name", "default") if isinstance(cke, dict) else "default"
        cke_cfg = cke.get("configuration", {}) if isinstance(cke, dict) else {}
        self._key_sep = str(cke_cfg.get("separator", "/" if cke_name == "default" else "."))
        self._key_prefix = "c" if cke_name == "default" else ""

        self._idx_cache: Dict[Tuple[int, int, int], Optional[np.ndarray]] = {}
        self._chunk_cache: Dict[Tuple[int, int, int], np.ndarray] = {}

    def close(self) -> None:
        """Shut down internal worker pool."""
        if self.pool is not None:
            self.pool.shutdown(wait=False)
            self.pool = None

    def forget(self) -> None:
        """Clear cached decoded chunks (retaining tiny shard indices)."""
        with self._lock:
            self._chunk_cache.clear()

    def __enter__(self) -> CoalescedVcd3dBoxReader:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _shard_key(self, q: Tuple[int, int, int]) -> str:
        coords = self._key_sep.join(str(x) for x in q)
        if self._key_prefix:
            return f"{self.vol_path}/{self._key_prefix}{self._key_sep}{coords}"
        return f"{self.vol_path}/{coords}"

    def _default_range_fetcher(
        self, key: str, start: Optional[int], end: Optional[int]
    ) -> bytes:
        local_key = key[len("file://") :] if key.startswith("file://") else key
        if self._is_local or (
            not local_key.startswith(("http://", "https://"))
            and (local_key.startswith(("/", "./", "../")) or os.path.exists(local_key))
        ):
            if not os.path.isfile(local_key):
                return b""
            with open(local_key, "rb") as fh:
                if start is None and end is None:
                    return fh.read()
                if start is not None and start < 0:
                    fh.seek(0, os.SEEK_END)
                    fsize = fh.tell()
                    need = -int(start)
                    if fsize < need:
                        fh.seek(0)
                        return fh.read()
                    fh.seek(int(start), os.SEEK_END)
                    return fh.read(need)
                s0 = 0 if start is None else int(start)
                fh.seek(s0)
                if end is None:
                    return fh.read()
                return fh.read(int(end) - s0 + 1)

        url = (
            local_key
            if local_key.startswith(("http://", "https://"))
            else PUBLIC_STORE_URL + local_key.lstrip("/")
        )
        headers: Dict[str, str] = {}
        if start is not None and end is not None:
            headers["Range"] = f"bytes={int(start)}-{int(end)}"
        elif start is not None and start < 0:
            headers["Range"] = f"bytes={int(start)}"
        elif start is not None:
            headers["Range"] = f"bytes={int(start)}-"

        last_err: Optional[BaseException] = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=30) as resp:
                    return resp.read()
            except urllib.error.HTTPError as exc:
                if exc.code in (403, 404):
                    return b""
                last_err = exc
            except Exception as exc:
                last_err = exc
            if attempt < 2:
                time.sleep(0.1 * (2**attempt))
        raise IOError(f"Could not read byte range from {url}") from last_err

    def _fetch_range(
        self, key: str, start: Optional[int], end: Optional[int]
    ) -> bytes:
        raw = self._range_fetcher(key, start, end)
        buf = b"" if raw is None else bytes(raw)
        with self._lock:
            self.bytes_fetched += len(buf)
            self.requests_made += 1
        return buf

    def _get_decompressor(self) -> Decompressor:
        if self._decompressor is not None:
            return self._decompressor
        with self._lock:
            if self._decompressor is None:
                self._decompressor = _make_default_decompressor()
            return self._decompressor

    def _get_shard_index(self, q: Tuple[int, int, int]) -> Optional[np.ndarray]:
        with self._lock:
            if q in self._idx_cache:
                return self._idx_cache[q]
        key = self._shard_key(q)
        if self.index_location == "start":
            buf = self._fetch_range(key, 0, self.idx_len - 1)
        else:
            buf = self._fetch_range(key, -self.idx_len, None)
        if len(buf) != self.idx_len:
            with self._lock:
                self._idx_cache[q] = None
            return None
        rz, ry, rx = self.grid_shape
        arr = np.frombuffer(buf[:-4], dtype="<u8").reshape(rz, ry, rx, 2).copy()
        with self._lock:
            self._idx_cache[q] = arr
        return arr

    def _decode_chunk(self, raw_bytes: bytes) -> np.ndarray:
        cz, cy, cx = self.chunk_shape
        expected = cz * cy * cx
        dec = self._get_decompressor()(raw_bytes, expected)
        if isinstance(dec, np.ndarray):
            flat = np.asarray(dec, dtype=np.uint8).ravel()
        else:
            flat = np.frombuffer(dec, dtype=np.uint8)
        if flat.size != expected:
            raise ValueError(
                f"Decompressor returned {flat.size} bytes, expected {expected}"
            )
        arr = flat.reshape(cz, cy, cx).copy()
        if int(arr.max()) > 0:
            with self._lock:
                self.nonzero_chunks += 1
        return arr

    def _fetch_shard(
        self,
        item: Tuple[Tuple[int, int, int], List[Tuple[int, int, int]]],
    ) -> Dict[Tuple[int, int, int], np.ndarray]:
        q, clist = item
        out: Dict[Tuple[int, int, int], np.ndarray] = {}
        cz, cy, cx = self.chunk_shape
        rz, ry, rx = self.grid_shape
        idx = self._get_shard_index(q)
        if idx is None:
            for cid in clist:
                out[cid] = np.zeros((cz, cy, cx), dtype=np.uint8)
            return out

        ents: List[Tuple[Tuple[int, int, int], int, int]] = []
        for cid in clist:
            off = int(idx[cid[0] % rz, cid[1] % ry, cid[2] % rx, 0])
            ln = int(idx[cid[0] % rz, cid[1] % ry, cid[2] % rx, 1])
            if off == _NONE_U64 or ln == 0:
                out[cid] = np.zeros((cz, cy, cx), dtype=np.uint8)
            else:
                ents.append((cid, off, ln))

        if not ents:
            return out

        key = self._shard_key(q)
        for s0, s1, group in coalesce_byte_spans(ents, max_gap_bytes=self.max_gap_bytes):
            blob = self._fetch_range(key, s0, s1 - 1)
            need_len = s1 - s0
            if len(blob) < need_len:
                raise IOError(
                    f"Short byte-range read for {key} [{s0}, {s1 - 1}]: "
                    f"got {len(blob)} bytes, expected {need_len}"
                )
            for cid, off, ln in group:
                rel = off - s0
                out[cid] = self._decode_chunk(blob[rel : rel + ln])
        return out

    def read_box(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Read ``[z0:z1, y0:y1, x0:x1]`` as ``uint8`` using coalesced shard reads."""
        iz0, iz1, iy0, iy1, ix0, ix1 = _validate_box_bounds(z0, z1, y0, y1, x0, x1)
        out = np.zeros((iz1 - iz0, iy1 - iy0, ix1 - ix0), dtype=np.uint8)
        if out.size == 0:
            return out

        Z, Y, X = self.shape
        z0c, z1c = max(0, iz0), min(Z, iz1)
        y0c, y1c = max(0, iy0), min(Y, iy1)
        x0c, x1c = max(0, ix0), min(X, ix1)
        if z1c <= z0c or y1c <= y0c or x1c <= x0c:
            return out

        cz, cy, cx = self.chunk_shape
        rz, ry, rx = self.grid_shape
        cids = [
            (kz, ky, kx)
            for kz in range(z0c // cz, (z1c - 1) // cz + 1)
            for ky in range(y0c // cy, (y1c - 1) // cy + 1)
            for kx in range(x0c // cx, (x1c - 1) // cx + 1)
        ]

        with self._lock:
            missing = [c for c in cids if c not in self._chunk_cache]

        if missing:
            by_shard: Dict[Tuple[int, int, int], List[Tuple[int, int, int]]] = {}
            for c in missing:
                by_shard.setdefault((c[0] // rz, c[1] // ry, c[2] // rx), []).append(c)
            items = sorted(by_shard.items())
            if self.pool is not None and len(items) > 1:
                fetched = list(self.pool.map(self._fetch_shard, items))
            else:
                fetched = [self._fetch_shard(it) for it in items]
            with self._lock:
                for d_out in fetched:
                    self._chunk_cache.update(d_out)

        with self._lock:
            chunks = {c: self._chunk_cache[c] for c in cids}

        for kz, ky, kx in cids:
            ch = chunks[(kz, ky, kx)]
            bz0, bz1 = max(z0c, kz * cz), min(z1c, (kz + 1) * cz)
            by0, by1 = max(y0c, ky * cy), min(y1c, (ky + 1) * cy)
            bx0, bx1 = max(x0c, kx * cx), min(x1c, (kx + 1) * cx)
            out[bz0 - iz0 : bz1 - iz0, by0 - iy0 : by1 - iy0, bx0 - ix0 : bx1 - ix0] = ch[
                bz0 - kz * cz : bz1 - kz * cz,
                by0 - ky * cy : by1 - ky * cy,
                bx0 - kx * cx : bx1 - kx * cx,
            ]
        return out


def sample_oriented_slab(
    reader: Any,
    seed_zyx: Sequence[float] | np.ndarray,
    *,
    normal_zyx: Optional[Sequence[float] | np.ndarray] = None,
    frame: Optional[Tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray, Sequence[float] | np.ndarray]] = None,
    tilt_deg: Tuple[float, float] = (0.0, 0.0),
    u_coords: Optional[Sequence[float] | np.ndarray] = None,
    v_coords: Optional[Sequence[float] | np.ndarray] = None,
    d_coords: Optional[Sequence[float] | np.ndarray] = None,
    pad: int = 4,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Extract an oriented trilinear ``float32`` slab ``(H, W, D)`` around ``seed_zyx``.

    Computes the 8-corner padded axis-aligned bounding box in ``(z, y, x)`` space,
    fetches ``uint8`` voxels via ``reader.read_box(z0, z1, y0, y1, x0, x1)``, and
    samples ``(H, W, D)`` in 32-row strips with ``scipy.ndimage.map_coordinates``
    (``order=1, mode="constant", cval=0.0``), directly compatible with
    :func:`wrap_clamped_tracer.trace_wrap_clamped`.
    """
    if not hasattr(reader, "read_box"):
        raise TypeError("reader must expose read_box(z0, z1, y0, y1, x0, x1)")
    if normal_zyx is not None and frame is not None:
        raise ValueError("Specify at most one of normal_zyx or frame")
    if pad < 0:
        raise ValueError("pad must be non-negative")

    P0 = np.asarray(seed_zyx, dtype=np.float64)
    if P0.shape != (3,):
        raise ValueError("seed_zyx must be a 3-element vector")

    if frame is not None:
        if len(frame) != 3:
            raise ValueError("frame must be a 3-tuple of (u, v, w) vectors")
        u_ref = np.asarray(frame[0], dtype=np.float64)
        v_ref = np.asarray(frame[1], dtype=np.float64)
        w_ref = np.asarray(frame[2], dtype=np.float64)
        if u_ref.shape != (3,) or v_ref.shape != (3,) or w_ref.shape != (3,):
            raise ValueError("frame vectors u, v, w must each have shape (3,)")
        for name, vec in (("u", u_ref), ("v", v_ref), ("w", w_ref)):
            nrm = float(np.linalg.norm(vec))
            if nrm <= 1e-12:
                raise ValueError(f"frame vector {name} must be non-zero")
        u_ref = u_ref / float(np.linalg.norm(u_ref))
        v_ref = v_ref / float(np.linalg.norm(v_ref))
        w_ref = w_ref / float(np.linalg.norm(w_ref))
    elif normal_zyx is not None:
        u_ref, v_ref, w_ref = frame_from_normal(normal_zyx)
    else:
        u_ref, v_ref, w_ref = frame_from_normal(np.array([0.0, 0.0, 1.0], dtype=np.float64))

    t0_deg, t1_deg = float(tilt_deg[0]), float(tilt_deg[1])
    if t0_deg != 0.0 or t1_deg != 0.0:
        w_tilt = rotate_axis_angle(rotate_axis_angle(w_ref, v_ref, t0_deg), u_ref, t1_deg)
        w_tilt /= float(np.linalg.norm(w_tilt))
        u, v, w = frame_from_normal(w_tilt)
        if float(u @ u_ref) < 0.0:
            u = -u
            v = np.cross(w, u)
            v /= float(np.linalg.norm(v))
    else:
        u, v, w = u_ref.copy(), v_ref.copy(), w_ref.copy()

    ug = (
        np.arange(-64.0, 64.0 + 1.0, 4.0, dtype=np.float64)
        if u_coords is None
        else np.asarray(u_coords, dtype=np.float64)
    )
    vg = (
        np.arange(-64.0, 64.0 + 1.0, 4.0, dtype=np.float64)
        if v_coords is None
        else np.asarray(v_coords, dtype=np.float64)
    )
    dg = (
        np.arange(-24.0, 24.0 + 0.5, 1.0, dtype=np.float64)
        if d_coords is None
        else np.asarray(d_coords, dtype=np.float64)
    )
    for name, arr in (("u_coords", ug), ("v_coords", vg), ("d_coords", dg)):
        if arr.ndim != 1 or arr.size < 1:
            raise ValueError(f"{name} must be a non-empty 1D array")

    corners = np.array(
        [
            P0 + uu * u + vv * v + dd * w
            for uu in (float(ug.min()), float(ug.max()))
            for vv in (float(vg.min()), float(vg.max()))
            for dd in (float(dg.min()), float(dg.max()))
        ],
        dtype=np.float64,
    )
    pad_i = int(pad)
    z0, y0, x0 = (np.floor(corners.min(axis=0)).astype(int) - pad_i).tolist()
    z1, y1, x1 = (np.ceil(corners.max(axis=0)).astype(int) + pad_i + 1).tolist()

    t_fetch0 = time.perf_counter()
    box = reader.read_box(int(z0), int(z1), int(y0), int(y1), int(x0), int(x1))
    fetch_s = time.perf_counter() - t_fetch0
    box_mb = box.nbytes / (1024.0**2)

    H, W, D = ug.size, vg.size, dg.size
    slab = np.empty((H, W, D), dtype=np.float32)
    origin = np.array([z0, y0, x0], dtype=np.float64)
    P0_rel = P0 - origin

    t_samp0 = time.perf_counter()
    for i0 in range(0, H, 32):
        i1 = min(H, i0 + 32)
        uu = ug[i0:i1, None, None]
        vv = vg[None, :, None]
        dd = dg[None, None, :]
        cz = P0_rel[0] + uu * u[0] + vv * v[0] + dd * w[0]
        cy = P0_rel[1] + uu * u[1] + vv * v[1] + dd * w[1]
        cx = P0_rel[2] + uu * u[2] + vv * v[2] + dd * w[2]
        coords = np.stack([cz, cy, cx], axis=0)
        slab[i0:i1] = map_coordinates(box, coords, order=1, mode="constant", cval=0.0)
    sample_s = time.perf_counter() - t_samp0

    seed_yx = (int(np.argmin(np.abs(ug))), int(np.argmin(np.abs(vg))))
    info: Dict[str, Any] = {
        "seed_zyx": P0,
        "seed_yx": seed_yx,
        "u": u,
        "v": v,
        "w": w,
        "u_ref": u_ref,
        "v_ref": v_ref,
        "w_ref": w_ref,
        "tilt_deg": (t0_deg, t1_deg),
        "u_coords": ug,
        "v_coords": vg,
        "d_coords": dg,
        "bbox_zyx": (int(z0), int(z1), int(y0), int(y1), int(x0), int(x1)),
        "box_shape": tuple(int(s) for s in box.shape),
        "box_mb": float(box_mb),
        "fetch_s": float(fetch_s),
        "sample_s": float(sample_s),
        "pad": pad_i,
    }
    return slab, info


def _validate_dip_inputs(
    slab: np.ndarray,
    H_vox: np.ndarray,
    M: np.ndarray,
    d_coords: np.ndarray,
    step_uv_vox: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    slab_arr = np.asarray(slab, dtype=np.float32)
    if slab_arr.ndim != 3:
        raise ValueError("slab must be a 3D array of shape (H, W, D)")
    H, W, D = slab_arr.shape
    if H < 2 or W < 2 or D < 2:
        raise ValueError("slab dimensions (H, W, D) must each be >= 2")
    H_arr = np.asarray(H_vox, dtype=np.float64)
    M_arr = np.asarray(M, dtype=bool)
    if H_arr.shape != (H, W) or M_arr.shape != (H, W):
        raise ValueError("H_vox and M must have shape (H, W) matching slab[:2]")
    d_arr = np.asarray(d_coords, dtype=np.float64)
    if d_arr.ndim != 1 or d_arr.size != D:
        raise ValueError("d_coords must be a 1D array of length D")
    step_uv = float(step_uv_vox)
    if step_uv <= 0.0:
        raise ValueError("step_uv_vox must be positive")
    d0 = float(d_arr[0])
    step_d = float(d_arr[1] - d_arr[0])
    if abs(step_d) <= 1e-12:
        raise ValueError("d_coords spacing must be non-zero")
    return slab_arr, H_arr, M_arr, d0, step_d


def compute_dip_proxy(
    slab: np.ndarray,
    H_vox: np.ndarray,
    M: np.ndarray,
    d_coords: np.ndarray,
    step_uv_vox: float = 4.0,
) -> np.ndarray:
    """Estimate angle (degrees) between traced sheet normal and local smoothed CT gradient."""
    slab_arr, H_arr, M_arr, d0, step_d = _validate_dip_inputs(
        slab, H_vox, M, d_coords, step_uv_vox
    )
    H, W, D = slab_arr.shape
    dip = np.full((H, W), 60.0, dtype=np.float32)
    valid = M_arr & np.isfinite(H_arr)
    if not np.any(valid):
        return dip

    step_uv = float(step_uv_vox)
    s = gaussian_filter(slab_arr, sigma=(1.0, 1.0, 1.0))
    gu, gv, gd = np.gradient(s, step_uv, step_uv, step_d)
    hf = np.where(valid, H_arr, 0.0)
    hy, hx = np.gradient(hf, step_uv, step_uv)

    yy, xx = np.nonzero(valid)
    kk = np.clip(np.rint((H_arr[yy, xx] - d0) / step_d).astype(int), 0, D - 1)
    cu = gu[yy, xx, kk]
    cv = gv[yy, xx, kk]
    cd = gd[yy, xx, kk]
    cn = np.sqrt(cu * cu + cv * cv + cd * cd) + 1e-9
    sn = np.sqrt(hy[yy, xx] ** 2 + hx[yy, xx] ** 2 + 1.0)
    dot = np.abs((-hy[yy, xx] * cu - hx[yy, xx] * cv + cd) / (cn * sn))
    dot = np.clip(dot, 0.0, 1.0)
    dip[yy, xx] = np.degrees(np.arccos(dot)).astype(np.float32)
    return dip


def structure_tensor_along_layers(
    slab: np.ndarray,
    H_vox: np.ndarray,
    M: np.ndarray,
    d_coords: np.ndarray,
    step_uv_vox: float = 4.0,
) -> np.ndarray:
    """Estimate angle (degrees) between traced sheet normal and 3D structure-tensor normal.

    Unlike raw single-voxel gradient dip, the 3D structure tensor ``J = G(g g^T, sigma=2)``
    stays full-rank right on the ridge centerline of symmetric intensity peaks.
    """
    slab_arr, H_arr, M_arr, d0, step_d = _validate_dip_inputs(
        slab, H_vox, M, d_coords, step_uv_vox
    )
    H, W, D = slab_arr.shape
    dip = np.full((H, W), 60.0, dtype=np.float32)
    valid = M_arr & np.isfinite(H_arr)
    if not np.any(valid):
        return dip

    step_uv = float(step_uv_vox)
    s = gaussian_filter(slab_arr, sigma=(0.8, 0.8, 0.8))
    gu, gv, gd = np.gradient(s, step_uv, step_uv, step_d)
    Juu = gaussian_filter(gu * gu, sigma=2.0)
    Jvv = gaussian_filter(gv * gv, sigma=2.0)
    Jdd = gaussian_filter(gd * gd, sigma=2.0)
    Juv = gaussian_filter(gu * gv, sigma=2.0)
    Jud = gaussian_filter(gu * gd, sigma=2.0)
    Jvd = gaussian_filter(gv * gd, sigma=2.0)

    hf = np.where(valid, H_arr, 0.0)
    hy, hx = np.gradient(hf, step_uv, step_uv)
    yy, xx = np.nonzero(valid)
    kk = np.clip(np.rint((H_arr[yy, xx] - d0) / step_d).astype(int), 0, D - 1)

    J = np.empty((yy.size, 3, 3), dtype=np.float64)
    J[:, 0, 0] = Juu[yy, xx, kk]
    J[:, 0, 1] = J[:, 1, 0] = Juv[yy, xx, kk]
    J[:, 0, 2] = J[:, 2, 0] = Jud[yy, xx, kk]
    J[:, 1, 1] = Jvv[yy, xx, kk]
    J[:, 1, 2] = J[:, 2, 1] = Jvd[yy, xx, kk]
    J[:, 2, 2] = Jdd[yy, xx, kk]

    _, eigvecs = np.linalg.eigh(J)
    cn = eigvecs[:, :, 2]
    sn = np.stack([-hy[yy, xx], -hx[yy, xx], np.ones(yy.size, dtype=np.float64)], axis=-1)
    sn /= np.linalg.norm(sn, axis=-1, keepdims=True)
    dots = np.clip(np.abs(np.sum(cn * sn, axis=-1)), 0.0, 1.0)
    dip[yy, xx] = np.degrees(np.arccos(dots)).astype(np.float32)
    return dip


def build_film_radial_cutoff(
    film_pts: Optional[np.ndarray],
    axis: np.ndarray,
    z0: int,
    d_vol: int,
    z_bin: int = 16,
    margin_vx: float = 16.0,
) -> np.ndarray:
    """Compute per-``(z_bin, 360-deg)`` minimum wrapping-film radius minus ``margin_vx``.

    Returns a ``float32`` array of shape ``(ceil(d_vol / z_bin), 360)`` containing
    ``+inf`` in ``(z_bin, angle)`` sectors without wrapping-film points.
    """
    if d_vol <= 0 or z_bin <= 0:
        raise ValueError("d_vol and z_bin must be positive")
    ax = np.asarray(axis, dtype=np.float64)
    if ax.ndim != 2 or ax.shape[1] != 3 or ax.shape[0] < 1:
        raise ValueError("axis must have shape (N, 3) with N >= 1")
    if ax.shape[0] > 1 and np.any(np.diff(ax[:, 0]) < 0):
        ax = ax[np.argsort(ax[:, 0])]

    n_zb = (int(d_vol) + int(z_bin) - 1) // int(z_bin)
    r_cut = np.full((n_zb, 360), np.inf, dtype=np.float32)
    if film_pts is None:
        return r_cut
    pts = np.asarray(film_pts, dtype=np.float64)
    if pts.size == 0:
        return r_cut
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("film_pts must have shape (M, 3)")

    in_slab = (pts[:, 0] >= z0) & (pts[:, 0] < z0 + d_vol)
    if not np.any(in_slab):
        return r_cut

    f_in = pts[in_slab]
    cy_f = np.interp(f_in[:, 0], ax[:, 0], ax[:, 1])
    cx_f = np.interp(f_in[:, 0], ax[:, 0], ax[:, 2])
    rf = np.hypot(f_in[:, 1] - cy_f, f_in[:, 2] - cx_f).astype(np.float32)
    ang = np.mod(np.degrees(np.arctan2(f_in[:, 1] - cy_f, f_in[:, 2] - cx_f)), 360.0)
    ang_i = np.clip(ang.astype(np.int32), 0, 359)
    zb_i = np.clip(((f_in[:, 0] - z0) // z_bin).astype(np.int32), 0, n_zb - 1)
    np.minimum.at(r_cut, (zb_i, ang_i), rf - np.float32(margin_vx))
    r_cut = minimum_filter(r_cut, size=(1, 3), mode=("nearest", "wrap"))
    return r_cut


def apply_radial_film_mask_fast(
    vol: np.ndarray,
    r_cut: np.ndarray,
    axis: np.ndarray,
    z0: int,
    y0: int = 0,
    x0: int = 0,
    z_bin: int = 16,
    workers: int = 4,
) -> Tuple[int, int, int]:
    """Zero volume voxels at or beyond ``r_cut`` using one polar grid per ``z_bin``.

    Evaluates ``(angle, radius)`` once at the midpoint of each ``z_bin`` instead of
    recomputing ``arctan2``/``hypot`` on every slice. Modifies ``vol`` in place and
    returns ``(nz_before, nz_after, zeroed)``.
    """
    if vol.ndim != 3:
        raise ValueError("vol must be a 3D array")
    if z_bin <= 0:
        raise ValueError("z_bin must be positive")
    r_cut_arr = np.asarray(r_cut, dtype=np.float32)
    if r_cut_arr.ndim != 2 or r_cut_arr.shape[1] != 360 or r_cut_arr.shape[0] < 1:
        raise ValueError("r_cut must have shape (n_zb, 360) with n_zb >= 1")
    ax = np.asarray(axis, dtype=np.float64)
    if ax.ndim != 2 or ax.shape[1] != 3 or ax.shape[0] < 1:
        raise ValueError("axis must have shape (N, 3) with N >= 1")
    if ax.shape[0] > 1 and np.any(np.diff(ax[:, 0]) < 0):
        ax = ax[np.argsort(ax[:, 0])]

    d_vol, h_vol, w_vol = vol.shape
    if d_vol == 0 or h_vol == 0 or w_vol == 0:
        return 0, 0, 0

    yy_grid = np.arange(y0, y0 + h_vol, dtype=np.float32)[:, None]
    xx_grid = np.arange(x0, x0 + w_vol, dtype=np.float32)[None, :]
    n_zb = (d_vol + z_bin - 1) // z_bin

    def _do_bin(bi: int) -> Tuple[int, int, int]:
        za = bi * z_bin
        zb = min(d_vol, za + z_bin)
        sub = vol[za:zb]
        nz_b = int(np.count_nonzero(sub))
        if nz_b == 0:
            return 0, 0, 0
        rc_row = r_cut_arr[min(bi, r_cut_arr.shape[0] - 1)]
        if not np.any(np.isfinite(rc_row)):
            return nz_b, nz_b, 0
        z_mid = z0 + 0.5 * (za + zb - 1)
        cy_m = np.float32(np.interp(z_mid, ax[:, 0], ax[:, 1]))
        cx_m = np.float32(np.interp(z_mid, ax[:, 0], ax[:, 2]))
        dy = yy_grid - cy_m
        dx = xx_grid - cx_m
        ang_g = np.clip(
            np.mod(np.degrees(np.arctan2(dy, dx)), 360.0).astype(np.int32), 0, 359
        )
        cut_map = rc_row[ang_g]
        fin = np.isfinite(cut_map)
        if not np.any(fin):
            return nz_b, nz_b, 0
        drop = fin & (np.hypot(dy, dx) >= cut_map)
        if not np.any(drop):
            return nz_b, nz_b, 0
        zeroed = 0
        for zo in range(za, zb):
            sl = vol[zo]
            nz_sl_before = int(np.count_nonzero(sl))
            if nz_sl_before == 0:
                continue
            sl[drop] = 0
            nz_sl_after = int(np.count_nonzero(sl))
            zeroed += nz_sl_before - nz_sl_after
        return nz_b, nz_b - zeroed, zeroed

    if workers <= 1 or n_zb <= 1:
        res = [_do_bin(bi) for bi in range(n_zb)]
    else:
        with ThreadPoolExecutor(max_workers=min(int(workers), n_zb)) as ex:
            res = list(ex.map(_do_bin, range(n_zb)))
    nz_before = sum(x[0] for x in res)
    nz_after = sum(x[1] for x in res)
    zeroed = sum(x[2] for x in res)
    return nz_before, nz_after, zeroed
