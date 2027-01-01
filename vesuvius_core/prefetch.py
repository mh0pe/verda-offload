#!/usr/bin/env python3
"""Multi-node sparse .vcd3d.zarr shard prefetcher for /mnt/shared_ct + local-first SharedDiskFeed.

Architecture:
  - Multiple fetch nodes (e.g. exp-a2-fetch-1..4) run this script with --shard-idx i/N
    to pull disjoint coalesced byte ranges from S3 into a shared NVMe_Shared NFSv4.2 mount
    (/mnt/shared_ct) using atomic .tmp -> os.replace writes.
  - GPU/CPU consumers instantiate SharedDiskFeed (drop-in for cardcut.Feed / FeedFast):
    checks /mnt/shared_ct FIRST via pread() + vc_decompress() (libvcd.so / feed.so),
    falling back to S3 on cache misses unless offline_only is enabled.

On-disk layout (lock-free, safe for concurrent writers on disjoint regions of the same shard):
  <cache_dir>/v1/<safe_name>_<sha16>/
    meta.json
    zarr.json (or .zarray)
    c/<qz>/<qy>/<qx>/
      index.bin                         # immutable trailing shard index (r^3*16 + 4 bytes)
      <off0:012d>_<off1:012d>.seg       # exact S3 shard byte range [off0, off1)
    raw/<cz>_<cy>_<cx>.bin              # Zarr v2 uncompressed raw chunks (how=2)
"""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import ctypes
import glob
import hashlib
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.parse
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HOST = "vesuvius-challenge-open-data.s3.amazonaws.com"
NONE_U64 = (1 << 64) - 1
CACHE_SCHEMA = "v1"
TMP_PREFIX = ".tmp."
SEG_RE = re.compile(r"^(\d{12})_(\d{12})\.seg$")

DEFAULT_CACHE_DIR = "/mnt/shared_ct"
DEFAULT_FEED_SO_CANDIDATES = tuple(
    dict.fromkeys(
        p
        for p in (
            os.environ.get("FEED_SO_DEFAULT", ""),
            "/work/vesuvius/libfeed_fast.so",
            "/work/kit_opt_stage/feed.so",
            "/tmp/kit_kit15b200_opt/feed.so",
            os.path.join(os.environ.get("TMPDIR", "/tmp"), "feed.so"),
        )
        if p
    )
)
DEFAULT_VCD_SO_CANDIDATES = tuple(
    dict.fromkeys(
        p
        for p in (
            os.environ.get("VCD_SO_DEFAULT", ""),
            "/work/vesuvius/libvcd.so",
            "/work/kit_opt_stage/feed.so",
            "/tmp/kit_kit15b200_opt/feed.so",
            os.path.join(os.environ.get("TMPDIR", "/tmp"), "libvcd.so"),
        )
        if p
    )
)

_P = ctypes.c_void_p
_I = ctypes.c_int
_N = ctypes.c_int64
_SZ = ctypes.c_size_t


def _find_ca_cert() -> str:
    cands = [os.environ.get("SSL_CERT_FILE"), "/etc/ssl/certs/ca-certificates.crt"]
    certifi = sys.modules.get("certifi")
    if certifi is not None:
        try:
            cands.append(certifi.where())
        except Exception:
            pass
    for c in cands:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError("No CA certificate bundle found")


def resolve_feed_so(override: Optional[str] = None) -> str:
    cands: List[str] = []
    if override:
        cands.append(override)
    env_so = os.environ.get("FEED_SO")
    if env_so:
        cands.append(env_so)
    cands.extend(DEFAULT_FEED_SO_CANDIDATES)
    required = ("feed_new", "feed_get", "feed_count", "feed_end", "feed_keep", "feed_kept")
    errs = []
    for p in cands:
        if not p or not os.path.isfile(p):
            continue
        try:
            lib = ctypes.CDLL(p)
            if all(hasattr(lib, s) for s in required):
                return p
            errs.append(f"{p}: missing symbols")
        except OSError as exc:
            errs.append(f"{p}: {exc}")
    raise FileNotFoundError(f"No compatible feed .so found in {cands}: {errs}")


def resolve_vcd_decompress(override: Optional[str] = None) -> Tuple[ctypes.CDLL, str]:
    cands: List[str] = []
    if override:
        cands.append(override)
    env_so = os.environ.get("VCD_SO")
    if env_so:
        cands.append(env_so)
    cands.extend(DEFAULT_VCD_SO_CANDIDATES)
    errs = []
    for p in cands:
        if not p or not os.path.isfile(p):
            continue
        try:
            lib = ctypes.CDLL(p)
            if hasattr(lib, "vc_decompress"):
                fn = lib.vc_decompress
                fn.restype = _I
                fn.argtypes = [_P, _SZ, _P, _SZ]
                return lib, p
            errs.append(f"{p}: no vc_decompress")
        except OSError as exc:
            errs.append(f"{p}: {exc}")
    raise FileNotFoundError(f"No library exporting vc_decompress found in {cands}: {errs}")


def vol_cache_id(vol_path: str) -> str:
    clean = vol_path.strip("/")
    h = hashlib.sha256(clean.encode("utf-8")).hexdigest()[:16]
    parts = [p for p in clean.split("/") if p]
    head = parts[0] if parts else "vol"
    tail = parts[-1] if len(parts) > 1 else "0"
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", f"{head}__{tail}")[:48]
    return f"{safe}_{h}"


def vol_cache_dir(cache_dir: str, vol_path: str) -> str:
    return os.path.join(cache_dir, CACHE_SCHEMA, vol_cache_id(vol_path))


def shard_cache_dir(cache_dir: str, key: str) -> Optional[str]:
    """Map S3 key '<vol>/c/<qz>/<qy>/<qx>' -> '<cache_dir>/v1/<vol_id>/c/<qz>/<qy>/<qx>'."""
    k = key.strip("/")
    marker = "/c/"
    pos = k.rfind(marker)
    if pos < 0:
        return None
    vol = k[:pos]
    rest = k[pos + len(marker) :]
    segs = rest.split("/")
    if len(segs) != 3:
        return None
    return os.path.join(vol_cache_dir(cache_dir, vol), "c", segs[0], segs[1], segs[2])


def raw_v2_cache_path(cache_dir: str, key: str) -> Optional[str]:
    """Map S3 key '<vol>/<chunk_spec>' -> '<cache_dir>/v1/<vol_id>/raw/<chunk_spec_safe>.bin'."""
    k = key.strip("/")
    if "/" not in k:
        return None
    vol, leaf = k.rsplit("/", 1)
    safe_leaf = re.sub(r"[^A-Za-z0-9._-]", "_", leaf)
    return os.path.join(vol_cache_dir(cache_dir, vol), "raw", safe_leaf + ".bin")


_TMP_SEQ = 0
_TMP_LOCK = threading.Lock()
_HOSTNAME = socket.gethostname()


def atomic_write_bytes(target_path: str, data: bytes | memoryview, fsync: bool = False) -> None:
    """Write data atomically via temp file in the same directory + os.replace()."""
    global _TMP_SEQ
    parent = os.path.dirname(target_path)
    os.makedirs(parent, exist_ok=True)
    with _TMP_LOCK:
        _TMP_SEQ += 1
        seq = _TMP_SEQ
    tmp = os.path.join(parent, f"{TMP_PREFIX}{_HOSTNAME}.{os.getpid()}.{threading.get_ident()}.{seq}")
    fd = -1
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        mv = memoryview(data)
        total = len(mv)
        written = 0
        while written < total:
            n = os.write(fd, mv[written:])
            if n <= 0:
                raise OSError(f"Short write to {tmp}: {written}/{total}")
            written += n
        if fsync:
            os.fsync(fd)
        # Never retry close after an error: the OS may already have reused the number.
        finished, fd = fd, -1
        os.close(finished)
        os.replace(tmp, target_path)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_json(target_path: str, obj: dict) -> None:
    atomic_write_bytes(target_path, json.dumps(obj, sort_keys=True, indent=2).encode("utf-8"))


class _RawS3Feed:
    """Minimal ctypes wrapper over libfeed_fast.so / feed.so for raw range GETs (how=0)."""

    def __init__(
        self,
        threads: int = 128,
        feed_so: Optional[str] = None,
        keep_gb: float = 0.0,
        keep_name: str = "/dev/shm/shared_ct_keep",
    ):
        self.so_path = resolve_feed_so(feed_so)
        self.l = ctypes.CDLL(self.so_path)
        l = self.l
        l.feed_new.restype = _P
        l.feed_new.argtypes = [ctypes.c_char_p, ctypes.c_char_p, _I, ctypes.c_char_p, _I, ctypes.c_char_p, _I]
        l.feed_get.restype = _I
        l.feed_get.argtypes = [_P, _I, _I] + [_P] * 10 + [ctypes.c_char_p, _I]
        l.feed_count.restype = None
        l.feed_count.argtypes = [_P, _P]
        l.feed_end.restype = None
        l.feed_end.argtypes = [_P]
        l.feed_keep.restype = _N
        l.feed_keep.argtypes = [_P, _N, ctypes.c_char_p]
        l.feed_kept.restype = None
        l.feed_kept.argtypes = [_P, _P]

        u = urllib.parse.urlparse(os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or "")
        ca = _find_ca_cert()
        err = ctypes.create_string_buffer(300)
        self.h = l.feed_new(
            HOST.encode(),
            (u.hostname or "").encode(),
            u.port or 0,
            ca.encode(),
            int(threads),
            err,
            300,
        )
        if not self.h:
            raise OSError(f"feed_new failed ({self.so_path}): {err.value.decode(errors='replace')}")
        self.memory_bytes = 0
        if keep_gb > 0:
            self.memory_bytes = int(l.feed_keep(self.h, int(keep_gb * 1e9), keep_name.encode()))

    def get(self, keys, a, b, how, first, parts, off, ln, size, to_ptrs) -> np.ndarray:
        n = len(keys)
        if n == 0:
            return np.zeros(0, dtype="i8")
        got = np.zeros(n, dtype="i8")
        K = (ctypes.c_char_p * n)(*[k.encode() if isinstance(k, str) else k for k in keys])
        A = [np.ascontiguousarray(x, dtype="i8") for x in (a, b, first, parts, off, ln, size)]
        to_arr = np.ascontiguousarray(to_ptrs, dtype="u8")
        err = ctypes.create_string_buffer(400)
        rc = self.l.feed_get(
            self.h,
            n,
            int(how),
            K,
            *[x.ctypes.data for x in A],
            to_arr.ctypes.data,
            got.ctypes.data,
            err,
            400,
        )
        if rc != 0:
            raise OSError(f"feed_get(how={how}, n={n}) failed: {err.value.decode(errors='replace')}")
        return got

    def raw(self, req: Sequence[Tuple[str, int, int]], room: int) -> List[Optional[bytes]]:
        if not req:
            return []
        n = len(req)
        q = np.empty((n, room), dtype="u1")
        to_ptrs = q.ctypes.data + np.arange(n, dtype="u8") * np.uint64(room)
        g = self.get(
            [r[0] for r in req],
            [r[1] for r in req],
            [r[2] for r in req],
            0,
            np.arange(n, dtype="i8"),
            np.ones(n, dtype="i8"),
            np.zeros(n, dtype="i8"),
            np.zeros(n, dtype="i8"),
            np.full(n, room, dtype="i8"),
            to_ptrs,
        )
        return [None if k < 0 else q[i, : int(k)].tobytes() for i, k in enumerate(g)]

    def raw_ranges_into(self, req: Sequence[Tuple[str, int, int]], rooms: Sequence[int], dst_ptrs: Sequence[int]) -> np.ndarray:
        n = len(req)
        if n == 0:
            return np.zeros(0, dtype="i8")
        return self.get(
            [r[0] for r in req],
            [r[1] for r in req],
            [r[2] for r in req],
            0,
            np.arange(n, dtype="i8"),
            np.ones(n, dtype="i8"),
            np.zeros(n, dtype="i8"),
            np.zeros(n, dtype="i8"),
            np.asarray(rooms, dtype="i8"),
            np.asarray(dst_ptrs, dtype="u8"),
        )

    def count(self) -> Dict[str, int]:
        o = np.zeros(12, dtype="i8")
        self.l.feed_count(self.h, o.ctypes.data)
        self.l.feed_kept(self.h, o[6:].ctypes.data)
        return {
            "bytes": int(o[0]),
            "retries": int(o[1]),
            "connections": int(o[2]),
            "fetch_us": int(o[3]),
            "unpack_us": int(o[4]),
            "addresses": int(o[5]),
            "keep_hits": int(o[6]),
            "keep_bytes": int(o[7]),
        }

    def close(self) -> None:
        if getattr(self, "h", None):
            self.l.feed_end(self.h)
            self.h = None


class _FdCache:
    """Keep at most max_fds reusable descriptors plus any retired readers.

    A read holds its descriptor across all pread calls, including short reads.
    Eviction, drop and close remove it from the LRU immediately. Only the last
    reader may close a retired descriptor. No filesystem I/O holds the lock.
    """

    def __init__(self, max_fds: int = 256):
        self.max_fds = max(1, int(max_fds))
        self._lock = threading.Lock()
        self._fds: "collections.OrderedDict[str, int]" = collections.OrderedDict()
        self._readers: "collections.Counter[int]" = collections.Counter()
        self._closed = False

    def pread(self, path: str, nbytes: int, offset: int) -> bytes:
        fd = self._acquire(path)
        complete = False
        try:
            chunks = []
            rem = nbytes
            pos = offset
            while rem > 0:
                b = os.pread(fd, rem, pos)
                if not b:
                    break
                chunks.append(b)
                rem -= len(b)
                pos += len(b)
            complete = rem == 0
            return b"".join(chunks) if len(chunks) != 1 else chunks[0]
        finally:
            self._release(path, fd, complete)

    @staticmethod
    def _close_fd(fd: int) -> None:
        try:
            os.close(fd)
        except OSError:
            pass

    def _acquire(self, path: str) -> int:
        with self._lock:
            if self._closed:
                raise ValueError("read from closed descriptor cache")
            fd = self._fds.get(path)
            if fd is not None:
                self._fds.move_to_end(path)
                self._readers[fd] += 1
                return fd

        # Open outside the lock so NFS requests can proceed concurrently.
        new_fd = os.open(path, os.O_RDONLY)
        discard = None
        with self._lock:
            fd = self._fds.get(path)
            if fd is not None:
                self._fds.move_to_end(path)
                discard = new_fd
            else:
                fd = new_fd
                # A read already in progress can finish after close(), but
                # must not repopulate the cache.
                if not self._closed:
                    self._fds[path] = fd
                    if len(self._fds) > self.max_fds:
                        _, old = self._fds.popitem(last=False)
                        if not self._readers[old]:
                            discard = old
            self._readers[fd] += 1
        if discard is not None:
            self._close_fd(discard)
        return fd

    def _release(self, path: str, fd: int, complete: bool) -> None:
        with self._lock:
            # A failed or truncated read must not evict a newer file at path.
            if not complete and self._fds.get(path) == fd:
                del self._fds[path]
            self._readers[fd] -= 1
            if self._readers[fd]:
                return
            del self._readers[fd]
            if self._fds.get(path) == fd:
                return
        self._close_fd(fd)

    def drop(self, path: str) -> None:
        with self._lock:
            fd = self._fds.pop(path, None)
            if fd is None or self._readers[fd]:
                return
        self._close_fd(fd)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            idle = [fd for fd in self._fds.values() if not self._readers[fd]]
            self._fds.clear()
        for fd in idle:
            self._close_fd(fd)


class _ShardSegIndex:
    """Short-TTL cache mapping shard directory -> sorted list of (off0, off1, seg_path)."""

    def __init__(self, ttl_s: float = 2.0):
        self.ttl_s = float(ttl_s)
        self._lock = threading.Lock()
        self._cache: Dict[str, Tuple[float, List[Tuple[int, int, str]]]] = {}

    def lookup_range(self, sdir: str, start: int, end: int) -> Optional[Tuple[int, int, str]]:
        segs = self._get(sdir)
        for off0, off1, path in segs:
            if off0 <= start and end <= off1:
                return (off0, off1, path)
        return None

    def invalidate(self, sdir: str) -> None:
        with self._lock:
            self._cache.pop(sdir, None)

    def _get(self, sdir: str) -> List[Tuple[int, int, str]]:
        now = time.monotonic()
        with self._lock:
            hit = self._cache.get(sdir)
            if hit is not None and (now - hit[0]) < self.ttl_s:
                return hit[1]
        segs: List[Tuple[int, int, str]] = []
        try:
            with os.scandir(sdir) as it:
                for entry in it:
                    name = entry.name
                    if not name.endswith(".seg"):
                        continue
                    m = SEG_RE.match(name)
                    if m:
                        segs.append((int(m.group(1)), int(m.group(2)), entry.path))
        except OSError:
            segs = []
        segs.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        with self._lock:
            self._cache[sdir] = (now, segs)
        return segs


class SharedDiskFeed:
    """Local-first drop-in Feed checking /mnt/shared_ct before falling back to S3.

    API matches cardcut.Feed / FeedFast:
      .get(keys, a, b, how, first, parts, off, ln, size, to) -> np.ndarray(i8)
      .raw(req, room) -> List[Optional[bytes]]
      .count() -> Dict[str, int]
      .stats_ext() -> Dict[str, int]
      .close() -> None
    """

    def __init__(
        self,
        cache_dir: str = DEFAULT_CACHE_DIR,
        threads: int = 128,
        memory: Optional[float] = 0.0,
        name: Optional[str] = None,
        feed_so: Optional[str] = None,
        vcd_so: Optional[str] = None,
        unpack_threads: int = 16,
        seg_ttl_s: float = 2.0,
        write_through: bool = False,
        offline_only: bool = False,
        fallback_feed: Optional[object] = None,
    ):
        self.cache_dir = os.path.abspath(cache_dir)
        self.threads = int(threads)
        self.memory_gb = float(memory or 0.0)
        self.keep_name = name or f"/dev/shm/shared_ct_keep_{os.getuid()}"
        self.feed_so = feed_so
        self.write_through = bool(write_through)
        self.offline_only = bool(offline_only)
        self._fallback = fallback_feed
        self._owns_fallback = fallback_feed is None
        self._fb_lock = threading.Lock()

        self._vcd_lib, self.vcd_so_path = resolve_vcd_decompress(vcd_so)
        self._vc_decompress = self._vcd_lib.vc_decompress
        self._fds = _FdCache(max_fds=256)
        self._seg_idx = _ShardSegIndex(ttl_s=seg_ttl_s)
        self._unpack_threads = max(1, int(unpack_threads))
        self._pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=self._unpack_threads) if self._unpack_threads > 1 else None
        )

        self._stat_lock = threading.Lock()
        self.disk_hits = 0
        self.disk_bytes = 0
        self.disk_misses = 0
        self.disk_read_us = 0
        self.disk_unpack_us = 0
        self.s3_fallback_calls = 0

    def _get_fallback(self):
        if self.offline_only:
            raise FileNotFoundError("SharedDiskFeed offline_only=True encountered a cache miss")
        fb = self._fallback
        if fb is not None:
            return fb
        with self._fb_lock:
            if self._fallback is None:
                self._fallback = _RawS3Feed(
                    threads=self.threads,
                    feed_so=self.feed_so,
                    keep_gb=self.memory_gb,
                    keep_name=self.keep_name,
                )
            return self._fallback

    def _add_stats(self, hits=0, dbytes=0, misses=0, read_us=0, unpack_us=0, fb_calls=0):
        with self._stat_lock:
            self.disk_hits += hits
            self.disk_bytes += dbytes
            self.disk_misses += misses
            self.disk_read_us += read_us
            self.disk_unpack_us += unpack_us
            self.s3_fallback_calls += fb_calls

    def _read_seg_bytes(self, sdir: str, start: int, end: int) -> Optional[bytes]:
        hit = self._seg_idx.lookup_range(sdir, start, end)
        if hit is None:
            return None
        off0, off1, path = hit
        nbytes = end - start
        try:
            data = self._fds.pread(path, nbytes, start - off0)
        except OSError:
            self._seg_idx.invalidate(sdir)
            return None
        if len(data) != nbytes:
            self._seg_idx.invalidate(sdir)
            return None
        return data

    def _read_raw_disk(self, key: str, a: int, b: int) -> Optional[bytes]:
        k = key.strip("/")
        # 1) Metadata files (zarr.json / .zarray)
        if k.endswith("/zarr.json") or k.endswith("/.zarray"):
            vol, fname = k.rsplit("/", 1)
            p = os.path.join(vol_cache_dir(self.cache_dir, vol), fname)
            if os.path.isfile(p):
                try:
                    with open(p, "rb") as f:
                        return f.read()
                except OSError:
                    return None
            return None
        # 2) Shard index tail (a < 0, b == 0)
        sdir = shard_cache_dir(self.cache_dir, k)
        if sdir is not None:
            if a < 0 and b == 0:
                idx_p = os.path.join(sdir, "index.bin")
                if os.path.isfile(idx_p):
                    try:
                        with open(idx_p, "rb") as f:
                            raw = f.read()
                        want = -a
                        if len(raw) >= want:
                            return raw[-want:]
                    except OSError:
                        return None
                return None
            if a >= 0 and b > a:
                return self._read_seg_bytes(sdir, a, b)
        # 3) Raw v2 chunk file
        if a == 0 and b == 0:
            rp = raw_v2_cache_path(self.cache_dir, k)
            if rp and os.path.isfile(rp):
                try:
                    with open(rp, "rb") as f:
                        return f.read()
                except OSError:
                    return None
        return None

    def get(self, keys, a, b, how, first, parts, off, ln, size, to) -> np.ndarray:
        n = len(keys)
        got = np.zeros(n, dtype="i8")
        if n == 0:
            return got
        how_i = int(how)
        a_arr = np.asarray(a, dtype="i8")
        b_arr = np.asarray(b, dtype="i8")
        first_arr = np.asarray(first, dtype="i8")
        parts_arr = np.asarray(parts, dtype="i8")
        off_arr = np.asarray(off, dtype="i8")
        ln_arr = np.asarray(ln, dtype="i8")
        size_arr = np.asarray(size, dtype="i8")
        to_arr = np.asarray(to, dtype="u8")

        if how_i == 0:
            miss_idx: List[int] = []
            d_hits = d_bytes = d_rus = 0
            for i in range(n):
                t0 = time.perf_counter_ns()
                d = self._read_raw_disk(keys[i], int(a_arr[i]), int(b_arr[i]))
                d_rus += (time.perf_counter_ns() - t0) // 1000
                if d is not None:
                    p = int(first_arr[i])
                    room = int(size_arr[p])
                    if len(d) <= room:
                        ctypes.memmove(int(to_arr[p]), d, len(d))
                        got[i] = len(d)
                        d_hits += 1
                        d_bytes += len(d)
                        continue
                miss_idx.append(i)
            self._add_stats(hits=d_hits, dbytes=d_bytes, misses=len(miss_idx), read_us=d_rus, fb_calls=1 if miss_idx else 0)
            if miss_idx:
                fb = self._get_fallback()
                m_keys = [keys[i] for i in miss_idx]
                m_a = a_arr[miss_idx]
                m_b = b_arr[miss_idx]
                m_sz = np.array([int(size_arr[int(first_arr[i])]) for i in miss_idx], dtype="i8")
                m_to = np.array([int(to_arr[int(first_arr[i])]) for i in miss_idx], dtype="u8")
                m_got = fb.get(
                    m_keys, m_a, m_b, 0,
                    np.arange(len(miss_idx), dtype="i8"),
                    np.ones(len(miss_idx), dtype="i8"),
                    np.zeros(len(miss_idx), dtype="i8"),
                    np.zeros(len(miss_idx), dtype="i8"),
                    m_sz, m_to,
                )
                for j, i in enumerate(miss_idx):
                    got[i] = m_got[j]
            return got

        if how_i == 2:
            miss_idx = []
            d_hits = d_bytes = d_rus = 0
            for i in range(n):
                t0 = time.perf_counter_ns()
                d = self._read_raw_disk(keys[i], 0, 0)
                d_rus += (time.perf_counter_ns() - t0) // 1000
                p = int(first_arr[i])
                want = int(size_arr[p])
                if d is not None and len(d) == want:
                    ctypes.memmove(int(to_arr[p]), d, want)
                    got[i] = want
                    d_hits += 1
                    d_bytes += want
                else:
                    miss_idx.append(i)
            self._add_stats(hits=d_hits, dbytes=d_bytes, misses=len(miss_idx), read_us=d_rus, fb_calls=1 if miss_idx else 0)
            if miss_idx:
                fb = self._get_fallback()
                m_keys = [keys[i] for i in miss_idx]
                m_z = np.zeros(len(miss_idx), dtype="i8")
                m_sz = np.array([int(size_arr[int(first_arr[i])]) for i in miss_idx], dtype="i8")
                m_to = np.array([int(to_arr[int(first_arr[i])]) for i in miss_idx], dtype="u8")
                m_got = fb.get(
                    m_keys, m_z, m_z, 2,
                    np.arange(len(miss_idx), dtype="i8"),
                    np.ones(len(miss_idx), dtype="i8"),
                    m_z, m_z, m_sz, m_to,
                )
                for j, i in enumerate(miss_idx):
                    got[i] = m_got[j]
                    if self.write_through and m_got[j] == int(m_sz[j]):
                        rp = raw_v2_cache_path(self.cache_dir, keys[i])
                        if rp:
                            buf = (ctypes.c_char * int(m_sz[j])).from_address(int(m_to[j]))
                            atomic_write_bytes(rp, bytes(buf))
            return got

        if how_i != 1:
            raise ValueError(f"Unsupported how={how_i}")

        # how == 1 (vcd3d sharded): read coalesced hits from /mnt/shared_ct .seg files via pread,
        # unpack with vc_decompress (multi-threaded), and forward ONLY misses to S3.
        hit_tasks: List[Tuple[bytes, int, int, int, int]] = []  # (seg_bytes, rel_off, comp_len, dst_ptr, dst_sz)
        miss_reqs: List[Tuple[str, int, int, int, int, int]] = []  # (key, abs_off, comp_len, dst_ptr, dst_sz, orig_i)
        d_hits = d_bytes = d_rus = 0
        # Keep segment bytes grouped per contiguous run in the same .seg file to minimize pread RPCs.
        seg_req_groups: Dict[str, List[Tuple[int, int, int, int, int, int]]] = collections.defaultdict(list)
        # Map (seg_path) -> list of (abs_start, abs_end, seg_off0, dst_ptr, dst_sz, orig_i, key)

        for i in range(n):
            key = keys[i]
            sdir = shard_cache_dir(self.cache_dir, key)
            base_a = int(a_arr[i])
            p0 = int(first_arr[i])
            cnt = int(parts_arr[i])
            for r in range(p0, p0 + cnt):
                r_off = base_a + int(off_arr[r])
                r_len = int(ln_arr[r])
                r_end = r_off + r_len
                r_dst = int(to_arr[r])
                r_sz = int(size_arr[r])
                seg = self._seg_idx.lookup_range(sdir, r_off, r_end) if sdir is not None else None
                if seg is not None:
                    off0, _off1, seg_path = seg
                    seg_req_groups[seg_path].append((r_off, r_end, off0, r_dst, r_sz, i))
                else:
                    miss_reqs.append((key, r_off, r_len, r_dst, r_sz, i))

        # Read each segment's coalesced spans in one pread() per contiguous run (or gap <= 64 KiB).
        t_r0 = time.perf_counter_ns()
        if seg_req_groups:
            def _read_group(item: Tuple[str, List[Tuple[int, int, int, int, int, int]]]):
                seg_path, items = item
                items.sort(key=lambda x: x[0])
                local_tasks: List[Tuple[bytes, int, int, int, int, int]] = []
                local_bytes = 0
                local_fail: List[Tuple[int, int, int, int, int]] = []
                run_s = 0
                while run_s < len(items):
                    run_start = items[run_s][0]
                    run_end = items[run_s][1]
                    seg_off0 = items[run_s][2]
                    run_e = run_s + 1
                    while run_e < len(items) and items[run_e][0] <= run_end + 65536:
                        if items[run_e][1] > run_end:
                            run_end = items[run_e][1]
                        run_e += 1
                    need = run_end - run_start
                    try:
                        blob = self._fds.pread(seg_path, need, run_start - seg_off0)
                    except OSError:
                        blob = b""
                    if len(blob) != need:
                        for j in range(run_s, run_e):
                            ro, re_, _o0, rd, rs, oi = items[j]
                            local_fail.append((ro, re_ - ro, rd, rs, oi))
                    else:
                        local_bytes += need
                        for j in range(run_s, run_e):
                            ro, re_, _o0, rd, rs, oi = items[j]
                            local_tasks.append((blob, ro - run_start, re_ - ro, rd, rs, oi))
                    run_s = run_e
                return seg_path, local_tasks, local_bytes, local_fail

            groups = list(seg_req_groups.items())
            if self._pool is not None and len(groups) > 1:
                results = list(self._pool.map(_read_group, groups))
            else:
                results = [_read_group(g) for g in groups]

            for seg_path, ltasks, lbytes, lfail in results:
                d_bytes += lbytes
                for blob, rel, clen, rd, rs, _oi in ltasks:
                    hit_tasks.append((blob, rel, clen, rd, rs))
                    d_hits += 1
                if lfail:
                    self._seg_idx.invalidate(os.path.dirname(seg_path))
                    for ro, clen, rd, rs, oi in lfail:
                        miss_reqs.append((keys[oi], ro, clen, rd, rs, oi))
        d_rus = (time.perf_counter_ns() - t_r0) // 1000

        # Parallel vc_decompress for all disk hits.
        t_u0 = time.perf_counter_ns()
        if hit_tasks:
            vc = self._vc_decompress
            _py_bytes_ptr = ctypes.pythonapi.PyBytes_AsString
            _py_bytes_ptr.restype = _P
            _py_bytes_ptr.argtypes = [ctypes.py_object]

            def _dec_batch(batch: List[Tuple[bytes, int, int, int, int]]) -> List[int]:
                bad: List[int] = []
                for idx_b, (blob, rel, clen, dst_ptr, dst_sz) in enumerate(batch):
                    base_ptr = _py_bytes_ptr(blob)
                    if not base_ptr:
                        bad.append(idx_b)
                        continue
                    ok = vc(ctypes.c_void_p(base_ptr + rel), clen, ctypes.c_void_p(dst_ptr), dst_sz)
                    if not ok:
                        bad.append(idx_b)
                return bad

            if self._pool is not None and len(hit_tasks) >= 8:
                stride = max(4, (len(hit_tasks) + self._unpack_threads - 1) // self._unpack_threads)
                slices = [hit_tasks[k : k + stride] for k in range(0, len(hit_tasks), stride)]
                bads = list(self._pool.map(_dec_batch, slices))
                bad_count = sum(len(b) for b in bads)
            else:
                bad_count = len(_dec_batch(hit_tasks))
            if bad_count > 0:
                raise IOError(f"SharedDiskFeed: {bad_count} cached vcd3d chunks failed vc_decompress")
        d_uus = (time.perf_counter_ns() - t_u0) // 1000

        # Record stats and handle any S3 misses cleanly.
        self._add_stats(
            hits=d_hits,
            dbytes=d_bytes,
            misses=len(miss_reqs),
            read_us=d_rus,
            unpack_us=d_uus,
            fb_calls=1 if miss_reqs else 0,
        )
        if miss_reqs:
            fb = self._get_fallback()
            miss_reqs.sort(key=lambda x: (x[0], x[1]))
            m = len(miss_reqs)
            m_keys_all = [x[0] for x in miss_reqs]
            m_off_abs = np.array([x[1] for x in miss_reqs], dtype="i8")
            m_ln = np.array([x[2] for x in miss_reqs], dtype="i8")
            m_to = np.array([x[3] for x in miss_reqs], dtype="u8")
            m_sz = np.array([x[4] for x in miss_reqs], dtype="i8")
            new = np.ones(m, dtype=bool)
            if m > 1:
                same_k = np.array([m_keys_all[j] == m_keys_all[j - 1] for j in range(1, m)], dtype=bool)
                contig = m_off_abs[1:] == (m_off_abs[:-1] + m_ln[:-1])
                new[1:] = (~same_k) | (~contig)
                idx = np.arange(m, dtype="i8")
                run = idx - np.maximum.accumulate(np.where(new, idx, 0))
                new |= (run % 16) == 0
            f_idx = np.nonzero(new)[0].astype("i8")
            cnt = np.diff(np.append(f_idx, m)).astype("i8")
            l_idx = f_idx + cnt - 1
            rep_of = np.repeat(m_off_abs[f_idx], cnt)
            f_keys = [m_keys_all[int(j)] for j in f_idx.tolist()]
            fb.get(
                f_keys,
                m_off_abs[f_idx],
                m_off_abs[l_idx] + m_ln[l_idx],
                1,
                f_idx,
                cnt,
                m_off_abs - rep_of,
                m_ln,
                m_sz,
                m_to,
            )
        return got

    def raw(self, req: Sequence[Tuple[str, int, int]], room: int) -> List[Optional[bytes]]:
        if not req:
            return []
        n = len(req)
        q = np.empty((n, room), dtype="u1")
        g = self.get(
            [r[0] for r in req],
            [r[1] for r in req],
            [r[2] for r in req],
            0,
            np.arange(n, dtype="i8"),
            np.ones(n, dtype="i8"),
            np.zeros(n, dtype="i8"),
            np.zeros(n, dtype="i8"),
            np.full(n, room, dtype="i8"),
            q.ctypes.data + np.arange(n, dtype="u8") * np.uint64(room),
        )
        return [None if k < 0 else q[i, : int(k)].tobytes() for i, k in enumerate(g)]

    def count(self) -> Dict[str, int]:
        fb = self._fallback.count() if self._fallback is not None else {}
        with self._stat_lock:
            return {
                "bytes": int(fb.get("bytes", 0)),
                "disk_bytes": int(self.disk_bytes),
                "disk_hits": int(self.disk_hits),
                "disk_misses": int(self.disk_misses),
                "disk_read_us": int(self.disk_read_us),
                "disk_unpack_us": int(self.disk_unpack_us),
                "s3_fallback_calls": int(self.s3_fallback_calls),
                "tried again": int(fb.get("retries", 0)),
                "connections": int(fb.get("connections", 0)),
                "fetch processor us": int(fb.get("fetch_us", 0)),
                "unpack processor us": int(fb.get("unpack_us", 0)),
            }

    def stats_ext(self) -> Dict[str, int]:
        return self.count()

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        self._fds.close()
        if self._owns_fallback and self._fallback is not None:
            self._fallback.close()
            self._fallback = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Metadata & Box Planning
# ---------------------------------------------------------------------------

def _parse_v3_meta(meta: dict) -> Tuple[Tuple[int, int, int], int, int, int, int]:
    sh = tuple(int(x) for x in meta["shape"])
    S = int(meta["chunk_grid"]["configuration"]["chunk_shape"][0])
    codec_cfg = meta["codecs"][0]["configuration"]
    c = int(codec_cfg["chunk_shape"][0])
    r = S // c
    idx_len = (r ** 3) * 16 + 4
    return sh, S, c, r, idx_len


def parse_box(box_str: str) -> Tuple[slice, slice, slice]:
    parts = [p.strip() for p in box_str.split(",")]
    if len(parts) != 3:
        raise ValueError(f"--box must be z0:z1,y0:y1,x0:x1, got {box_str!r}")
    out = []
    for p in parts:
        ab = p.split(":")
        if len(ab) != 2:
            raise ValueError(f"Invalid range {p!r}")
        a, b = int(ab[0]), int(ab[1])
        if b <= a:
            raise ValueError(f"Empty/inverted range {p!r}")
        out.append(slice(a, b))
    return out[0], out[1], out[2]


def chunks_for_box(sh: Sequence[int], c: int, box: Tuple[slice, slice, slice]) -> List[Tuple[int, int, int]]:
    ranges = []
    for i, sl in enumerate(box):
        lo = max(0, int(sl.start))
        hi = min(int(sh[i]), int(sl.stop))
        if hi <= lo:
            return []
        ranges.append(range(lo // c, (hi - 1) // c + 1))
    return [(cz, cy, cx) for cz in ranges[0] for cy in ranges[1] for cx in ranges[2]]


def parse_shard_spec(spec: Optional[str]) -> Tuple[int, int]:
    if not spec:
        return 0, 1
    parts = spec.split("/")
    if len(parts) != 2:
        raise ValueError(f"--shard-idx must be i/N, got {spec!r}")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or not (0 <= idx < total):
        raise ValueError(f"Invalid --shard-idx {spec!r}")
    return idx, total


class CachedVolumeMeta:
    """Resolve Zarr v3/v2 metadata & shard indices, persisting both into /mnt/shared_ct."""

    def __init__(self, path: str, feed: _RawS3Feed, cache_dir: str):
        self.requested_path = path.strip("/")
        self.feed = feed
        self.cache_dir = cache_dir
        self.ix: Dict[Tuple[int, int, int], Optional[np.ndarray]] = {}
        self.lock = threading.Lock()

        # Check disk first for zarr.json or .zarray.
        vdir = vol_cache_dir(cache_dir, self.requested_path)
        zj_p = os.path.join(vdir, "zarr.json")
        if os.path.isfile(zj_p):
            meta = json.loads(open(zj_p, "rb").read())
            self._init_v3(self.requested_path, meta)
            return
        zm = feed.raw([(self.requested_path + "/zarr.json", 0, 0)], 1 << 16)[0]
        if zm is not None:
            meta = json.loads(zm)
            self._init_v3(self.requested_path, meta)
            atomic_write_bytes(zj_p, zm)
            self._write_meta_json()
            return

        # Fallback Zarr v2
        v2m = feed.raw([(self.requested_path + "/.zarray", 0, 0)], 1 << 16)[0]
        if v2m is None:
            raise FileNotFoundError(f"Neither zarr.json nor .zarray found at {self.requested_path}")
        m = json.loads(v2m)
        if "-masked.zarr/" in self.requested_path and "vctomo" not in self.requested_path:
            d, lv = self.requested_path.rsplit("/", 1)
            pk = d.replace("-masked.zarr", "-masked-fast-q1-c64-v0.3.2.vcd3d.zarr") + "/" + lv
            pk_raw = feed.raw([(pk + "/zarr.json", 0, 0)], 1 << 16)[0]
            if pk_raw is not None:
                z = json.loads(pk_raw)
                k = z["codecs"][0]
                g = k["configuration"]
                if (
                    tuple(z["shape"]) == tuple(m["shape"])
                    and z["data_type"] == "uint8"
                    and not z.get("fill_value", 0)
                    and k["name"] == "sharding_indexed"
                    and g["chunk_shape"] == [64] * 3
                    and g["index_location"] == "end"
                    and g["codecs"][1]["name"] == "vc-delta3d"
                ):
                    self._init_v3(pk, z)
                    atomic_write_bytes(os.path.join(vol_cache_dir(cache_dir, pk), "zarr.json"), pk_raw)
                    self._write_meta_json()
                    return

        self.v3 = False
        self.path = self.requested_path
        self.sh = tuple(int(x) for x in m["shape"])
        self.c = int(m["chunks"][0])
        self.sep = m.get("dimension_separator", ".")
        self.raw_v2 = (m.get("compressor") is None) and (not m.get("filters"))
        self.S = self.c
        self.r = 1
        self.idx_len = 0
        atomic_write_bytes(os.path.join(vol_cache_dir(cache_dir, self.path), ".zarray"), v2m)
        self._write_meta_json()

    def _init_v3(self, pk_path: str, meta: dict) -> None:
        self.v3 = True
        self.path = pk_path
        self.sh, self.S, self.c, self.r, self.idx_len = _parse_v3_meta(meta)
        self.raw_v2 = False
        self.sep = "/"

    def _write_meta_json(self) -> None:
        atomic_write_json(
            os.path.join(vol_cache_dir(self.cache_dir, self.path), "meta.json"),
            {
                "schema": CACHE_SCHEMA,
                "volume": self.path,
                "requested_volume": self.requested_path,
                "v3": self.v3,
                "raw_v2": self.raw_v2,
                "shape": list(self.sh),
                "shard_dim": self.S,
                "chunk_dim": self.c,
                "ratio": self.r,
                "idx_len": self.idx_len,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        )

    def ensure_indices(self, qs: Sequence[Tuple[int, int, int]]) -> None:
        if not self.v3 or not qs:
            return
        need_s3: List[Tuple[int, int, int]] = []
        vdir = vol_cache_dir(self.cache_dir, self.path)
        with self.lock:
            for q in dict.fromkeys(qs):
                if q in self.ix:
                    continue
                idx_p = os.path.join(vdir, "c", str(q[0]), str(q[1]), str(q[2]), "index.bin")
                if os.path.isfile(idx_p):
                    try:
                        b = open(idx_p, "rb").read()
                        if len(b) == self.idx_len:
                            self.ix[q] = np.frombuffer(b[:-4], "<u8").reshape(self.r, self.r, self.r, 2)
                            continue
                    except OSError:
                        pass
                need_s3.append(q)
        if need_s3:
            keys = [(f"{self.path}/c/{q[0]}/{q[1]}/{q[2]}", -self.idx_len, 0) for q in need_s3]
            data = self.feed.raw(keys, self.idx_len)
            loaded: Dict[Tuple[int, int, int], Optional[np.ndarray]] = {}
            for q, b in zip(need_s3, data):
                if b is None:
                    loaded[q] = None
                else:
                    if len(b) != self.idx_len:
                        raise IOError(f"Truncated shard index {self.path} {q}: {len(b)} != {self.idx_len}")
                    idx_p = os.path.join(vdir, "c", str(q[0]), str(q[1]), str(q[2]), "index.bin")
                    if not os.path.isfile(idx_p):
                        atomic_write_bytes(idx_p, b)
                    loaded[q] = np.frombuffer(b[:-4], "<u8").reshape(self.r, self.r, self.r, 2)
            with self.lock:
                self.ix.update(loaded)


# ---------------------------------------------------------------------------
# Segment Planning & Parallel Prefetch
# ---------------------------------------------------------------------------

def _seg_covers(existing: List[Tuple[int, int]], start: int, end: int) -> bool:
    for a, b in existing:
        if a <= start and end <= b:
            return True
    return False


def _list_existing_segs(sdir: str) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    try:
        with os.scandir(sdir) as it:
            for e in it:
                m = SEG_RE.match(e.name)
                if m:
                    out.append((int(m.group(1)), int(m.group(2))))
    except OSError:
        pass
    return out


def prefetch_to_shared(
    vol: CachedVolumeMeta,
    chunk_coords: Sequence[Tuple[int, int, int]],
    cache_dir: str = DEFAULT_CACHE_DIR,
    shard_idx: int = 0,
    shard_total: int = 1,
    max_seg_mb: float = 16.0,
    max_gap_bytes: int = 65536,
    ahead: int = 8,
    skip_cached: bool = True,
    dry_run: bool = False,
) -> Dict[str, object]:
    """Fetch coalesced S3 shard segments and write atomically into /mnt/shared_ct."""
    t0 = time.perf_counter()
    uniq = sorted(set((int(k[0]), int(k[1]), int(k[2])) for k in chunk_coords))
    stats = {
        "volume": vol.path,
        "cache_dir": cache_dir,
        "vol_cache_id": vol_cache_id(vol.path),
        "shard_idx": f"{shard_idx}/{shard_total}",
        "chunks_requested": len(uniq),
        "chunks_present": 0,
        "chunks_empty": 0,
        "segments_planned": 0,
        "segments_skipped_cached": 0,
        "segments_written": 0,
        "bytes_planned": 0,
        "bytes_written": 0,
        "s3_fetch_s": 0.0,
        "disk_write_s": 0.0,
        "elapsed_s": 0.0,
        "mb_per_s": 0.0,
    }
    if not uniq:
        return stats

    if vol.v3:
        r = vol.r
        qs = sorted({(k[0] // r, k[1] // r, k[2] // r) for k in uniq})
        for s0 in range(0, len(qs), 64):
            vol.ensure_indices(qs[s0 : s0 + 64])
        per_shard: Dict[Tuple[int, int, int], List[Tuple[int, int]]] = collections.defaultdict(list)
        empty = 0
        present = 0
        for k in uniq:
            q = (k[0] // r, k[1] // r, k[2] // r)
            ix = vol.ix.get(q)
            if ix is None:
                empty += 1
                continue
            off, ln = ix[k[0] % r, k[1] % r, k[2] % r]
            oi, li = int(off), int(ln)
            if oi == NONE_U64 or li == 0:
                empty += 1
                continue
            per_shard[q].append((oi, oi + li))
            present += 1
        stats["chunks_present"] = present
        stats["chunks_empty"] = empty

        max_seg_bytes = max(1 << 20, int(max_seg_mb * 1024 * 1024))
        vdir = vol_cache_dir(cache_dir, vol.path)
        all_segs: List[Tuple[Tuple[int, int, int], int, int]] = []
        for q in sorted(per_shard):
            spans = sorted(per_shard[q])
            cur_s, cur_e = spans[0]
            for s, e in spans[1:]:
                if s <= cur_e + max_gap_bytes and (max(cur_e, e) - cur_s) <= max_seg_bytes:
                    if e > cur_e:
                        cur_e = e
                else:
                    all_segs.append((q, cur_s, cur_e))
                    cur_s, cur_e = s, e
            all_segs.append((q, cur_s, cur_e))

        # Deterministic partitioning across N fetcher nodes (--shard-idx i/N).
        my_segs = [seg for idx_s, seg in enumerate(all_segs) if (idx_s % shard_total) == shard_idx]
        todo: List[Tuple[Tuple[int, int, int], int, int, str]] = []
        skipped = 0
        for q, s, e in my_segs:
            sdir = os.path.join(vdir, "c", str(q[0]), str(q[1]), str(q[2]))
            if skip_cached and _seg_covers(_list_existing_segs(sdir), s, e):
                skipped += 1
                continue
            todo.append((q, s, e, os.path.join(sdir, f"{s:012d}_{e:012d}.seg")))

        stats["segments_planned"] = len(todo)
        stats["segments_skipped_cached"] = skipped
        stats["bytes_planned"] = sum(e - s for _, s, e, _ in todo)
        if dry_run or not todo:
            stats["elapsed_s"] = round(time.perf_counter() - t0, 4)
            return stats

        # Pipeline: concurrent S3 range GETs (raw how=0) -> atomic NFS write.
        lock = threading.Lock()
        s3_ns = [0]
        wr_ns = [0]
        wr_bytes = [0]
        wr_count = [0]

        def _do_seg(item: Tuple[Tuple[int, int, int], int, int, str]) -> None:
            q, s, e, dst = item
            nbytes = e - s
            key = f"{vol.path}/c/{q[0]}/{q[1]}/{q[2]}"
            buf = np.empty(nbytes, dtype="u1")
            ts0 = time.perf_counter_ns()
            got = vol.feed.raw_ranges_into([(key, s, e)], [nbytes], [buf.ctypes.data])
            ts1 = time.perf_counter_ns()
            if int(got[0]) != nbytes:
                raise IOError(f"Short S3 read for {key}[{s}:{e}]: got {int(got[0])}")
            tw0 = time.perf_counter_ns()
            atomic_write_bytes(dst, memoryview(buf))
            tw1 = time.perf_counter_ns()
            with lock:
                s3_ns[0] += ts1 - ts0
                wr_ns[0] += tw1 - tw0
                wr_bytes[0] += nbytes
                wr_count[0] += 1

        n_workers = max(1, min(int(ahead), len(todo)))
        if n_workers == 1:
            for item in todo:
                _do_seg(item)
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                list(ex.map(_do_seg, todo))

        elapsed = time.perf_counter() - t0
        stats["segments_written"] = wr_count[0]
        stats["bytes_written"] = wr_bytes[0]
        stats["s3_fetch_s"] = round(s3_ns[0] / 1e9, 4)
        stats["disk_write_s"] = round(wr_ns[0] / 1e9, 4)
        stats["elapsed_s"] = round(elapsed, 4)
        stats["mb_per_s"] = round((wr_bytes[0] / 1e6) / max(elapsed, 1e-9), 2)
        return stats

    if not vol.raw_v2:
        raise ValueError(f"Volume {vol.path} is compressed Zarr v2 (not supported by sparse .seg cache)")

    # Zarr v2 uncompressed raw (how=2)
    my_chunks = [k for idx_c, k in enumerate(uniq) if (idx_c % shard_total) == shard_idx]
    c3 = vol.c ** 3
    vdir = vol_cache_dir(cache_dir, vol.path)
    todo_v2: List[Tuple[Tuple[int, int, int], str, str]] = []
    skipped = 0
    for k in my_chunks:
        leaf = vol.sep.join(map(str, k))
        dst = os.path.join(vdir, "raw", re.sub(r"[^A-Za-z0-9._-]", "_", leaf) + ".bin")
        if skip_cached and os.path.isfile(dst) and os.path.getsize(dst) == c3:
            skipped += 1
            continue
        todo_v2.append((k, f"{vol.path}/{leaf}", dst))

    stats["chunks_present"] = len(my_chunks)
    stats["segments_planned"] = len(todo_v2)
    stats["segments_skipped_cached"] = skipped
    stats["bytes_planned"] = len(todo_v2) * c3
    if dry_run or not todo_v2:
        stats["elapsed_s"] = round(time.perf_counter() - t0, 4)
        return stats

    lock = threading.Lock()
    wr_bytes = [0]
    wr_count = [0]

    def _do_v2(item: Tuple[Tuple[int, int, int], str, str]) -> None:
        _k, key, dst = item
        buf = np.empty(c3, dtype="u1")
        got = vol.feed.raw_ranges_into([(key, 0, 0)], [c3], [buf.ctypes.data])
        if int(got[0]) != c3:
            raise IOError(f"Short v2 read for {key}: got {int(got[0])}")
        atomic_write_bytes(dst, memoryview(buf))
        with lock:
            wr_bytes[0] += c3
            wr_count[0] += 1

    with ThreadPoolExecutor(max_workers=max(1, min(int(ahead), len(todo_v2)))) as ex:
        list(ex.map(_do_v2, todo_v2))

    elapsed = time.perf_counter() - t0
    stats["segments_written"] = wr_count[0]
    stats["bytes_written"] = wr_bytes[0]
    stats["elapsed_s"] = round(elapsed, 4)
    stats["mb_per_s"] = round((wr_bytes[0] / 1e6) / max(elapsed, 1e-9), 2)
    return stats


# ---------------------------------------------------------------------------
# Cache Inspection & LRU / Explicit Eviction
# ---------------------------------------------------------------------------

def cache_stats(cache_dir: str = DEFAULT_CACHE_DIR) -> Dict[str, object]:
    root = os.path.join(cache_dir, CACHE_SCHEMA)
    if not os.path.isdir(root):
        return {"cache_dir": cache_dir, "total_bytes": 0, "files": 0, "volumes": []}
    vols = []
    tot_b = 0
    tot_f = 0
    for name in sorted(os.listdir(root)):
        vp = os.path.join(root, name)
        if not os.path.isdir(vp):
            continue
        vb = 0
        vf = 0
        for dp, _, fns in os.walk(vp):
            for fn in fns:
                if fn.startswith(TMP_PREFIX):
                    continue
                try:
                    st = os.stat(os.path.join(dp, fn))
                    vb += st.st_size
                    vf += 1
                except OSError:
                    pass
        tot_b += vb
        tot_f += vf
        vols.append({"id": name, "bytes": vb, "gb": round(vb / 1e9, 4), "files": vf})
    return {
        "cache_dir": cache_dir,
        "total_bytes": tot_b,
        "total_gb": round(tot_b / 1e9, 4),
        "files": tot_f,
        "volumes": vols,
    }


def evict_cache(
    cache_dir: str = DEFAULT_CACHE_DIR,
    max_gb: Optional[float] = None,
    evict_volume: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, object]:
    """Explicit volume eviction or LRU eviction by (atime, mtime) on data files (.seg / .bin).

    Never deletes active .tmp.* files being written by concurrent fetchers.
    """
    import shutil

    root = os.path.join(cache_dir, CACHE_SCHEMA)
    removed_files = 0
    removed_bytes = 0

    if evict_volume:
        target = vol_cache_dir(cache_dir, evict_volume)
        if os.path.isdir(target):
            for dp, _, fns in os.walk(target):
                for fn in fns:
                    fp = os.path.join(dp, fn)
                    try:
                        removed_bytes += os.path.getsize(fp)
                        removed_files += 1
                    except OSError:
                        pass
            if not dry_run:
                shutil.rmtree(target, ignore_errors=True)
        return {"mode": "explicit_volume", "volume": evict_volume, "removed_files": removed_files, "removed_bytes": removed_bytes, "dry_run": dry_run}

    if max_gb is None or not os.path.isdir(root):
        return {"mode": "noop", "removed_files": 0, "removed_bytes": 0}

    max_bytes = int(float(max_gb) * 1e9)
    entries: List[Tuple[float, int, str]] = []
    total = 0
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if fn.startswith(TMP_PREFIX):
                continue
            if not (fn.endswith(".seg") or fn.endswith(".bin")):
                continue
            fp = os.path.join(dp, fn)
            try:
                st = os.stat(fp)
            except OSError:
                continue
            total += st.st_size
            # Use max(atime, mtime) so freshly written NFS files aren't evicted before first read.
            entries.append((max(st.st_atime, st.st_mtime), st.st_size, fp))

    if total <= max_bytes:
        return {"mode": "lru", "total_bytes_before": total, "max_bytes": max_bytes, "removed_files": 0, "removed_bytes": 0}

    entries.sort(key=lambda x: x[0])
    cur = total
    for _ts, sz, fp in entries:
        if cur <= max_bytes:
            break
        if not dry_run:
            try:
                os.unlink(fp)
            except OSError:
                continue
        cur -= sz
        removed_bytes += sz
        removed_files += 1

    return {
        "mode": "lru",
        "total_bytes_before": total,
        "total_bytes_after": cur,
        "max_bytes": max_bytes,
        "removed_files": removed_files,
        "removed_bytes": removed_bytes,
        "dry_run": dry_run,
    }


# ---------------------------------------------------------------------------
# Request Loader & CLI
# ---------------------------------------------------------------------------

def load_requests(spec: str) -> List[dict]:
    files = sorted(glob.glob(os.path.join(spec, "*.json"))) if os.path.isdir(spec) else [spec]
    reqs: List[dict] = []
    for p in files:
        obj = json.loads(open(p, "r", encoding="utf-8").read())
        if isinstance(obj, list):
            reqs.extend(obj)
        elif isinstance(obj, dict):
            reqs.append(obj)
    return reqs


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-node sparse .vcd3d.zarr prefetcher into /mnt/shared_ct")
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    ap.add_argument("--volume", help="S3 volume key (e.g. PHerc0846A/volumes/...vcd3d.zarr/0)")
    ap.add_argument("--box", help="z0:z1,y0:y1,x0:x1 (repeatable via --requests)")
    ap.add_argument("--requests", help="JSON file or directory of prefetch requests")
    ap.add_argument("--shard-idx", default="0/1", help="Deterministic partition i/N across fetchers")
    ap.add_argument("--threads", type=int, default=128, help="libfeed_fast.so connection threads")
    ap.add_argument("--ahead", type=int, default=8, help="Concurrent segment fetches/writes")
    ap.add_argument("--max-seg-mb", type=float, default=16.0, help="Max coalesced .seg file size (MiB)")
    ap.add_argument("--feed-so", default=None, help="Override path to libfeed_fast.so or feed.so")
    ap.add_argument("--no-skip-cached", action="store_true", help="Re-fetch even if covered by existing .seg")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stats", action="store_true", help="Print cache usage summary and exit")
    ap.add_argument("--evict-max-gb", type=float, default=None, help="LRU-evict down to max GB")
    ap.add_argument("--evict-volume", default=None, help="Explicitly delete cached data for a volume key")
    args = ap.parse_args(argv)

    if args.stats:
        print(json.dumps(cache_stats(args.cache_dir), indent=2))
        return 0
    if args.evict_volume or args.evict_max_gb is not None:
        print(json.dumps(evict_cache(args.cache_dir, max_gb=args.evict_max_gb, evict_volume=args.evict_volume, dry_run=args.dry_run), indent=2))
        return 0

    s_idx, s_tot = parse_shard_spec(args.shard_idx)
    jobs: List[Tuple[str, List[Tuple[slice, slice, slice]]]] = []
    if args.volume and args.box:
        jobs.append((args.volume, [parse_box(args.box)]))
    elif args.requests:
        for req in load_requests(args.requests):
            vol = req["volume"]
            boxes = []
            if "box" in req:
                boxes.append(parse_box(req["box"]))
            for b in req.get("boxes", []):
                boxes.append(parse_box(b))
            if boxes:
                jobs.append((vol, boxes))
    else:
        ap.error("Provide (--volume and --box), --requests, --stats, or --evict-*")

    feed = _RawS3Feed(threads=args.threads, feed_so=args.feed_so)
    t_all = time.perf_counter()
    results = []
    total_written = 0
    try:
        vols: Dict[str, CachedVolumeMeta] = {}
        for vpath, boxes in jobs:
            if vpath not in vols:
                vols[vpath] = CachedVolumeMeta(vpath, feed, args.cache_dir)
            vm = vols[vpath]
            coords: List[Tuple[int, int, int]] = []
            for box in boxes:
                coords.extend(chunks_for_box(vm.sh, vm.c, box))
            res = prefetch_to_shared(
                vm,
                coords,
                cache_dir=args.cache_dir,
                shard_idx=s_idx,
                shard_total=s_tot,
                max_seg_mb=args.max_seg_mb,
                ahead=args.ahead,
                skip_cached=not args.no_skip_cached,
                dry_run=args.dry_run,
            )
            results.append(res)
            total_written += int(res["bytes_written"])
        wall = time.perf_counter() - t_all
        summary = {
            "host": _HOSTNAME,
            "shard_idx": args.shard_idx,
            "feed_so": feed.so_path,
            "total_bytes_written": total_written,
            "wall_s": round(wall, 4),
            "agg_mb_per_s": round((total_written / 1e6) / max(wall, 1e-9), 2),
            "feed_stats": feed.count(),
            "jobs": results,
        }
        print(json.dumps(summary, indent=2))
    finally:
        feed.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
