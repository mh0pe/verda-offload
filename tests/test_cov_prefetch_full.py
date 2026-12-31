"""Comprehensive offline synthetic unit tests for vesuvius_core.prefetch."""

from __future__ import annotations

import ctypes
import io
import json
import os
from pathlib import Path
import runpy
import struct
import sys
import types
from typing import Dict, List, Optional, Set, Tuple
from unittest import mock
import zlib

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vesuvius_core import prefetch as ct


# ---------------------------------------------------------------------------
# Deterministic synthetic VCD3D + libfeed_fast.so / libvcd.so test doubles
# ---------------------------------------------------------------------------

VCD3_MAGIC = b"VCD3"


def encode_vcd3_chunk(raw: bytes) -> bytes:
    """Frame deterministic compressed bytes with magic + zlib(Adler32 checksum)."""
    return VCD3_MAGIC + zlib.compress(raw, level=1)


def decode_vcd3_chunk(comp: bytes, expected_len: int) -> Optional[bytes]:
    if len(comp) < 4 or comp[:4] != VCD3_MAGIC:
        return None
    try:
        out = zlib.decompress(comp[4:])
    except zlib.error:
        return None
    if len(out) != expected_len:
        return None
    return out


def make_v3_zarr_meta(
    shape: Tuple[int, int, int] = (16, 16, 16),
    shard_dim: int = 8,
    chunk_dim: int = 4,
    data_type: str = "uint8",
    fill_value: int = 0,
) -> dict:
    return {
        "zarr_format": 3,
        "node_type": "array",
        "shape": list(shape),
        "data_type": data_type,
        "fill_value": fill_value,
        "chunk_grid": {
            "name": "regular",
            "configuration": {"chunk_shape": [shard_dim, shard_dim, shard_dim]},
        },
        "codecs": [
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [chunk_dim, chunk_dim, chunk_dim],
                    "index_location": "end",
                    "codecs": [
                        {"name": "bytes"},
                        {"name": "vc-delta3d", "configuration": {}},
                    ],
                },
            }
        ],
    }


def build_v3_shard_blob(
    r: int,
    chunks: Dict[Tuple[int, int, int], bytes],
    gap_pad: bytes = b"",
) -> Tuple[bytes, Dict[Tuple[int, int, int], Tuple[int, int]]]:
    """Pack compressed sub-chunks + trailing sharding_indexed table + 4B CRC32."""
    body = bytearray()
    spans: Dict[Tuple[int, int, int], Tuple[int, int]] = {}
    table = np.full((r, r, r, 2), ct.NONE_U64, dtype="<u8")

    for iz in range(r):
        for iy in range(r):
            for ix in range(r):
                pos = (iz, iy, ix)
                if pos not in chunks:
                    continue
                comp = chunks[pos]
                if len(comp) == 0:
                    table[iz, iy, ix, 0] = len(body)
                    table[iz, iy, ix, 1] = 0
                    continue
                off = len(body)
                body.extend(comp)
                spans[pos] = (off, len(comp))
                table[iz, iy, ix, 0] = off
                table[iz, iy, ix, 1] = len(comp)
                if gap_pad:
                    body.extend(gap_pad)

    idx_raw = table.tobytes()
    crc = struct.pack("<I", zlib.crc32(idx_raw) & 0xFFFFFFFF)
    body.extend(idx_raw)
    body.extend(crc)
    return bytes(body), spans


class _CtypesFn:
    """Wrapper allowing ctypes .restype / .argtypes assignment on a Python callable."""

    def __init__(self, fn):
        self._fn = fn
        self.restype = None
        self.argtypes = None

    def __call__(self, *args):
        return self._fn(*args)


class FakeVcdLib:
    """Pure-Python ctypes double for libvcd.so exporting vc_decompress."""

    def __init__(self):
        self.calls = 0
        self.vc_decompress = _CtypesFn(self._vc_decompress)

    def _vc_decompress(self, src_ptr, clen, dst_ptr, dst_sz) -> int:
        self.calls += 1
        src_addr = src_ptr.value if isinstance(src_ptr, ctypes.c_void_p) else int(src_ptr or 0)
        dst_addr = dst_ptr.value if isinstance(dst_ptr, ctypes.c_void_p) else int(dst_ptr or 0)
        if not src_addr or not dst_addr:
            return 0
        comp = ctypes.string_at(src_addr, int(clen))
        out = decode_vcd3_chunk(comp, int(dst_sz))
        if out is None:
            return 0
        ctypes.memmove(dst_addr, out, len(out))
        return 1


class FakeFeedLib:
    """Pure-Python ctypes double for libfeed_fast.so / feed.so."""

    def __init__(self, objects: Optional[Dict[str, bytes]] = None):
        self.objects: Dict[str, bytes] = {k.strip("/"): v for k, v in (objects or {}).items()}
        self.fail_new: Optional[str] = None
        self.fail_get: Optional[str] = None
        self.short_read_keys: Set[str] = set()
        self.retries: int = 0
        self.connections: int = 1
        self.bytes_fetched: int = 0
        self.keep_bytes_reserved: int = 0
        self.keep_hits: int = 0
        self.last_new_args: Optional[tuple] = None
        self.ended_handles: List[int] = []
        self._next_handle = 0xBEEF00

        self.feed_new = _CtypesFn(self._feed_new)
        self.feed_get = _CtypesFn(self._feed_get)
        self.feed_count = _CtypesFn(self._feed_count)
        self.feed_end = _CtypesFn(self._feed_end)
        self.feed_keep = _CtypesFn(self._feed_keep)
        self.feed_kept = _CtypesFn(self._feed_kept)

    def put(self, key: str, payload: bytes) -> None:
        self.objects[key.strip("/")] = payload

    def _write_err(self, err_buf, cap: int, msg: str) -> None:
        raw = msg.encode("utf-8")[: max(0, cap - 1)] + b"\x00"
        ctypes.memmove(err_buf, raw, len(raw))

    def _feed_new(self, host, proxy_host, proxy_port, ca, threads, err_buf, err_cap):
        self.last_new_args = (
            host.decode(),
            proxy_host.decode(),
            int(proxy_port),
            ca.decode(),
            int(threads),
        )
        if self.fail_new is not None:
            self._write_err(err_buf, int(err_cap), self.fail_new)
            return 0
        self._next_handle += 1
        return self._next_handle

    def _feed_keep(self, h, nbytes, name_bytes) -> int:
        self.keep_bytes_reserved = int(nbytes)
        return self.keep_bytes_reserved

    def _feed_get(
        self,
        h,
        n,
        how,
        keys_arr,
        a_ptr,
        b_ptr,
        first_ptr,
        parts_ptr,
        off_ptr,
        ln_ptr,
        size_ptr,
        to_ptr,
        got_ptr,
        err_buf,
        err_cap,
    ) -> int:
        if self.fail_get is not None:
            self._write_err(err_buf, int(err_cap), self.fail_get)
            return -1

        n = int(n)
        how = int(how)
        a_arr = (ctypes.c_int64 * n).from_address(int(a_ptr))
        b_arr = (ctypes.c_int64 * n).from_address(int(b_ptr))
        first_arr = (ctypes.c_int64 * n).from_address(int(first_ptr))
        parts_arr = (ctypes.c_int64 * n).from_address(int(parts_ptr))
        got_arr = (ctypes.c_int64 * n).from_address(int(got_ptr))

        m_total = max((int(first_arr[i] + parts_arr[i]) for i in range(n)), default=0)
        off_arr = (ctypes.c_int64 * m_total).from_address(int(off_ptr))
        ln_arr = (ctypes.c_int64 * m_total).from_address(int(ln_ptr))
        size_arr = (ctypes.c_int64 * m_total).from_address(int(size_ptr))
        to_arr = (ctypes.c_uint64 * m_total).from_address(int(to_ptr))

        for i in range(n):
            key = keys_arr[i].decode("utf-8").strip("/")
            obj = self.objects.get(key)
            if obj is None:
                got_arr[i] = -1
                continue

            ai, bi = int(a_arr[i]), int(b_arr[i])
            if ai < 0 and bi == 0:
                span = obj[ai:]
            elif ai == 0 and bi == 0:
                span = obj
            else:
                span = obj[ai:bi]

            if key in self.short_read_keys and len(span) > 1:
                span = span[:-1]

            if how in (0, 2):
                p = int(first_arr[i])
                room = int(size_arr[p])
                ncopy = min(len(span), room)
                if ncopy > 0:
                    ctypes.memmove(int(to_arr[p]), span, ncopy)
                got_arr[i] = ncopy
                self.bytes_fetched += ncopy
            elif how == 1:
                p0 = int(first_arr[i])
                cnt = int(parts_arr[i])
                for r in range(p0, p0 + cnt):
                    ro = int(off_arr[r])
                    rl = int(ln_arr[r])
                    dst_sz = int(size_arr[r])
                    comp = span[ro : ro + rl]
                    dec = decode_vcd3_chunk(comp, dst_sz)
                    if dec is None:
                        self._write_err(err_buf, int(err_cap), f"corrupt s3 vcd3d chunk in {key}")
                        return -2
                    ctypes.memmove(int(to_arr[r]), dec, dst_sz)
                got_arr[i] = len(span)
                self.bytes_fetched += len(span)
            else:
                self._write_err(err_buf, int(err_cap), f"bad how={how}")
                return -3

        return 0

    def _feed_count(self, h, out_ptr) -> None:
        arr = (ctypes.c_int64 * 6).from_address(int(out_ptr))
        arr[0] = self.bytes_fetched
        arr[1] = self.retries
        arr[2] = self.connections
        arr[3] = 120
        arr[4] = 45
        arr[5] = 2

    def _feed_kept(self, h, out_ptr) -> None:
        arr = (ctypes.c_int64 * 6).from_address(int(out_ptr))
        arr[0] = self.keep_hits
        arr[1] = self.keep_bytes_reserved

    def _feed_end(self, h) -> None:
        self.ended_handles.append(int(h))


@pytest.fixture
def fake_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Install fake feed.so, libvcd.so, CA bundle, and CDLL dispatcher."""
    ca_file = tmp_path / "ca-bundle.crt"
    ca_file.write_text("FAKE-CA\n", encoding="utf-8")
    feed_so = tmp_path / "fake_feed.so"
    feed_so.write_bytes(b"FAKE_FEED_SO")
    vcd_so = tmp_path / "fake_vcd.so"
    vcd_so.write_bytes(b"FAKE_VCD_SO")

    feed_lib = FakeFeedLib()
    vcd_lib = FakeVcdLib()
    real_cdll = ctypes.CDLL

    def dispatch_cdll(path, *args, **kwargs):
        p = str(path)
        if p == str(feed_so):
            return feed_lib
        if p == str(vcd_so):
            return vcd_lib
        return real_cdll(path, *args, **kwargs)

    monkeypatch.setenv("SSL_CERT_FILE", str(ca_file))
    monkeypatch.setenv("FEED_SO", str(feed_so))
    monkeypatch.setenv("VCD_SO", str(vcd_so))
    monkeypatch.setattr(ct.ctypes, "CDLL", dispatch_cdll)

    return types.SimpleNamespace(
        tmp_path=tmp_path,
        cache_dir=str(tmp_path / "shared_ct"),
        ca_file=str(ca_file),
        feed_so=str(feed_so),
        vcd_so=str(vcd_so),
        feed_lib=feed_lib,
        vcd_lib=vcd_lib,
    )


# ---------------------------------------------------------------------------
# 1. CA resolution, .so discovery, path helpers, atomic writes, _FdCache
# ---------------------------------------------------------------------------


def test_find_ca_cert_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cert_path = tmp_path / "custom.pem"
    cert_path.write_text("CERT", encoding="utf-8")
    monkeypatch.setenv("SSL_CERT_FILE", str(cert_path))
    assert ct._find_ca_cert() == str(cert_path)

    # certifi fallback when SSL_CERT_FILE and system path are absent
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    certifi_pem = tmp_path / "certifi.pem"
    certifi_pem.write_text("CERTIFI", encoding="utf-8")
    fake_certifi = types.SimpleNamespace(where=lambda: str(certifi_pem))
    monkeypatch.setitem(sys.modules, "certifi", fake_certifi)

    orig_exists = os.path.exists
    monkeypatch.setattr(
        ct.os.path,
        "exists",
        lambda p: False if p == "/etc/ssl/certs/ca-certificates.crt" else orig_exists(p),
    )
    assert ct._find_ca_cert() == str(certifi_pem)

    # certifi.where() raising Exception + no valid CA anywhere -> FileNotFoundError
    def broken_where():
        raise RuntimeError("certifi broken")

    monkeypatch.setitem(sys.modules, "certifi", types.SimpleNamespace(where=broken_where))
    monkeypatch.setattr(ct.os.path, "exists", lambda _p: False)
    with pytest.raises(FileNotFoundError, match="No CA certificate bundle"):
        ct._find_ca_cert()

    # Also cover branch when certifi is not loaded in sys.modules
    monkeypatch.delitem(sys.modules, "certifi", raising=False)
    with pytest.raises(FileNotFoundError):
        ct._find_ca_cert()


def test_resolve_feed_and_vcd_so_errors_and_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bad_elf = tmp_path / "corrupt.so"
    bad_elf.write_bytes(b"not-an-elf-binary")
    incomplete_so = tmp_path / "incomplete.so"
    incomplete_so.write_bytes(b"stub")
    good_so = tmp_path / "good.so"
    good_so.write_bytes(b"stub")

    real_cdll = ctypes.CDLL
    good_feed = FakeFeedLib()
    good_vcd = FakeVcdLib()

    def fake_cdll(p, *a, **kw):
        if str(p) == str(incomplete_so):
            return types.SimpleNamespace()
        if str(p) == str(good_so):
            return types.SimpleNamespace(
                feed_new=1,
                feed_get=1,
                feed_count=1,
                feed_end=1,
                feed_keep=1,
                feed_kept=1,
                vc_decompress=good_vcd.vc_decompress,
            )
        return real_cdll(p, *a, **kw)

    monkeypatch.setattr(ct.ctypes, "CDLL", fake_cdll)
    monkeypatch.setattr(ct, "DEFAULT_FEED_SO_CANDIDATES", (str(tmp_path / "missing_default.so"),))
    monkeypatch.setattr(ct, "DEFAULT_VCD_SO_CANDIDATES", (str(tmp_path / "missing_vcd.so"),))

    monkeypatch.setenv("FEED_SO", str(incomplete_so))
    with pytest.raises(FileNotFoundError, match="missing symbols"):
        ct.resolve_feed_so(override=str(bad_elf))

    monkeypatch.setenv("VCD_SO", str(incomplete_so))
    with pytest.raises(FileNotFoundError, match="no vc_decompress"):
        ct.resolve_vcd_decompress(override=str(bad_elf))

    assert ct.resolve_feed_so(override=str(good_so)) == str(good_so)
    lib, vpath = ct.resolve_vcd_decompress(override=str(good_so))
    assert vpath == str(good_so)
    assert hasattr(lib, "vc_decompress")
    assert good_feed is not None


def test_path_mapping_helpers(tmp_path: Path):
    cdir = str(tmp_path / "cache")
    id_multi = ct.vol_cache_id("/SynthScroll/volumes/scan.vcd3d.zarr/0/")
    assert id_multi.startswith("SynthScroll__0_")
    id_single = ct.vol_cache_id("onlyhead")
    assert id_single.startswith("onlyhead__0_")
    id_empty = ct.vol_cache_id("///")
    assert id_empty.startswith("vol__0_")

    assert ct.shard_cache_dir(cdir, "SynthScroll/0/c/1/2/3") == os.path.join(
        ct.vol_cache_dir(cdir, "SynthScroll/0"), "c", "1", "2", "3"
    )
    assert ct.shard_cache_dir(cdir, "SynthScroll/0/zarr.json") is None
    assert ct.shard_cache_dir(cdir, "SynthScroll/0/c/1/2") is None
    assert ct.shard_cache_dir(cdir, "SynthScroll/0/c/1/2/3/4") is None

    assert ct.raw_v2_cache_path(cdir, "plain_no_slash") is None
    rp = ct.raw_v2_cache_path(cdir, "SynthV2/0/1:2:3")
    assert rp is not None and rp.endswith(os.path.join("raw", "1_2_3.bin"))


def test_atomic_write_bytes_fsync_partial_and_error_cleanup(tmp_path: Path):
    dst = tmp_path / "sub" / "out.bin"
    ct.atomic_write_bytes(str(dst), b"abcdef", fsync=True)
    assert dst.read_bytes() == b"abcdef"

    jdst = tmp_path / "sub" / "meta.json"
    ct.atomic_write_json(str(jdst), {"k": 7})
    assert json.loads(jdst.read_text(encoding="utf-8")) == {"k": 7}

    # Partial write loop followed by full write
    real_write = os.write
    calls = [0]

    def chunked_write(fd, view):
        calls[0] += 1
        if calls[0] == 1 and len(view) > 2:
            return real_write(fd, view[:2])
        return real_write(fd, view)

    with mock.patch.object(ct.os, "write", chunked_write):
        ct.atomic_write_bytes(str(dst), b"0123456789")
    assert dst.read_bytes() == b"0123456789"
    assert calls[0] >= 2

    # Short write returning 0 + close & unlink raising OSError in except handler
    real_close = os.close
    real_unlink = os.unlink

    def zero_write(_fd, _view):
        return 0

    def failing_close(fd):
        real_close(fd)
        raise OSError("close failed during cleanup")

    def failing_unlink(p):
        real_unlink(p)
        raise OSError("unlink failed during cleanup")

    with (
        mock.patch.object(ct.os, "write", zero_write),
        mock.patch.object(ct.os, "close", failing_close),
        mock.patch.object(ct.os, "unlink", failing_unlink),
    ):
        with pytest.raises(OSError, match="Short write"):
            ct.atomic_write_bytes(str(tmp_path / "never.bin"), b"payload")


def test_fd_cache_close_fd_oserror_and_seg_index(tmp_path: Path):
    # Exercise _FdCache._close_fd OSError suppression on invalid fd
    ct._FdCache._close_fd(-1)

    idx = ct._ShardSegIndex(ttl_s=60.0)
    missing_dir = str(tmp_path / "no_such_shard")
    assert idx.lookup_range(missing_dir, 0, 10) is None

    sdir = tmp_path / "sdir"
    sdir.mkdir()
    (sdir / "index.bin").write_bytes(b"idx")
    (sdir / "malformed.seg").write_bytes(b"bad")
    narrow = sdir / f"{100:012d}_{200:012d}.seg"
    wide = sdir / f"{100:012d}_{350:012d}.seg"
    narrow.write_bytes(b"a" * 100)
    wide.write_bytes(b"b" * 250)

    idx.invalidate(str(sdir))
    hit = idx.lookup_range(str(sdir), 120, 300)
    assert hit == (100, 350, str(wide))
    # Cached hit within TTL
    assert idx.lookup_range(str(sdir), 120, 180) == (100, 350, str(wide))
    assert idx.lookup_range(str(sdir), 0, 50) is None


# ---------------------------------------------------------------------------
# 2. _RawS3Feed unit tests
# ---------------------------------------------------------------------------


def test_raw_s3_feed_lifecycle_and_errors(fake_env, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.internal:8443")

    # feed_new failure branch
    fake_env.feed_lib.fail_new = "mock handshake failure"
    with pytest.raises(OSError, match="feed_new failed.*mock handshake failure"):
        ct._RawS3Feed(threads=8, feed_so=fake_env.feed_so)
    fake_env.feed_lib.fail_new = None

    fake_env.feed_lib.put("vol/a.bin", b"0123456789ABCDEF")
    fake_env.feed_lib.retries = 3
    rf = ct._RawS3Feed(threads=16, feed_so=fake_env.feed_so, keep_gb=0.01, keep_name="/tmp/fake_keep")
    try:
        assert fake_env.feed_lib.last_new_args[:3] == (ct.HOST, "proxy.internal", 8443)
        assert rf.memory_bytes == int(0.01 * 1e9)

        # Empty calls
        assert rf.get([], [], [], 0, [], [], [], [], [], []).size == 0
        assert rf.raw([], 32) == []
        assert rf.raw_ranges_into([], [], []).size == 0

        # Range hit + 404 None
        res = rf.raw([("vol/a.bin", 4, 10), ("vol/missing.bin", 0, 4)], 32)
        assert res == [b"456789", None]

        # Bytes key support + raw_ranges_into
        dst = np.empty(6, dtype="u1")
        got = rf.raw_ranges_into([("vol/a.bin", 10, 16)], [6], [dst.ctypes.data])
        assert int(got[0]) == 6
        assert dst.tobytes() == b"ABCDEF"

        # Non-zero rc error branch in get()
        fake_env.feed_lib.fail_get = "simulated S3 timeout"
        with pytest.raises(OSError, match="feed_get.*simulated S3 timeout"):
            rf.raw([("vol/a.bin", 0, 4)], 16)
        fake_env.feed_lib.fail_get = None

        stats = rf.count()
        assert stats["retries"] == 3
        assert stats["bytes"] == 12
        assert stats["keep_bytes"] == int(0.01 * 1e9)
    finally:
        rf.close()
        rf.close()  # Idempotent second close


# ---------------------------------------------------------------------------
# 3. CachedVolumeMeta & prefetch_to_shared (Zarr v3 + Zarr v2 + multi-node)
# ---------------------------------------------------------------------------


def _populate_synthetic_v3_volume(
    feed_lib: FakeFeedLib,
    vol_path: str = "SynthScrollA/volumes/scan01.vcd3d.zarr/0",
    shape: Tuple[int, int, int] = (16, 8, 8),
    shard_dim: int = 8,
    chunk_dim: int = 4,
    gap_bytes: int = 0,
) -> Dict[Tuple[int, int, int], bytes]:
    """Populate a 2x1x1-shard (r=2, c=4) synthetic Zarr v3 volume in FakeFeedLib."""
    meta = make_v3_zarr_meta(shape=shape, shard_dim=shard_dim, chunk_dim=chunk_dim)
    feed_lib.put(f"{vol_path}/zarr.json", json.dumps(meta).encode("utf-8"))

    c3 = chunk_dim ** 3
    raw_truth: Dict[Tuple[int, int, int], bytes] = {}

    # Shard (0, 0, 0): populate several chunks + one explicit 0-len entry, leave (1,1,1) NONE_U64
    s0_chunks: Dict[Tuple[int, int, int], bytes] = {}
    for iz, iy, ix in [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1)]:
        payload = bytes(((iz * 31 + iy * 17 + ix * 7 + k) & 0xFF) for k in range(c3))
        raw_truth[(iz, iy, ix)] = payload
        s0_chunks[(iz, iy, ix)] = encode_vcd3_chunk(payload)
    s0_chunks[(1, 1, 0)] = b""  # li == 0 empty chunk case

    blob0, _ = build_v3_shard_blob(
        r=shard_dim // chunk_dim,
        chunks=s0_chunks,
        gap_pad=b"\x00" * gap_bytes,
    )
    feed_lib.put(f"{vol_path}/c/0/0/0", blob0)
    # Intentionally omit shard (1, 0, 0) on S3 so ix is None (404 shard case)
    return raw_truth


def test_cached_volume_meta_v3_v2_and_masked_upgrade(fake_env):
    rf = ct._RawS3Feed(threads=4, feed_so=fake_env.feed_so)
    try:
        # 1) Missing both zarr.json and .zarray -> FileNotFoundError
        with pytest.raises(FileNotFoundError, match="Neither zarr.json nor .zarray"):
            ct.CachedVolumeMeta("NoSuchVol/0", rf, fake_env.cache_dir)

        # 2) Zarr v3 fetch from S3, persist zarr.json & meta.json, then reload from local disk
        v3_path = "SynthScrollA/volumes/scan01.vcd3d.zarr/0"
        _populate_synthetic_v3_volume(fake_env.feed_lib, v3_path)
        vm1 = ct.CachedVolumeMeta(v3_path, rf, fake_env.cache_dir)
        assert vm1.v3 is True and vm1.r == 2 and vm1.c == 4
        # Remove from fake S3 to prove second CachedVolumeMeta reads cached zarr.json on disk
        saved_zj = fake_env.feed_lib.objects.pop(f"{v3_path}/zarr.json")
        vm2 = ct.CachedVolumeMeta(v3_path, rf, fake_env.cache_dir)
        assert vm2.v3 is True and vm2.sh == (16, 8, 8)
        fake_env.feed_lib.put(f"{v3_path}/zarr.json", saved_zj)

        # 3) "-masked.zarr/" auto-upgrade to "-masked-fast-q1-c64-v0.3.2.vcd3d.zarr"
        masked_req = "SynthScrollB/volumes/20260101000000-masked.zarr/0"
        fast_pk = "SynthScrollB/volumes/20260101000000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0"
        v2_hdr = {
            "zarr_format": 2,
            "shape": [128, 128, 128],
            "chunks": [64, 64, 64],
            "dtype": "|u1",
            "compressor": {"id": "blosc"},
            "filters": None,
        }
        fake_env.feed_lib.put(f"{masked_req}/.zarray", json.dumps(v2_hdr).encode("utf-8"))
        # First put mismatched shape in fast_pk so upgrade is rejected -> falls back to compressed v2
        bad_fast = make_v3_zarr_meta(shape=(64, 64, 64), shard_dim=256, chunk_dim=64)
        fake_env.feed_lib.put(f"{fast_pk}/zarr.json", json.dumps(bad_fast).encode("utf-8"))
        vm_no_upg = ct.CachedVolumeMeta(masked_req, rf, fake_env.cache_dir)
        assert vm_no_upg.v3 is False and vm_no_upg.raw_v2 is False

        # Now put matching c=64 vcd3d metadata -> upgrades cleanly to v3!
        masked_req2 = "SynthScrollC/volumes/20260102000000-masked.zarr/0"
        fast_pk2 = "SynthScrollC/volumes/20260102000000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0"
        fake_env.feed_lib.put(f"{masked_req2}/.zarray", json.dumps(v2_hdr).encode("utf-8"))
        good_fast = make_v3_zarr_meta(shape=(128, 128, 128), shard_dim=128, chunk_dim=64)
        fake_env.feed_lib.put(f"{fast_pk2}/zarr.json", json.dumps(good_fast).encode("utf-8"))
        vm_upg = ct.CachedVolumeMeta(masked_req2, rf, fake_env.cache_dir)
        assert vm_upg.v3 is True and vm_upg.path == fast_pk2

        # 4) ensure_indices: early return on v2 or empty qs, corrupt on-disk index recovery, truncated S3 index error
        vm_no_upg.ensure_indices([(0, 0, 0)])
        vm1.ensure_indices([])

        vdir = ct.vol_cache_dir(fake_env.cache_dir, v3_path)
        idx_p = Path(vdir) / "c" / "0" / "0" / "0" / "index.bin"
        idx_p.parent.mkdir(parents=True, exist_ok=True)
        idx_p.write_bytes(b"corrupt_short")  # Corrupt length on disk -> triggers S3 re-fetch

        # Simulate OSError reading index.bin on shard (0,0,0) once
        real_open = open

        def flaky_open(p, *a, **kw):
            if str(p) == str(idx_p) and flaky_open.fail_once:
                flaky_open.fail_once = False
                raise OSError("transient disk error")
            return real_open(p, *a, **kw)

        flaky_open.fail_once = True
        with mock.patch("builtins.open", flaky_open):
            vm1.ensure_indices([(0, 0, 0), (1, 0, 0)])
        assert vm1.ix[(0, 0, 0)] is not None
        assert vm1.ix[(1, 0, 0)] is None
        # Second call hits in-memory self.ix cache
        vm1.ensure_indices([(0, 0, 0)])

        # Fresh CachedVolumeMeta loads valid index.bin directly from disk
        idx_p.unlink()
        vm3 = ct.CachedVolumeMeta(v3_path, rf, fake_env.cache_dir)
        vm3.ensure_indices([(0, 0, 0)])
        assert idx_p.is_file()
        vm4 = ct.CachedVolumeMeta(v3_path, rf, fake_env.cache_dir)
        vm4.ensure_indices([(0, 0, 0)])
        assert vm4.ix[(0, 0, 0)] is not None

        # Truncated shard index from S3 raises IOError
        fake_env.feed_lib.put(f"{v3_path}/c/9/9/9", b"short")
        fake_env.feed_lib.short_read_keys.add(f"{v3_path}/c/9/9/9")
        with pytest.raises(IOError, match="Truncated shard index"):
            vm4.ensure_indices([(9, 9, 9)])
        fake_env.feed_lib.short_read_keys.clear()
    finally:
        rf.close()


def test_box_and_shard_spec_parsers():
    assert ct.parse_box("0:8, 4:12, 0:4") == (slice(0, 8), slice(4, 12), slice(0, 4))
    with pytest.raises(ValueError, match="must be z0:z1"):
        ct.parse_box("0:8,4:12")
    with pytest.raises(ValueError, match="Invalid range"):
        ct.parse_box("0-8,0:4,0:4")
    with pytest.raises(ValueError, match="Empty/inverted"):
        ct.parse_box("8:8,0:4,0:4")

    assert ct.chunks_for_box((16, 8, 8), 4, (slice(0, 8), slice(0, 4), slice(0, 4))) == [
        (0, 0, 0),
        (1, 0, 0),
    ]
    assert ct.chunks_for_box((16, 8, 8), 4, (slice(32, 40), slice(0, 4), slice(0, 4))) == []

    assert ct.parse_shard_spec(None) == (0, 1)
    assert ct.parse_shard_spec("1/3") == (1, 3)
    with pytest.raises(ValueError, match="must be i/N"):
        ct.parse_shard_spec("bad")
    with pytest.raises(ValueError, match="Invalid --shard-idx"):
        ct.parse_shard_spec("2/2")


def test_prefetch_to_shared_v3_coalescing_multinode_and_errors(fake_env):
    v3_path = "SynthScrollD/volumes/scan.vcd3d.zarr/0"
    # Use 80 KiB gap between sub-chunks so max_gap_bytes=65536 splits segments into multiple .seg files
    _populate_synthetic_v3_volume(fake_env.feed_lib, v3_path, gap_bytes=70000)
    rf = ct._RawS3Feed(threads=4, feed_so=fake_env.feed_so)
    try:
        vm = ct.CachedVolumeMeta(v3_path, rf, fake_env.cache_dir)

        # Empty coords
        st_empty = ct.prefetch_to_shared(vm, [], cache_dir=fake_env.cache_dir)
        assert st_empty["chunks_requested"] == 0

        coords = ct.chunks_for_box(vm.sh, vm.c, (slice(0, 16), slice(0, 8), slice(0, 8)))

        # Dry-run check
        st_dry = ct.prefetch_to_shared(
            vm, coords, cache_dir=fake_env.cache_dir, max_gap_bytes=65536, dry_run=True
        )
        assert st_dry["chunks_present"] == 6
        assert st_dry["chunks_empty"] == 10  # 2 empty/NONE in shard 0 + 8 in missing shard 1
        assert st_dry["segments_planned"] == 6
        assert st_dry["segments_written"] == 0

        # Short S3 read raises IOError
        fake_env.feed_lib.short_read_keys.add(f"{v3_path}/c/0/0/0")
        with pytest.raises(IOError, match="Short S3 read"):
            ct.prefetch_to_shared(
                vm, [(0, 0, 0)], cache_dir=fake_env.cache_dir, ahead=1
            )
        fake_env.feed_lib.short_read_keys.clear()

        # Multi-node ring partitioning: node 0/2 (ahead=1 serial) and node 1/2 (ahead=4 threaded)
        s0 = ct.prefetch_to_shared(
            vm,
            coords,
            cache_dir=fake_env.cache_dir,
            shard_idx=0,
            shard_total=2,
            max_gap_bytes=65536,
            ahead=1,
        )
        s1 = ct.prefetch_to_shared(
            vm,
            coords,
            cache_dir=fake_env.cache_dir,
            shard_idx=1,
            shard_total=2,
            max_gap_bytes=65536,
            ahead=4,
        )
        assert s0["segments_written"] + s1["segments_written"] == 6

        # Re-running with skip_cached=True and larger gap (coalescing spans) skips already covered or coalesces
        s_skip = ct.prefetch_to_shared(
            vm, coords, cache_dir=fake_env.cache_dir, max_gap_bytes=65536, skip_cached=True
        )
        assert s_skip["segments_skipped_cached"] == 6
        assert s_skip["segments_written"] == 0

        # Also test coalescing across small gaps (max_gap_bytes=100_000 merges adjacent spans)
        cdir2 = str(fake_env.tmp_path / "coalesced_cache")
        vm_c = ct.CachedVolumeMeta(v3_path, rf, cdir2)
        s_coal = ct.prefetch_to_shared(
            vm_c, coords, cache_dir=cdir2, max_gap_bytes=100_000, ahead=2
        )
        assert s_coal["segments_written"] == 1
    finally:
        rf.close()


def test_prefetch_to_shared_v2_raw_and_compressed_error(fake_env):
    rf = ct._RawS3Feed(threads=4, feed_so=fake_env.feed_so)
    try:
        # Compressed Zarr v2 -> ValueError
        comp_path = "SynthV2Comp/0"
        fake_env.feed_lib.put(
            f"{comp_path}/.zarray",
            json.dumps(
                {
                    "zarr_format": 2,
                    "shape": [8, 8, 8],
                    "chunks": [4, 4, 4],
                    "compressor": {"id": "zlib"},
                    "filters": None,
                }
            ).encode("utf-8"),
        )
        vm_comp = ct.CachedVolumeMeta(comp_path, rf, fake_env.cache_dir)
        with pytest.raises(ValueError, match="compressed Zarr v2"):
            ct.prefetch_to_shared(vm_comp, [(0, 0, 0)], cache_dir=fake_env.cache_dir)

        # Raw uncompressed Zarr v2
        raw_path = "SynthV2Raw/0"
        fake_env.feed_lib.put(
            f"{raw_path}/.zarray",
            json.dumps(
                {
                    "zarr_format": 2,
                    "shape": [8, 4, 4],
                    "chunks": [4, 4, 4],
                    "dimension_separator": ".",
                    "compressor": None,
                    "filters": None,
                }
            ).encode("utf-8"),
        )
        c0 = bytes(range(64))
        c1 = bytes(range(64, 128))
        fake_env.feed_lib.put(f"{raw_path}/0.0.0", c0)
        fake_env.feed_lib.put(f"{raw_path}/1.0.0", c1)

        vm_raw = ct.CachedVolumeMeta(raw_path, rf, fake_env.cache_dir)
        assert vm_raw.raw_v2 is True

        # Dry run
        st_dry = ct.prefetch_to_shared(vm_raw, [(0, 0, 0), (1, 0, 0)], cache_dir=fake_env.cache_dir, dry_run=True)
        assert st_dry["segments_planned"] == 2 and st_dry["segments_written"] == 0

        # Short v2 read raises IOError
        fake_env.feed_lib.short_read_keys.add(f"{raw_path}/0.0.0")
        with pytest.raises(IOError, match="Short v2 read"):
            ct.prefetch_to_shared(vm_raw, [(0, 0, 0)], cache_dir=fake_env.cache_dir)
        fake_env.feed_lib.short_read_keys.clear()

        # Fetch and write, then verify skip_cached=True skips both
        st_ok = ct.prefetch_to_shared(vm_raw, [(0, 0, 0), (1, 0, 0)], cache_dir=fake_env.cache_dir, ahead=2)
        assert st_ok["segments_written"] == 2
        st_cached = ct.prefetch_to_shared(vm_raw, [(0, 0, 0), (1, 0, 0)], cache_dir=fake_env.cache_dir)
        assert st_cached["segments_skipped_cached"] == 2 and st_cached["segments_written"] == 0
    finally:
        rf.close()


# ---------------------------------------------------------------------------
# 4. SharedDiskFeed (how=0, how=1, how=2, parallel unpack, corruption, fallback)
# ---------------------------------------------------------------------------


def test_shared_disk_feed_how0_how2_and_raw_disk_errors(fake_env):
    v3_path = "SynthFeed0/volumes/scan.vcd3d.zarr/0"
    _populate_synthetic_v3_volume(fake_env.feed_lib, v3_path)
    raw_path = "SynthFeedV2/0"
    fake_env.feed_lib.put(
        f"{raw_path}/.zarray",
        json.dumps(
            {
                "zarr_format": 2,
                "shape": [8, 4, 4],
                "chunks": [4, 4, 4],
                "compressor": None,
                "filters": None,
            }
        ).encode("utf-8"),
    )
    chunk0 = bytes((i * 3) & 0xFF for i in range(64))
    chunk1 = bytes((i * 5) & 0xFF for i in range(64))
    fake_env.feed_lib.put(f"{raw_path}/0.0.0", chunk0)
    fake_env.feed_lib.put(f"{raw_path}/1.0.0", chunk1)

    rf = ct._RawS3Feed(threads=4, feed_so=fake_env.feed_so)
    try:
        vm3 = ct.CachedVolumeMeta(v3_path, rf, fake_env.cache_dir)
        ct.prefetch_to_shared(vm3, [(0, 0, 0)], cache_dir=fake_env.cache_dir)
        vm2 = ct.CachedVolumeMeta(raw_path, rf, fake_env.cache_dir)
        ct.prefetch_to_shared(vm2, [(0, 0, 0)], cache_dir=fake_env.cache_dir)
    finally:
        rf.close()

    # offline_only=True raises FileNotFoundError on miss
    off_feed = ct.SharedDiskFeed(
        cache_dir=fake_env.cache_dir,
        vcd_so=fake_env.vcd_so,
        unpack_threads=1,
        offline_only=True,
    )
    try:
        assert off_feed.raw([], 16) == []
        assert off_feed.get([], [], [], 0, [], [], [], [], [], []).size == 0
        with pytest.raises(ValueError, match="Unsupported how=9"):
            off_feed.get(["k"], [0], [0], 9, [0], [1], [0], [0], [4], [0])

        # Local disk hits for zarr.json, .zarray, index.bin tail, .seg range, and raw v2 .bin
        idx_len = vm3.idx_len
        spans = off_feed.raw(
            [
                (f"{v3_path}/zarr.json", 0, 0),
                (f"{raw_path}/.zarray", 0, 0),
                (f"{v3_path}/c/0/0/0", -idx_len, 0),
                (f"{v3_path}/c/0/0/0", 0, 4),
                (f"{raw_path}/0.0.0", 0, 0),
            ],
            4096,
        )
        assert all(s is not None for s in spans)
        assert len(spans[2]) == idx_len
        assert spans[3] == VCD3_MAGIC
        assert spans[4] == chunk0

        # Miss in offline_only mode raises FileNotFoundError
        with pytest.raises(FileNotFoundError, match="offline_only=True"):
            off_feed.raw([(f"{v3_path}/c/9/9/9", 0, 16)], 64)
    finally:
        off_feed.close()

    # Online SharedDiskFeed with write_through=True and lazy default _RawS3Feed fallback
    feed = ct.SharedDiskFeed(
        cache_dir=fake_env.cache_dir,
        feed_so=fake_env.feed_so,
        vcd_so=fake_env.vcd_so,
        unpack_threads=2,
        write_through=True,
    )
    try:
        # how=0 mix: disk hit, room-too-small fallback, missing-file fallback, 404 None
        out = feed.raw(
            [
                (f"{v3_path}/zarr.json", 0, 0),
                (f"{v3_path}/missing_meta/zarr.json", 0, 0),
                ("plain_no_slash_key", 0, 0),
            ],
            4096,
        )
        assert out[0] is not None and out[1] is None and out[2] is None

        # how=0 where disk hit exceeds room -> falls back to S3 (truncated to room)
        tiny = np.empty(4, dtype="u1")
        got_tiny = feed.get([f"{v3_path}/zarr.json"], [0], [0], 0, [0], [1], [0], [0], [4], [tiny.ctypes.data])
        assert int(got_tiny[0]) == 4

        # how=2: chunk 0.0.0 from disk, chunk 1.0.0 from S3 with write-through to disk!
        dst_v2 = np.empty((2, 64), dtype="u1")
        ptrs = dst_v2.ctypes.data + np.arange(2, dtype="u8") * np.uint64(64)
        got_v2 = feed.get(
            [f"{raw_path}/0.0.0", f"{raw_path}/1.0.0"],
            [0, 0],
            [0, 0],
            2,
            [0, 1],
            [1, 1],
            [0, 0],
            [0, 0],
            [64, 64],
            ptrs,
        )
        assert got_v2.tolist() == [64, 64]
        assert dst_v2[0].tobytes() == chunk0
        assert dst_v2[1].tobytes() == chunk1
        wt_file = ct.raw_v2_cache_path(fake_env.cache_dir, f"{raw_path}/1.0.0")
        assert wt_file is not None and Path(wt_file).read_bytes() == chunk1

        # _read_raw_disk & _read_seg_bytes edge/error branches
        assert feed._read_raw_disk(f"{v3_path}/c/0/0/0", -(idx_len + 9999), 0) is None
        assert feed._read_raw_disk("plainkey", 5, 10) is None

        sdir = ct.shard_cache_dir(fake_env.cache_dir, f"{v3_path}/c/0/0/0")
        assert sdir is not None
        # Create truncated .seg claiming 500..600 with only 5 bytes
        bad_seg = Path(sdir) / f"{500000:012d}_{500100:012d}.seg"
        bad_seg.write_bytes(b"short")
        feed._seg_idx.invalidate(sdir)
        assert feed._read_seg_bytes(sdir, 500000, 500050) is None
        bad_seg.unlink()

        # pread raising OSError in _read_seg_bytes
        feed._seg_idx.invalidate(sdir)
        with mock.patch.object(feed._fds, "pread", side_effect=OSError("pread fail")):
            assert feed._read_seg_bytes(sdir, 0, 10) is None

        # builtins.open raising OSError on zarr.json, index.bin, and raw v2 .bin
        with mock.patch("builtins.open", side_effect=OSError("io fail")):
            assert feed._read_raw_disk(f"{v3_path}/zarr.json", 0, 0) is None
            assert feed._read_raw_disk(f"{v3_path}/c/0/0/0", -idx_len, 0) is None
            assert feed._read_raw_disk(f"{raw_path}/0.0.0", 0, 0) is None

        st = feed.stats_ext()
        assert st["disk_hits"] >= 2
        assert st["s3_fallback_calls"] >= 2
    finally:
        feed.close()


def test_shared_disk_feed_how1_parallel_hits_coalesced_misses_and_corruption(fake_env):
    """Exercise how=1 multi-segment pread, >=8 parallel vc_decompress, >16 contiguous S3 misses, and corrupt chunk detection."""
    vol_path = "SynthHow1/volumes/scan.vcd3d.zarr/0"
    # Build 2 shards (r=3, c=2 -> 27 sub-chunks per shard, 8 bytes per chunk)
    c = 2
    c3 = c ** 3
    r = 3
    meta = make_v3_zarr_meta(shape=(12, 6, 6), shard_dim=6, chunk_dim=2)
    fake_env.feed_lib.put(f"{vol_path}/zarr.json", json.dumps(meta).encode("utf-8"))

    def make_shard(seed: int):
        chunks = {}
        raws = {}
        spans_order = []
        for idx in range(20):
            iz, iy, ix = idx // 9, (idx // 3) % 3, idx % 3
            raw = bytes(((seed * 13 + idx * 7 + b) & 0xFF) for b in range(c3))
            comp = encode_vcd3_chunk(raw)
            chunks[(iz, iy, ix)] = comp
            raws[(iz, iy, ix)] = raw
            spans_order.append((iz, iy, ix))
        blob, spans = build_v3_shard_blob(r=r, chunks=chunks)
        return blob, raws, spans, spans_order

    blob0, raws0, spans0, order0 = make_shard(1)
    blob1, raws1, spans1, order1 = make_shard(2)
    blob2, raws2, spans2, order2 = make_shard(3)
    fake_env.feed_lib.put(f"{vol_path}/c/0/0/0", blob0)
    fake_env.feed_lib.put(f"{vol_path}/c/1/0/0", blob1)
    fake_env.feed_lib.put(f"{vol_path}/c/2/0/0", blob2)

    # Pre-populate shard 0 (split into two non-adjacent runs >64 KiB if needed, or two .seg files across shard 0 and shard 1)
    # Write .seg for first 6 chunks of shard 0, and first 6 chunks of shard 1 -> 12 disk hits across 2 groups (>=8 triggers parallel _dec_batch & >1 groups triggers parallel _read_group!)
    sdir0 = Path(ct.vol_cache_dir(fake_env.cache_dir, vol_path)) / "c" / "0" / "0" / "0"
    sdir1 = Path(ct.vol_cache_dir(fake_env.cache_dir, vol_path)) / "c" / "1" / "0" / "0"
    sdir0.mkdir(parents=True, exist_ok=True)
    sdir1.mkdir(parents=True, exist_ok=True)

    end0 = spans0[order0[5]][0] + spans0[order0[5]][1]
    end1 = spans1[order1[5]][0] + spans1[order1[5]][1]
    (sdir0 / f"{0:012d}_{end0:012d}.seg").write_bytes(blob0[:end0])
    (sdir1 / f"{0:012d}_{end1:012d}.seg").write_bytes(blob1[:end1])

    # Also add a Synthetic far-offset .seg in sdir0 (> 65536 gap) to test multi-run loop inside _read_group
    far_base = 200_000
    far_comp = encode_vcd3_chunk(b"FAR_DATA")
    (sdir0 / f"{far_base:012d}_{far_base + len(far_comp):012d}.seg").write_bytes(far_comp)

    ext_fb = ct._RawS3Feed(threads=4, feed_so=fake_env.feed_so)
    feed = ct.SharedDiskFeed(
        cache_dir=fake_env.cache_dir,
        vcd_so=fake_env.vcd_so,
        unpack_threads=3,
        fallback_feed=ext_fb,
    )
    try:
        # Build a combined how=1 request batch:
        # - Key 0: 6 cached chunks in shard 0 + far_base chunk
        # - Key 1: 6 cached chunks in shard 1
        # - Key 2: 18 contiguous uncached chunks in shard 2 (exercises >16 run splitting in miss coalescer!)
        keys = [
            f"{vol_path}/c/0/0/0",
            f"{vol_path}/c/1/0/0",
            f"{vol_path}/c/2/0/0",
        ]
        offs: List[int] = []
        lns: List[int] = []
        expected: List[bytes] = []

        # Key 0 parts (7 parts; reverse first two to exercise items.sort & run merging)
        k0_coords = [order0[1], order0[0]] + order0[2:6]
        for pos in k0_coords:
            o, ln = spans0[pos]
            offs.append(o)
            lns.append(ln)
            expected.append(raws0[pos])
        offs.append(far_base)
        lns.append(len(far_comp))
        expected.append(b"FAR_DATA")

        # Key 1 parts (6 parts)
        for pos in order1[:6]:
            o, ln = spans1[pos]
            offs.append(o)
            lns.append(ln)
            expected.append(raws1[pos])

        # Key 2 parts (18 contiguous S3 misses -> split into 16 + 2!)
        for pos in order2[:18]:
            o, ln = spans2[pos]
            offs.append(o)
            lns.append(ln)
            expected.append(raws2[pos])

        total_parts = len(expected)
        out_buf = np.zeros((total_parts, c3), dtype="u1")
        ptrs = out_buf.ctypes.data + np.arange(total_parts, dtype="u8") * np.uint64(c3)

        feed.get(
            keys,
            [0, 0, 0],
            [0, 0, 0],
            1,
            [0, 7, 13],
            [7, 6, 18],
            offs,
            lns,
            [c3] * total_parts,
            ptrs,
        )
        for idx_p, exp in enumerate(expected):
            assert out_buf[idx_p].tobytes() == exp

        # Simulate pread OSError during how=1 _read_group -> falls back cleanly to S3!
        out_fb = np.zeros(c3, dtype="u1")
        o0, l0 = spans0[order0[0]]
        with mock.patch.object(feed._fds, "pread", side_effect=OSError("nfs stale")):
            feed.get(
                [f"{vol_path}/c/0/0/0"],
                [0],
                [0],
                1,
                [0],
                [1],
                [o0],
                [l0],
                [c3],
                [out_fb.ctypes.data],
            )
        assert out_fb.tobytes() == raws0[order0[0]]

        # Corrupt .seg bytes on disk -> vc_decompress fails checksum -> raises IOError
        corrupt_sdir = Path(ct.vol_cache_dir(fake_env.cache_dir, vol_path)) / "c" / "8" / "0" / "0"
        corrupt_sdir.mkdir(parents=True, exist_ok=True)
        bad_payload = VCD3_MAGIC + b"corrupted_zlib_stream_data"
        (corrupt_sdir / f"{0:012d}_{len(bad_payload):012d}.seg").write_bytes(bad_payload)
        with pytest.raises(IOError, match="failed vc_decompress"):
            feed.get(
                [f"{vol_path}/c/8/0/0"],
                [0],
                [0],
                1,
                [0],
                [1],
                [0],
                [len(bad_payload)],
                [c3],
                [out_fb.ctypes.data],
            )
    finally:
        feed.close()
        # External fallback_feed must NOT be closed by SharedDiskFeed.close()
        assert ext_fb.h is not None
        ext_fb.close()

    # Exercise __del__ exception safety
    feed.close = lambda: (_ for _ in ()).throw(RuntimeError("ignore in __del__"))  # type: ignore[method-assign]
    feed.__del__()


# ---------------------------------------------------------------------------
# 5. Cache inspection, explicit & LRU eviction, load_requests, CLI main()
# ---------------------------------------------------------------------------


def test_cache_stats_and_eviction(tmp_path: Path):
    assert ct._list_existing_segs(str(tmp_path / "missing_sdir")) == []

    cdir = str(tmp_path / "ct_cache")
    # Non-existent cache root
    assert ct.cache_stats(cdir)["total_bytes"] == 0
    assert ct.evict_cache(cdir, max_gb=1.0)["mode"] == "noop"
    assert ct.evict_cache(cdir, max_gb=None)["mode"] == "noop"

    root_v1 = tmp_path / "ct_cache" / ct.CACHE_SCHEMA
    root_v1.mkdir(parents=True)
    (root_v1 / "stray_file.txt").write_text("ignore", encoding="utf-8")

    v1_dir = Path(ct.vol_cache_dir(cdir, "SynthEvictA/0"))
    v2_dir = Path(ct.vol_cache_dir(cdir, "SynthEvictB/0"))
    (v1_dir / "c" / "0" / "0" / "0").mkdir(parents=True)
    (v2_dir / "raw").mkdir(parents=True)

    seg_old = v1_dir / "c" / "0" / "0" / "0" / f"{0:012d}_{1000:012d}.seg"
    seg_mid = v1_dir / "c" / "0" / "0" / "0" / f"{1000:012d}_{2000:012d}.seg"
    bin_new = v2_dir / "raw" / "0.0.0.bin"
    dangling = v2_dir / "raw" / "vanished.bin"
    tmp_active = v1_dir / f"{ct.TMP_PREFIX}host.1.1.1"
    meta_file = v1_dir / "zarr.json"

    seg_old.write_bytes(b"A" * 1000)
    seg_mid.write_bytes(b"B" * 1000)
    bin_new.write_bytes(b"C" * 1000)
    dangling.symlink_to(tmp_path / "does_not_exist")
    tmp_active.write_bytes(b"T" * 999)
    meta_file.write_bytes(b"{}")

    os.utime(seg_old, (1000, 1000))
    os.utime(seg_mid, (2000, 2000))
    os.utime(bin_new, (3000, 3000))

    st = ct.cache_stats(cdir)
    # .tmp.* and vanished symlink excluded; 3 data files (3000B) + zarr.json (2B) = 3002B across 4 files
    assert st["total_bytes"] == 3002
    assert st["files"] == 4

    # LRU no-op when total <= max_bytes
    res_under = ct.evict_cache(cdir, max_gb=1e-5)  # 10_000 bytes
    assert res_under["removed_files"] == 0

    # LRU dry-run down to 1500 bytes -> plans evicting seg_old + seg_mid (2000B), leaves files intact
    res_dry = ct.evict_cache(cdir, max_gb=1.5e-6, dry_run=True)
    assert res_dry["removed_files"] == 2
    assert seg_old.exists() and seg_mid.exists()

    # Simulate transient unlink OSError on seg_old -> skips seg_old and unlinks seg_mid
    real_unlink = os.unlink

    def unlink_once_fail(p):
        if str(p) == str(seg_old):
            raise OSError("busy")
        return real_unlink(p)

    with mock.patch.object(ct.os, "unlink", unlink_once_fail):
        res_part = ct.evict_cache(cdir, max_gb=2.0e-6, dry_run=False)
    assert res_part["removed_files"] == 1
    assert not seg_mid.exists() and seg_old.exists() and bin_new.exists() and tmp_active.exists()

    # Real LRU eviction removing seg_old down to 1000 bytes
    res_lru = ct.evict_cache(cdir, max_gb=1.0e-6, dry_run=False)
    assert res_lru["removed_files"] == 1
    assert not seg_old.exists() and bin_new.exists() and meta_file.exists() and tmp_active.exists()

    # Explicit volume eviction (dry-run then actual)
    ev_dry = ct.evict_cache(cdir, evict_volume="SynthEvictB/0", dry_run=True)
    assert ev_dry["mode"] == "explicit_volume" and ev_dry["removed_files"] == 1
    assert v2_dir.is_dir()

    ev_real = ct.evict_cache(cdir, evict_volume="SynthEvictB/0", dry_run=False)
    assert ev_real["removed_files"] == 1 and not v2_dir.exists()


def test_load_requests_cli_main_and_dunder_main(fake_env, monkeypatch: pytest.MonkeyPatch, capsys):
    v3_path = "SynthCLI/volumes/scan.vcd3d.zarr/0"
    _populate_synthetic_v3_volume(fake_env.feed_lib, v3_path)

    req_dir = fake_env.tmp_path / "reqs"
    req_dir.mkdir()
    (req_dir / "01.json").write_text(
        json.dumps(
            [
                {"volume": v3_path, "box": "0:4,0:4,0:4"},
                {"volume": v3_path, "boxes": ["4:8,0:4,0:4"]},
                {"volume": v3_path, "boxes": []},
            ]
        ),
        encoding="utf-8",
    )
    (req_dir / "02.json").write_text(
        json.dumps({"volume": v3_path, "box": "0:4,4:8,0:4"}),
        encoding="utf-8",
    )
    loaded = ct.load_requests(str(req_dir))
    assert len(loaded) == 4
    assert len(ct.load_requests(str(req_dir / "02.json"))) == 1

    # CLI error when no action flags supplied
    with pytest.raises(SystemExit):
        ct.main(["--cache-dir", fake_env.cache_dir])

    # CLI --volume + --box
    rc = ct.main(
        [
            "--cache-dir",
            fake_env.cache_dir,
            "--volume",
            v3_path,
            "--box",
            "0:4,0:4,0:4",
            "--feed-so",
            fake_env.feed_so,
            "--threads",
            "4",
            "--ahead",
            "2",
        ]
    )
    assert rc == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["total_bytes_written"] > 0

    # CLI --requests directory
    rc = ct.main(
        [
            "--cache-dir",
            fake_env.cache_dir,
            "--requests",
            str(req_dir),
            "--feed-so",
            fake_env.feed_so,
        ]
    )
    assert rc == 0
    out2 = json.loads(capsys.readouterr().out)
    assert len(out2["jobs"]) == 3

    # CLI --stats
    assert ct.main(["--cache-dir", fake_env.cache_dir, "--stats"]) == 0
    st_out = json.loads(capsys.readouterr().out)
    assert st_out["total_bytes"] > 0

    # CLI --evict-volume
    assert ct.main(["--cache-dir", fake_env.cache_dir, "--evict-volume", v3_path, "--dry-run"]) == 0
    ev_out = json.loads(capsys.readouterr().out)
    assert ev_out["mode"] == "explicit_volume"

    # __main__ entrypoint via runpy.run_path
    monkeypatch.setattr(sys, "argv", ["prefetch.py", "--cache-dir", fake_env.cache_dir, "--stats"])
    buf = io.StringIO()
    with mock.patch.object(sys, "stdout", buf):
        with pytest.raises(SystemExit) as excinfo:
            runpy.run_path(str(Path(ct.__file__).resolve()), run_name="__main__")
    assert excinfo.value.code == 0
    assert json.loads(buf.getvalue())["cache_dir"] == fake_env.cache_dir
