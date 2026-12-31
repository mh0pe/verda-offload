"""Deterministic synthetic tests for join_unroll_opt.slab_extract and package exports."""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import struct
import sys
import types
from typing import Dict, List, Optional, Tuple
import urllib.error
import urllib.request

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import join_unroll_opt as juo  # noqa: E402
from join_unroll_opt import slab_extract as se  # noqa: E402
from join_unroll_opt import wrap_clamped_tracer as wct  # noqa: E402
from vesuvius_core import scans as vc_scans  # noqa: E402


def test_package_exports() -> None:
    expected = {
        "slab_extract",
        "wrap_clamped_tracer",
        "ArrayBoxReader",
        "CoalescedVcd3dBoxReader",
        "ScanBoxReader",
        "TraceConfig",
        "apply_radial_film_mask_fast",
        "build_film_radial_cutoff",
        "coalesce_byte_spans",
        "compute_dip_proxy",
        "estimate_wrap_spacing",
        "evaluate_against_reference",
        "fit_low_order_corridor",
        "frame_from_normal",
        "grow_fifo_baseline",
        "rotate_axis_angle",
        "sample_oriented_slab",
        "structure_tensor_along_layers",
        "trace_wrap_clamped",
    }
    assert expected.issubset(set(juo.__all__))
    for name in expected:
        assert hasattr(juo, name)


def test_rotate_axis_angle_and_frame_from_normal() -> None:
    v = np.array([1.0, 0.0, 0.0])
    r90 = se.rotate_axis_angle(v, [0.0, 0.0, 2.5], 90.0)
    np.testing.assert_allclose(r90, [0.0, 1.0, 0.0], atol=1e-12)

    r360 = se.rotate_axis_angle([1.2, -3.4, 5.6], [1.0, 2.0, -1.0], 360.0)
    np.testing.assert_allclose(r360, [1.2, -3.4, 5.6], atol=1e-12)

    for normal in (
        [0.0, 3.0, 4.0],
        [0.2, -0.7, 0.5],
        [0.98, 0.1, -0.05],  # |w_z| > 0.9 triggers +y anchor fallback
        [-1.0, 0.0, 0.0],
    ):
        u, v_ax, w = se.frame_from_normal(normal)
        basis = np.stack([u, v_ax, w], axis=0)
        np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(np.cross(u, v_ax), w, atol=1e-12)

    with pytest.raises(ValueError, match="3-element"):
        se.rotate_axis_angle([1.0, 2.0], [0.0, 0.0, 1.0], 15.0)
    with pytest.raises(ValueError, match="non-zero"):
        se.rotate_axis_angle([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 15.0)
    with pytest.raises(ValueError, match="3-element"):
        se.frame_from_normal([1.0, 0.0])
    with pytest.raises(ValueError, match="non-zero"):
        se.frame_from_normal([0.0, 0.0, 0.0])


def test_array_box_reader_clamping_and_validation() -> None:
    raw = np.arange(5 * 6 * 7, dtype=np.uint8).reshape(5, 6, 7)
    with se.ArrayBoxReader(raw) as reader:
        assert reader.volume is raw
        assert reader.shape == (5, 6, 7)
        np.testing.assert_array_equal(reader.read_box(1, 4, 2, 5, 0, 6), raw[1:4, 2:5, 0:6])

        # Partial out-of-bounds read on both low and high sides
        padded = reader.read_box(-2, 7, -1, 6, 3, 9)
        assert padded.shape == (9, 7, 6)
        assert padded.dtype == np.uint8
        assert np.all(padded[:2] == 0)
        assert np.all(padded[7:] == 0)
        assert np.all(padded[:, :1] == 0)
        assert np.all(padded[:, :, 4:] == 0)
        np.testing.assert_array_equal(padded[2:7, 1:7, 0:4], raw[:, :, 3:7])

        # Completely disjoint out-of-bounds and empty boxes
        disjoint = reader.read_box(10, 12, 0, 3, 0, 3)
        assert disjoint.shape == (2, 3, 3) and not np.any(disjoint)
        empty = reader.read_box(2, 2, 0, 3, 0, 3)
        assert empty.shape == (0, 3, 3)

        with pytest.raises(ValueError, match="Invalid half-open box bounds"):
            reader.read_box(4, 2, 0, 2, 0, 2)

    # Non-uint8 input is clipped into [0, 255] uint8
    f_vol = np.array([[[-10.0, 128.0, 400.0]]], dtype=np.float32)
    f_reader = se.ArrayBoxReader(f_vol)
    np.testing.assert_array_equal(
        f_reader.read_box(0, 1, 0, 1, 0, 3),
        np.array([[[0, 128, 255]]], dtype=np.uint8),
    )

    with pytest.raises(ValueError, match="3D"):
        se.ArrayBoxReader(np.zeros((4, 4), dtype=np.uint8))


def test_scan_box_reader_fake_and_local_zarr_v2(tmp_path: Path) -> None:
    vol = (np.arange(8 * 8 * 8) % 251).astype(np.uint8).reshape(8, 8, 8)

    class FakeScanWithShape:
        def __init__(self) -> None:
            self.shape = [8, 8, 8]
            self.calls: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = []
            self.forgotten = 0

        def box(self, corner: Tuple[int, int, int], size: Tuple[int, int, int]) -> np.ndarray:
            self.calls.append((corner, size))
            z0, y0, x0 = corner
            dz, dy, dx = size
            return vol[z0 : z0 + dz, y0 : y0 + dy, x0 : x0 + dx]

        def forget(self) -> None:
            self.forgotten += 1

    fake = FakeScanWithShape()
    with se.ScanBoxReader(fake) as sbr:
        assert sbr.shape == (8, 8, 8)
        sub = sbr.read_box(-2, 5, 1, 10, 0, 4)
        assert sub.shape == (7, 9, 4)
        assert fake.calls == [((0, 1, 0), (5, 7, 4))]
        np.testing.assert_array_equal(sub[2:7, 0:7, 0:4], vol[0:5, 1:8, 0:4])
        assert np.all(sub[:2] == 0) and np.all(sub[:, 7:] == 0)
        assert sbr.read_box(20, 22, 0, 2, 0, 2).sum() == 0
        assert sbr.read_box(3, 3, 0, 2, 0, 2).shape == (0, 2, 2)
    assert fake.forgotten == 1

    # Minimal scan object without .shape or .forget
    class MinimalScan:
        def box(self, corner: Tuple[int, int, int], size: Tuple[int, int, int]) -> np.ndarray:
            return np.full(size, 42, dtype=np.uint8)

    min_reader = se.ScanBoxReader(MinimalScan())
    assert min_reader.shape is None
    out_min = min_reader.read_box(1, 3, 2, 5, 0, 4)
    assert out_min.shape == (2, 3, 4) and np.all(out_min == 42)
    min_reader.close()

    # Path-based initialization via vesuvius_core.scans.Scan on local Zarr v2
    zroot = tmp_path / "synth_scan.zarr" / "0"
    zroot.mkdir(parents=True)
    meta = {
        "shape": [8, 8, 8],
        "chunks": [4, 4, 4],
        "dtype": "|u1",
        "compressor": None,
        "dimension_separator": "/",
    }
    (zroot / ".zarray").write_text(json.dumps(meta))
    for cz in range(2):
        for cy in range(2):
            for cx in range(2):
                p = zroot / str(cz) / str(cy) / str(cx)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(
                    vol[cz * 4 : (cz + 1) * 4, cy * 4 : (cy + 1) * 4, cx * 4 : (cx + 1) * 4].tobytes()
                )
    path_reader = se.ScanBoxReader(tmp_path / "synth_scan.zarr", level=0)
    assert isinstance(path_reader.scan, vc_scans.Scan)
    np.testing.assert_array_equal(path_reader.read_box(2, 6, 1, 7, 3, 8), vol[2:6, 1:7, 3:8])
    path_reader.close()

    with pytest.raises(TypeError, match="box"):
        se.ScanBoxReader(object())


def _pack_xor_codec(arr: np.ndarray, xor_mask: int = 0x5A) -> bytes:
    """Simple reversible synthetic byte codec for offline .vcd3d.zarr tests."""
    return (np.asarray(arr, dtype=np.uint8).ravel() ^ xor_mask).tobytes()


def _unpack_xor_codec(raw: bytes, out_bytes: int, xor_mask: int = 0x5A) -> bytes:
    arr = np.frombuffer(raw, dtype=np.uint8) ^ xor_mask
    assert arr.size == out_bytes
    return arr.tobytes()


def _build_synthetic_vcd3d_store(
    vol: np.ndarray,
    shard_shape: Tuple[int, int, int] = (8, 8, 8),
    chunk_shape: Tuple[int, int, int] = (4, 4, 4),
    inter_chunk_pad: int = 128,
    big_gap_after_idx: int = 2,
    big_gap_bytes: int = 2048,
    index_location: str = "end",
    cke_name: str = "default",
) -> Tuple[Dict[str, bytes], str]:
    """Build an in-memory Zarr v3 sharded volume store with controlled byte gaps."""
    base = "synthetic/vol.vcd3d.zarr/0"
    Z, Y, X = vol.shape
    sz, sy, sx = shard_shape
    cz, cy, cx = chunk_shape
    rz, ry, rx = sz // cz, sy // cy, sx // cx

    zj = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [Z, Y, X],
        "data_type": "uint8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [sz, sy, sx]}},
        "chunk_key_encoding": {
            "name": cke_name,
            "configuration": {"separator": "/" if cke_name == "default" else "."},
        },
        "codecs": [
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [cz, cy, cx],
                    "index_location": index_location,
                    "codecs": [{"name": "vc_delta3d"}],
                },
            }
        ],
    }
    objects: Dict[str, bytes] = {f"{base}/zarr.json": json.dumps(zj).encode("utf-8")}

    idx_bytes_len = 16 * (rz * ry * rx) + 4
    base_offset = idx_bytes_len if index_location == "start" else 0

    for qz in range((Z + sz - 1) // sz):
        for qy in range((Y + sy - 1) // sy):
            for qx in range((X + sx - 1) // sx):
                sub_shard = vol[
                    qz * sz : (qz + 1) * sz,
                    qy * sy : (qy + 1) * sy,
                    qx * sx : (qx + 1) * sx,
                ]
                if not np.any(sub_shard):
                    # Leave completely empty shards absent from store
                    continue

                idx = np.full((rz, ry, rx, 2), (1 << 64) - 1, dtype="<u8")
                idx[..., 1] = 0
                body = bytearray()
                chunk_counter = 0
                for lz in range(rz):
                    for ly in range(ry):
                        for lx in range(rx):
                            kz = qz * rz + lz
                            ky = qy * ry + ly
                            kx = qx * rx + lx
                            ch = np.zeros((cz, cy, cx), dtype=np.uint8)
                            src = vol[
                                kz * cz : min(Z, (kz + 1) * cz),
                                ky * cy : min(Y, (ky + 1) * cy),
                                kx * cx : min(X, (kx + 1) * cx),
                            ]
                            if src.size > 0 and np.any(src):
                                ch[: src.shape[0], : src.shape[1], : src.shape[2]] = src
                                enc = _pack_xor_codec(ch)
                                off = base_offset + len(body)
                                body.extend(enc)
                                idx[lz, ly, lx, 0] = off
                                idx[lz, ly, lx, 1] = len(enc)
                                gap = (
                                    big_gap_bytes
                                    if chunk_counter == big_gap_after_idx
                                    else inter_chunk_pad
                                )
                                body.extend(b"\x00" * gap)
                                chunk_counter += 1

                idx_blob = idx.tobytes() + struct.pack("<I", 0)
                shard_blob = (
                    idx_blob + bytes(body)
                    if index_location == "start"
                    else bytes(body) + idx_blob
                )
                key = (
                    f"{base}/c/{qz}/{qy}/{qx}"
                    if cke_name == "default"
                    else f"{base}/{qz}.{qy}.{qx}"
                )
                objects[key] = shard_blob

    return objects, base


def _make_memory_fetcher(
    objects: Dict[str, bytes],
    calls: Optional[List[Tuple[str, Optional[int], Optional[int]]]] = None,
):
    def _fetch(key: str, start: Optional[int], end: Optional[int]) -> bytes:
        if calls is not None:
            calls.append((key, start, end))
        blob = objects.get(key)
        if blob is None:
            return b""
        if start is None and end is None:
            return blob
        if start is not None and start < 0:
            return blob[start:]
        s0 = 0 if start is None else start
        s1 = len(blob) if end is None else end + 1
        return blob[s0:s1]

    return _fetch


def test_coalesce_byte_spans() -> None:
    assert se.coalesce_byte_spans([], max_gap_bytes=128) == []
    assert se.coalesce_byte_spans([("a", 10, 0)], max_gap_bytes=128) == []

    entries = [
        ("c3", 1000, 50),
        ("c0", 100, 40),
        ("c1", 240, 60),  # gap = 240 - 140 = 100 <= 100 -> coalesced with c0
        ("c2", 401, 30),  # gap = 401 - 300 = 101 > 100 -> starts new group
    ]
    groups = se.coalesce_byte_spans(entries, max_gap_bytes=100)
    assert len(groups) == 3
    assert groups[0][0] == 100 and groups[0][1] == 300
    assert [e[0] for e in groups[0][2]] == ["c0", "c1"]
    assert groups[1][0] == 401 and groups[1][1] == 431
    assert groups[2][0] == 1000 and groups[2][1] == 1050

    with pytest.raises(ValueError, match="non-negative"):
        se.coalesce_byte_spans(entries, max_gap_bytes=-1)


def test_coalesced_vcd3d_reader_coalescing_multithread_and_caching() -> None:
    rng = np.random.default_rng(17)
    vol = rng.integers(0, 256, size=(16, 16, 16), dtype=np.uint8)
    # Zero out shard (1, 1, 1) completely to exercise missing-shard zero fill,
    # and zero out one inner chunk (0, 0, 1) inside shard (0, 0, 0) to exercise _NONE_U64!
    vol[8:, 8:, 8:] = 0
    vol[0:4, 0:4, 4:8] = 0

    objects, base = _build_synthetic_vcd3d_store(
        vol,
        shard_shape=(8, 8, 8),
        chunk_shape=(4, 4, 4),
        inter_chunk_pad=100,
        big_gap_after_idx=2,
        big_gap_bytes=2000,
    )

    calls_small_gap: List[Tuple[str, Optional[int], Optional[int]]] = []
    with se.CoalescedVcd3dBoxReader(
        base,
        max_gap_bytes=256,
        threads=2,
        range_fetcher=_make_memory_fetcher(objects, calls_small_gap),
        decompressor=_unpack_xor_codec,
    ) as r_split:
        got = r_split.read_box(-2, 18, 0, 16, 0, 16)
        assert got.shape == (20, 16, 16)
        np.testing.assert_array_equal(got[2:18], vol)
        assert np.all(got[:2] == 0) and np.all(got[18:] == 0)
        assert r_split.nonzero_chunks > 0

        # Shard (0,0,0) had a 2000-byte gap (> 256) so it issued 2 coalesced payload GETs
        s000_data_calls = [
            c for c in calls_small_gap if c[0] == f"{base}/c/0/0/0" and (c[1] or 0) >= 0
        ]
        assert len(s000_data_calls) == 2

        # Second read hits chunk cache without issuing any new range requests
        prev_reqs = r_split.requests_made
        np.testing.assert_array_equal(r_split.read_box(2, 10, 2, 10, 2, 10), vol[2:10, 2:10, 2:10])
        assert r_split.requests_made == prev_reqs

        # forget() clears chunk cache while keeping cached shard indices
        r_split.forget()
        np.testing.assert_array_equal(r_split.read_box(0, 4, 0, 4, 0, 4), vol[0:4, 0:4, 0:4])
        idx_calls = [
            c for c in calls_small_gap if c[0] == f"{base}/c/0/0/0" and (c[1] or 0) < 0
        ]
        assert len(idx_calls) == 1

        # Empty and completely out-of-bounds reads
        assert r_split.read_box(4, 4, 0, 4, 0, 4).shape == (0, 4, 4)
        assert not np.any(r_split.read_box(20, 24, 0, 4, 0, 4))

    # With max_gap_bytes=4096, shard (0,0,0) coalesces into a single payload GET;
    # also exercise threads=1 and ndarray-returning decompressor + start-located index + v2 keys!
    objects_start, base_start = _build_synthetic_vcd3d_store(
        vol,
        shard_shape=(8, 8, 8),
        chunk_shape=(4, 4, 4),
        inter_chunk_pad=100,
        big_gap_after_idx=2,
        big_gap_bytes=2000,
        index_location="start",
        cke_name="v2",
    )
    calls_wide_gap: List[Tuple[str, Optional[int], Optional[int]]] = []
    r_merged = se.CoalescedVcd3dBoxReader(
        base_start,
        max_gap_bytes=4096,
        threads=1,
        range_fetcher=_make_memory_fetcher(objects_start, calls_wide_gap),
        decompressor=lambda raw, n: np.frombuffer(_unpack_xor_codec(raw, n), dtype=np.uint8),
    )
    np.testing.assert_array_equal(r_merged.read_box(0, 16, 0, 16, 0, 16), vol)
    # 1 index read [0, idx_len-1] + 1 merged payload read on shard 0.0.0
    s000_v2_calls = [c for c in calls_wide_gap if c[0] == f"{base_start}/0.0.0"]
    assert len(s000_v2_calls) == 2

    # Shard whose index exists but only empty chunk (0, 0, 1) is requested -> 0 payload GETs
    calls_empty_chunk: List[Tuple[str, Optional[int], Optional[int]]] = []
    r_empty_ch = se.CoalescedVcd3dBoxReader(
        base,
        threads=1,
        range_fetcher=_make_memory_fetcher(objects, calls_empty_chunk),
        decompressor=_unpack_xor_codec,
    )
    zch = r_empty_ch.read_box(0, 4, 0, 4, 4, 8)
    assert zch.shape == (4, 4, 4) and not np.any(zch)
    assert [c for c in calls_empty_chunk if (c[1] is not None and c[1] >= 0)] == []


def test_coalesced_vcd3d_local_files_default_decompressors_and_http_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vol = np.zeros((8, 8, 8), dtype=np.uint8)
    vol[1:6, 2:7, 0:5] = 173
    objects, base = _build_synthetic_vcd3d_store(vol, shard_shape=(8, 8, 8), chunk_shape=(4, 4, 4))

    # Materialize as a Zarr v3 multiscale group on local disk (`zarr.json` group + `0/zarr.json`)
    group_dir = tmp_path / "local_test.vcd3d.zarr"
    (group_dir / "0").mkdir(parents=True)
    (group_dir / "zarr.json").write_text(json.dumps({"zarr_format": 3, "node_type": "group"}))
    for key, payload in objects.items():
        rel = key[len(base) :].lstrip("/")
        dst = group_dir / "0" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(payload)

    # 1) Default decompressor via fake `vc_delta3d` module + local `file://` URI
    class FakeDelta3D:
        def decode(self, raw: bytes) -> bytes:
            return _unpack_xor_codec(raw, 64)

    fake_vc_mod = types.ModuleType("vc_delta3d")
    fake_vc_mod.Delta3D = FakeDelta3D  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vc_delta3d", fake_vc_mod)
    monkeypatch.delenv("VC_DELTA3D_LIB", raising=False)

    with se.CoalescedVcd3dBoxReader(f"file://{group_dir}", threads=1) as local_reader:
        np.testing.assert_array_equal(local_reader.read_box(0, 8, 0, 8, 0, 8), vol)
        # Exercise _default_range_fetcher edge branches on small local file
        tiny = tmp_path / "tiny.bin"
        tiny.write_bytes(b"abcd")
        assert local_reader._default_range_fetcher(str(tiny), -10, None) == b"abcd"
        assert local_reader._default_range_fetcher(str(tiny), 1, None) == b"bcd"
        assert local_reader._default_range_fetcher(str(tmp_path / "missing.bin"), 0, 3) == b""

    # Wrong byte count from vc_delta3d.Delta3D.decode raises ValueError
    class BadDelta3D:
        def decode(self, raw: bytes) -> bytes:
            return b"short"

    bad_vc_mod = types.ModuleType("vc_delta3d")
    bad_vc_mod.Delta3D = BadDelta3D  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vc_delta3d", bad_vc_mod)
    with se.CoalescedVcd3dBoxReader(group_dir / "0", threads=1) as bad_dec_reader:
        with pytest.raises(ValueError, match="expected 64"):
            bad_dec_reader.read_box(0, 4, 0, 4, 0, 4)

    # 2) Default decompressor via $VC_DELTA3D_LIB ctypes hook (both success and error rc)
    class FakeCDLL:
        def __init__(self, rc_mode: str = "ok") -> None:
            self.rc_mode = rc_mode

            def vc_decompress(src: bytes, src_len: int, dst_ptr: int, dst_len: int) -> int:
                if self.rc_mode != "ok":
                    return -1
                decoded = _unpack_xor_codec(src[:src_len], dst_len)
                ctypes_buf = (se.ctypes.c_ubyte * dst_len).from_address(dst_ptr)
                ctypes_buf[:] = decoded
                return 1

            self.vc_decompress = vc_decompress

    monkeypatch.setenv("VC_DELTA3D_LIB", "/fake/libvcd.so")
    monkeypatch.setattr(se.ctypes, "CDLL", lambda _p: FakeCDLL("ok"))
    with se.CoalescedVcd3dBoxReader(group_dir / "0", threads=1) as ctypes_reader:
        np.testing.assert_array_equal(ctypes_reader.read_box(0, 8, 0, 8, 0, 8), vol)

    monkeypatch.setattr(se.ctypes, "CDLL", lambda _p: FakeCDLL("fail"))
    with se.CoalescedVcd3dBoxReader(group_dir / "0", threads=1) as ctypes_bad_reader:
        with pytest.raises(ValueError, match="vc_decompress failed"):
            ctypes_bad_reader.read_box(0, 4, 0, 4, 0, 4)
    monkeypatch.delenv("VC_DELTA3D_LIB", raising=False)

    # 3) HTTP Range fallback in _default_range_fetcher (mocked urlopen, zero network)
    monkeypatch.setattr(se.time, "sleep", lambda _s: None)
    transient_state = {"zarr_tries": 0}

    class FakeHTTPResp:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def read(self) -> bytes:
            return self._payload

        def __enter__(self) -> FakeHTTPResp:
            return self

        def __exit__(self, *args: object) -> None:
            pass

    def fake_urlopen(req: urllib.request.Request, timeout: int = 30) -> FakeHTTPResp:
        url = req.full_url
        assert url.startswith(se.PUBLIC_STORE_URL)
        rel_key = url[len(se.PUBLIC_STORE_URL) :]
        if rel_key.endswith("zarr.json") and transient_state["zarr_tries"] == 0:
            transient_state["zarr_tries"] += 1
            raise ConnectionResetError("simulated transient reset")
        if rel_key.endswith("/9/9/9") or rel_key not in objects:
            raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=io.BytesIO())  # type: ignore[arg-type]
        blob = objects[rel_key]
        rng_hdr = req.get_header("Range")
        if not rng_hdr:
            return FakeHTTPResp(blob)
        spec = rng_hdr.split("=", 1)[1]
        if spec.startswith("-"):
            return FakeHTTPResp(blob[int(spec) :])
        if spec.endswith("-"):
            return FakeHTTPResp(blob[int(spec[:-1]) :])
        a_str, b_str = spec.split("-")
        return FakeHTTPResp(blob[int(a_str) : int(b_str) + 1])

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with se.CoalescedVcd3dBoxReader(base, threads=1, decompressor=_unpack_xor_codec) as http_reader:
        np.testing.assert_array_equal(http_reader.read_box(0, 8, 0, 8, 0, 8), vol)
        # Missing shard 404 returns b""
        assert http_reader._default_range_fetcher(f"{base}/c/9/9/9", -16, None) == b""
        # Open-ended start-only Range header branch
        assert len(http_reader._default_range_fetcher(f"{base}/zarr.json", 2, None)) > 0

    # Persistent HTTP failure raises IOError after retries
    def always_fail_urlopen(req: urllib.request.Request, timeout: int = 30) -> FakeHTTPResp:
        raise urllib.error.HTTPError(req.full_url, 503, "Unavailable", hdrs=None, fp=io.BytesIO())  # type: ignore[arg-type]

    monkeypatch.setattr(urllib.request, "urlopen", always_fail_urlopen)
    with pytest.raises(IOError, match="Could not read byte range"):
        se.CoalescedVcd3dBoxReader("https://example.invalid/vol.vcd3d.zarr/0", threads=1)


def test_coalesced_vcd3d_error_paths() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        se.CoalescedVcd3dBoxReader("mem/v", max_gap_bytes=-5, range_fetcher=lambda *_: b"")
    with pytest.raises(ValueError, match="threads"):
        se.CoalescedVcd3dBoxReader("mem/v", threads=0, range_fetcher=lambda *_: b"")
    with pytest.raises(FileNotFoundError, match="Missing zarr.json"):
        se.CoalescedVcd3dBoxReader("mem/v", range_fetcher=lambda *_: b"")

    # Group zarr.json without level 0
    grp_only = {"mem/grp/zarr.json": json.dumps({"zarr_format": 3, "node_type": "group"}).encode()}
    with pytest.raises(FileNotFoundError, match="no level-0"):
        se.CoalescedVcd3dBoxReader("mem/grp", range_fetcher=_make_memory_fetcher(grp_only))

    # Missing codecs configuration
    bad_meta = {"mem/bad/zarr.json": json.dumps({"shape": [8, 8, 8], "chunk_grid": {}}).encode()}
    with pytest.raises(ValueError, match="Unsupported Zarr v3"):
        se.CoalescedVcd3dBoxReader("mem/bad", range_fetcher=_make_memory_fetcher(bad_meta))

    # Non-3D shape
    meta_2d = {
        "mem/2d/zarr.json": json.dumps(
            {
                "shape": [8, 8],
                "chunk_grid": {"configuration": {"chunk_shape": [4, 4]}},
                "codecs": [{"configuration": {"chunk_shape": [2, 2]}}],
            }
        ).encode()
    }
    with pytest.raises(ValueError, match="3D"):
        se.CoalescedVcd3dBoxReader("mem/2d", range_fetcher=_make_memory_fetcher(meta_2d))

    # Shard shape not divisible by inner chunk shape
    meta_indiv = {
        "mem/indiv/zarr.json": json.dumps(
            {
                "shape": [8, 8, 8],
                "chunk_grid": {"configuration": {"chunk_shape": [7, 7, 7]}},
                "codecs": [{"configuration": {"chunk_shape": [4, 4, 4]}}],
            }
        ).encode()
    }
    with pytest.raises(ValueError, match="positive multiple"):
        se.CoalescedVcd3dBoxReader("mem/indiv", range_fetcher=_make_memory_fetcher(meta_indiv))

    # Truncated byte-range read & wrong decompressor size
    vol = np.ones((8, 8, 8), dtype=np.uint8) * 90
    objects, base = _build_synthetic_vcd3d_store(vol, shard_shape=(8, 8, 8), chunk_shape=(4, 4, 4))

    def short_range_fetcher(key: str, start: Optional[int], end: Optional[int]) -> bytes:
        if start is not None and start >= 0:
            return b"too_short"
        return _make_memory_fetcher(objects)(key, start, end)

    with se.CoalescedVcd3dBoxReader(
        base, threads=1, range_fetcher=short_range_fetcher, decompressor=_unpack_xor_codec
    ) as r_short:
        with pytest.raises(IOError, match="Short byte-range read"):
            r_short.read_box(0, 4, 0, 4, 0, 4)

    with se.CoalescedVcd3dBoxReader(
        base,
        threads=1,
        range_fetcher=_make_memory_fetcher(objects),
        decompressor=lambda _raw, _n: b"wrong_len",
    ) as r_bad_dec:
        with pytest.raises(ValueError, match="Decompressor returned"):
            r_bad_dec.read_box(0, 4, 0, 4, 0, 4)


def test_end_to_end_tilted_multiturn_scroll_trace_and_layer_diagnostics() -> None:
    """End-to-end synthetic 3D scroll test:
    ArrayBoxReader -> sample_oriented_slab -> trace_wrap_clamped ->
    compute_dip_proxy & structure_tensor_along_layers.
    """
    # Construct a tilted 3D two-turn synthetic scroll volume with a torn hole on the target turn.
    vol_shape = (132, 132, 132)
    P0 = np.array([66.0, 66.0, 66.0], dtype=np.float64)
    true_normal = np.array([0.14, -0.22, 0.965], dtype=np.float64)
    u_true, v_true, w_true = se.frame_from_normal(true_normal)

    zz, yy, xx = np.meshgrid(
        np.arange(vol_shape[0], dtype=np.float32),
        np.arange(vol_shape[1], dtype=np.float32),
        np.arange(vol_shape[2], dtype=np.float32),
        indexing="ij",
    )
    dz = zz - np.float32(P0[0])
    dy = yy - np.float32(P0[1])
    dx = xx - np.float32(P0[2])

    uu = dz * np.float32(u_true[0]) + dy * np.float32(u_true[1]) + dx * np.float32(u_true[2])
    vv = dz * np.float32(v_true[0]) + dy * np.float32(v_true[1]) + dx * np.float32(v_true[2])
    dd = dz * np.float32(w_true[0]) + dy * np.float32(w_true[1]) + dx * np.float32(w_true[2])

    # Gentle quadratic curvature on target wrap + brighter neighboring wrap +12 vx away
    wrap_sep = 12.0
    d_sheet0 = 0.0010 * (uu**2) - 0.0006 * (vv**2)
    d_sheet1 = d_sheet0 + np.float32(wrap_sep)

    # Torn gap on target turn around (u in [8, 22], v in [-28, 12]); intact bridge for v > 12
    in_tear = (uu >= 8.0) & (uu <= 22.0) & (vv >= -28.0) & (vv <= 12.0)
    sigma_w = np.float32(1.7)
    inten = np.full(vol_shape, 16.0, dtype=np.float32)
    p0 = 175.0 * np.exp(-0.5 * ((dd - d_sheet0) / sigma_w) ** 2)
    p0[in_tear] = 0.0
    p1 = 215.0 * np.exp(-0.5 * ((dd - d_sheet1) / sigma_w) ** 2)
    vol_u8 = np.clip(np.rint(inten + p0 + p1), 0, 255).astype(np.uint8)

    reader = se.ArrayBoxReader(vol_u8)
    # Use 37x37 grid (H=37 > 32 exercises multi-strip sampling) at step_uv = 2.0 vx,
    # and apply an intentional 5-degree frame tilt so the sheet is tilted inside the slab!
    step_uv = 2.0
    u_coords = np.linspace(-36.0, 36.0, 37, dtype=np.float64)
    v_coords = np.linspace(-36.0, 36.0, 37, dtype=np.float64)
    d_coords = np.arange(-24.0, 28.5, 1.0, dtype=np.float64)

    slab, info = se.sample_oriented_slab(
        reader,
        P0,
        normal_zyx=true_normal,
        tilt_deg=(5.0, -3.0),
        u_coords=u_coords,
        v_coords=v_coords,
        d_coords=d_coords,
        pad=4,
    )
    assert slab.shape == (37, 37, d_coords.size)
    assert slab.dtype == np.float32
    assert info["seed_yx"] == (18, 18)

    trace = wct.trace_wrap_clamped(
        slab,
        d_coords,
        seed_yx=info["seed_yx"],
        seed_h_vox=0.0,
        cfg=wct.TraceConfig(step_uv_vox=step_uv, thr=75.0, valley_frac=0.65),
    )
    M = trace["M"]
    H_vox = trace["H"]
    assert int(M.sum()) > 900
    assert abs(trace["w_sep_vox"] - wrap_sep) <= 1.8

    # Reconstruct 3D world coordinates S(u, v) and check signed distance to true target sheet!
    u_s, v_s, w_s = info["u"], info["v"], info["w"]
    H_clean = np.where(M, H_vox, 0.0)
    S = (
        P0
        + u_coords[:, None, None] * u_s
        + v_coords[None, :, None] * v_s
        + H_clean[..., None] * w_s
    )
    rel = S[M] - P0
    u_true_pts = rel @ u_true
    v_true_pts = rel @ v_true
    d_true_pts = rel @ w_true
    d_expected = 0.0010 * (u_true_pts**2) - 0.0006 * (v_true_pts**2)
    err_3d = np.abs(d_true_pts - d_expected)
    assert float(np.median(err_3d)) < 0.8
    assert float((err_3d <= 4.0).mean()) > 0.98

    # Interior of the torn void must stay masked invalid (did NOT jump onto +12 vx wrap)
    S_grid_rel = (
        u_coords[:, None, None] * u_s + v_coords[None, :, None] * v_s
    )
    uu_grid = S_grid_rel @ u_true
    vv_grid = S_grid_rel @ v_true
    tear_core = (uu_grid >= 12.0) & (uu_grid <= 18.0) & (vv_grid >= -22.0) & (vv_grid <= 6.0)
    assert np.any(tear_core)
    assert not np.any(M & tear_core)

    # Layer-alignment diagnostics on the traced tilted sheet
    st_dip = se.structure_tensor_along_layers(slab, H_vox, M, d_coords, step_uv_vox=step_uv)
    grad_dip = se.compute_dip_proxy(slab, H_vox, M, d_coords, step_uv_vox=step_uv)
    assert st_dip.shape == (37, 37) and st_dip.dtype == np.float32
    assert grad_dip.shape == (37, 37) and grad_dip.dtype == np.float32
    assert float(np.median(st_dip[M])) < 6.0
    assert np.all(st_dip[~M] == 60.0)
    assert np.all(grad_dip[~M] == 60.0)


def test_sample_oriented_slab_defaults_frames_and_dip_analytic() -> None:
    vol = np.full((24, 24, 24), 100, dtype=np.uint8)
    reader = se.ArrayBoxReader(vol)

    # Default normal & default coordinates
    slab_def, info_def = se.sample_oriented_slab(reader, [12.0, 12.0, 12.0])
    assert slab_def.shape == (33, 33, 49)
    assert info_def["seed_yx"] == (16, 16)

    # Explicit inverted (-u, -v, w) frame with non-zero tilt exercising handedness alignment (u @ u_ref < 0)
    f_u, f_v, f_w = se.frame_from_normal([0.0, 1.0, 0.0])
    inv_u, inv_v = -f_u, -f_v
    _, info_flip = se.sample_oriented_slab(
        reader,
        [12.0, 12.0, 12.0],
        frame=(inv_u, inv_v, f_w),
        tilt_deg=(5.0, 0.0),
        u_coords=[-2.0, 0.0, 2.0],
        v_coords=[-2.0, 0.0, 2.0],
        d_coords=[-1.0, 0.0, 1.0],
    )
    assert float(info_flip["u"] @ inv_u) > 0.99
    np.testing.assert_allclose(
        np.cross(info_flip["u"], info_flip["v"]), info_flip["w"], atol=1e-12
    )

    # Analytic ramp check for compute_dip_proxy + empty mask behavior
    H, W, D = 16, 16, 21
    step_uv = 2.0
    d_coords = np.arange(-10.0, 10.5, 1.0, dtype=np.float64)
    uu = np.arange(H, dtype=np.float64)[:, None, None] * step_uv
    vv = np.arange(W, dtype=np.float64)[None, :, None] * step_uv
    dd = d_coords[None, None, :]
    # Plane field I(u, v, d) = d - 0.25 * u -> iso-surface h(u, v) = 0.25 * u - 10
    ramp_slab = (100.0 + 10.0 * (dd - 0.25 * uu + 0.0 * vv)).astype(np.float32)
    h_iso = 0.25 * (np.arange(H, dtype=np.float64)[:, None] * step_uv - 16.0)
    h_iso = np.broadcast_to(h_iso, (H, W)).copy()
    mask_interior = np.zeros((H, W), dtype=bool)
    mask_interior[3:-3, 3:-3] = True
    dip_aligned = se.compute_dip_proxy(ramp_slab, h_iso, mask_interior, d_coords, step_uv_vox=step_uv)
    assert float(np.median(dip_aligned[mask_interior])) < 0.5

    empty_m = np.zeros((H, W), dtype=bool)
    assert np.all(se.compute_dip_proxy(ramp_slab, h_iso, empty_m, d_coords, step_uv) == 60.0)
    assert np.all(
        se.structure_tensor_along_layers(ramp_slab, h_iso, empty_m, d_coords, step_uv) == 60.0
    )

    # Validation errors on sample_oriented_slab and dip diagnostics
    with pytest.raises(TypeError, match="read_box"):
        se.sample_oriented_slab(object(), [0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="at most one"):
        se.sample_oriented_slab(reader, [0, 0, 0], normal_zyx=[0, 0, 1], frame=(f_u, f_v, f_w))
    with pytest.raises(ValueError, match="pad"):
        se.sample_oriented_slab(reader, [0, 0, 0], pad=-1)
    with pytest.raises(ValueError, match="seed_zyx"):
        se.sample_oriented_slab(reader, [0, 0])
    with pytest.raises(ValueError, match="3-tuple"):
        se.sample_oriented_slab(reader, [0, 0, 0], frame=(f_u, f_v))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape \\(3,\\)"):
        se.sample_oriented_slab(reader, [0, 0, 0], frame=([1, 0], f_v, f_w))
    with pytest.raises(ValueError, match="non-zero"):
        se.sample_oriented_slab(reader, [0, 0, 0], frame=([0, 0, 0], f_v, f_w))
    with pytest.raises(ValueError, match="non-empty 1D"):
        se.sample_oriented_slab(reader, [0, 0, 0], u_coords=[])

    with pytest.raises(ValueError, match="3D array"):
        se.compute_dip_proxy(np.zeros((4, 4)), np.zeros((4, 4)), empty_m, d_coords)
    with pytest.raises(ValueError, match=">= 2"):
        se.compute_dip_proxy(np.zeros((1, 4, 4)), np.zeros((1, 4)), np.zeros((1, 4), bool), [0, 1, 2, 3])
    with pytest.raises(ValueError, match="matching slab"):
        se.compute_dip_proxy(ramp_slab, np.zeros((4, 4)), empty_m, d_coords)
    with pytest.raises(ValueError, match="length D"):
        se.compute_dip_proxy(ramp_slab, h_iso, empty_m, [0.0, 1.0])
    with pytest.raises(ValueError, match="positive"):
        se.compute_dip_proxy(ramp_slab, h_iso, empty_m, d_coords, step_uv_vox=0.0)
    with pytest.raises(ValueError, match="non-zero"):
        se.compute_dip_proxy(ramp_slab, h_iso, empty_m, np.ones(D), step_uv_vox=2.0)


def test_radial_film_cutoff_and_fast_masking() -> None:
    # Unsorted axis waypoints along z in [100, 132] centered at (y=50, x=50)
    axis = np.array([[132.0, 50.0, 50.0], [100.0, 50.0, 50.0]], dtype=np.float64)
    z0, d_vol = 100, 24
    z_bin = 8
    margin_vx = 4.0

    # Outer wrapping film ring at radius 30 across all 360 deg in z_bin 0 and z_bin 2,
    # while z_bin 1 (z in [108, 116)) has NO film points (stays +inf)
    angles_deg = np.arange(0, 360, 2, dtype=np.float64)
    ang_rad = np.radians(angles_deg)
    film_list = []
    for z_val in (103.0, 119.0):
        fy = 50.0 + 30.0 * np.sin(ang_rad)
        fx = 50.0 + 30.0 * np.cos(ang_rad)
        fz = np.full_like(fy, z_val)
        film_list.append(np.stack([fz, fy, fx], axis=1))
    film_pts = np.concatenate(film_list, axis=0)

    r_cut = se.build_film_radial_cutoff(
        film_pts, axis, z0=z0, d_vol=d_vol, z_bin=z_bin, margin_vx=margin_vx
    )
    assert r_cut.shape == (3, 360) and r_cut.dtype == np.float32
    np.testing.assert_allclose(r_cut[0], 30.0 - margin_vx, atol=0.5)
    assert np.all(np.isinf(r_cut[1]))
    np.testing.assert_allclose(r_cut[2], 30.0 - margin_vx, atol=0.5)

    # Empty / out-of-slab film points return all +inf
    assert np.all(np.isinf(se.build_film_radial_cutoff(None, axis, z0, d_vol, z_bin=z_bin)))
    assert np.all(
        np.isinf(se.build_film_radial_cutoff(np.zeros((0, 3)), axis, z0, d_vol, z_bin=z_bin))
    )
    assert np.all(
        np.isinf(
            se.build_film_radial_cutoff(
                np.array([[10.0, 50.0, 80.0]]), axis, z0=100, d_vol=24, z_bin=z_bin
            )
        )
    )

    # Build a 3D volume with an inner papyrus cylinder (r <= 18) and outer film ring (28 <= r <= 34),
    # plus an all-zero slice inside bin 0 and an all-zero bin!
    yy, xx = np.meshgrid(
        np.arange(100, dtype=np.float32), np.arange(100, dtype=np.float32), indexing="ij"
    )
    rr = np.hypot(yy - 50.0, xx - 50.0)
    slice_pattern = np.zeros((100, 100), dtype=np.uint8)
    slice_pattern[rr <= 18.0] = 150
    slice_pattern[(rr >= 28.0) & (rr <= 34.0)] = 230

    vol_1 = np.broadcast_to(slice_pattern, (d_vol, 100, 100)).copy()
    vol_1[0] = 0  # exercise zero-slice skip inside active bin
    vol_4 = vol_1.copy()

    res_1 = se.apply_radial_film_mask_fast(
        vol_1, r_cut, axis, z0=z0, y0=0, x0=0, z_bin=z_bin, workers=1
    )
    res_4 = se.apply_radial_film_mask_fast(
        vol_4, r_cut, axis, z0=z0, y0=0, x0=0, z_bin=z_bin, workers=4
    )
    assert res_1 == res_4
    nz_before, nz_after, zeroed = res_1
    assert nz_before - nz_after == zeroed and zeroed > 0
    np.testing.assert_array_equal(vol_1, vol_4)

    # Inner papyrus (r <= 18) preserved everywhere; outer film zeroed in bins 0 & 2, untouched in bin 1
    assert np.all(vol_1[1:8, rr <= 18.0] == 150)
    assert np.all(vol_1[1:8, rr >= 28.0] == 0)
    assert np.all(vol_1[8:16, (rr >= 28.0) & (rr <= 34.0)] == 230)
    assert np.all(vol_1[16:24, rr >= 28.0] == 0)

    # Exercise extra fast-exit branches in apply_radial_film_mask_fast:
    # 1) all-zero bin (`nz_b == 0`)
    zvol = np.zeros((8, 16, 16), dtype=np.uint8)
    assert se.apply_radial_film_mask_fast(zvol, r_cut[:1], axis, z0=z0, z_bin=8, workers=1) == (0, 0, 0)

    # 2) finite sector in r_cut outside the crop's angular quadrant (`not np.any(fin)`)
    sector_cut = np.full((1, 360), np.inf, dtype=np.float32)
    sector_cut[0, 220:230] = 10.0  # quadrant 3, while crop at y0=60..76, x0=60..76 is strictly quadrant 1 (~45 deg)
    q1_crop = np.ones((4, 16, 16), dtype=np.uint8)
    assert se.apply_radial_film_mask_fast(
        q1_crop, sector_cut, axis, z0=z0, y0=60, x0=60, z_bin=8, workers=1
    ) == (1024, 1024, 0)

    # 3) finite cutoff larger than entire crop radius (`not np.any(drop)`)
    huge_cut = np.full((1, 360), 500.0, dtype=np.float32)
    assert se.apply_radial_film_mask_fast(
        q1_crop, huge_cut, axis, z0=z0, y0=60, x0=60, z_bin=8, workers=1
    ) == (1024, 1024, 0)

    # 4) zero-sized volume
    assert se.apply_radial_film_mask_fast(
        np.zeros((0, 8, 8), dtype=np.uint8), huge_cut, axis, z0=z0
    ) == (0, 0, 0)

    # Validation errors
    with pytest.raises(ValueError, match="positive"):
        se.build_film_radial_cutoff(film_pts, axis, z0=0, d_vol=0)
    with pytest.raises(ValueError, match="axis"):
        se.build_film_radial_cutoff(film_pts, np.zeros((3, 2)), z0=0, d_vol=16)
    with pytest.raises(ValueError, match="film_pts"):
        se.build_film_radial_cutoff(np.zeros((5, 2)), axis, z0=0, d_vol=16)

    with pytest.raises(ValueError, match="3D"):
        se.apply_radial_film_mask_fast(np.zeros((8, 8), dtype=np.uint8), huge_cut, axis, z0=0)
    with pytest.raises(ValueError, match="z_bin"):
        se.apply_radial_film_mask_fast(q1_crop, huge_cut, axis, z0=0, z_bin=0)
    with pytest.raises(ValueError, match="360"):
        se.apply_radial_film_mask_fast(q1_crop, np.zeros((1, 180)), axis, z0=0)
    with pytest.raises(ValueError, match="axis"):
        se.apply_radial_film_mask_fast(q1_crop, huge_cut, np.zeros((2, 2)), z0=0)
