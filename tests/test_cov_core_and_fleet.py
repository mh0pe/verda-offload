"""Comprehensive offline synthetic unit tests for vesuvius_core, native, verda_fleet, tracer, and charts."""
from __future__ import annotations

import ctypes as ct
import io
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tarfile
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

import vesuvius_core
from vesuvius_core import fast_search, fleet, lzma_mt, scans, surfaces, tps
from native import kernels, segments
from verda_fleet import ram_budget, tile_screen
from join_unroll_opt import wrap_clamped_tracer as wct
import results.charts as charts


# ---------------------------------------------------------------------------
# vesuvius_core: __init__, fleet, fast_search, tps, lzma_mt, scans, surfaces
# ---------------------------------------------------------------------------


def test_vesuvius_core_fleet_reexports():
    assert "ram_budget" in fleet.__all__
    assert "tile_screen" in fleet.__all__
    assert hasattr(vesuvius_core, "prefetch")


def test_fast_search_native_and_fallbacks(tmp_path):
    assert fast_search.available() is True
    assert fast_search.load_lib(tmp_path / "missing.so") is None
    assert fast_search.available(tmp_path / "missing.so") is False

    bad_so = tmp_path / "bad.so"
    bad_so.write_bytes(b"not-an-elf-shared-object")
    assert fast_search.available(bad_so) is False

    lib = fast_search.load_lib()
    assert lib is not None

    # Test widen, top_and_sum, atleast, rowsum, and together via ctypes
    arr = np.array([1.0, 3.0, -2.0, 5.0, 0.0, 2.0], dtype=np.float32)
    widened = np.empty_like(arr)
    lib.widen(arr.ctypes.data, len(arr), widened.ctypes.data)
    assert widened[3] == pytest.approx(5.0)
    assert widened[0] == pytest.approx(3.0)

    acc = ct.c_double(0.0)
    top = lib.top_and_sum(arr.ctypes.data, len(arr), ct.byref(acc))
    assert top == pytest.approx(5.0)
    assert acc.value == pytest.approx(float(np.sum(np.exp2(arr.astype(np.float64)))), rel=1e-5)

    cnt = lib.atleast(arr.ctypes.data, len(arr), ct.c_float(2.0))
    assert cnt == 3

    nv, ns = 2, 3
    T = np.ones((nv, ns, 32), dtype=np.float32) * 1.5
    has = np.array([[1, 0, 1], [1, 1, 0]], dtype=np.uint8)
    ln = np.array([3, 2], dtype=np.int32)
    u = np.zeros(8, dtype=np.uint8)
    out_a = np.zeros(6, dtype=np.float32)
    lib.rowsum(
        T.ctypes.data,
        has.ctypes.data,
        ln.ctypes.data,
        nv,
        ns,
        u.ctypes.data,
        len(u),
        0,
        6,
        out_a.ctypes.data,
    )
    assert np.all(out_a == pytest.approx(3.0))

    B = np.ones((1, 6), dtype=np.float32) * 2.0
    k_arr = np.array([1], dtype=np.int64)
    dx_arr = np.array([0], dtype=np.int64)
    best = np.empty(6, dtype=np.float32)
    lib.together(
        out_a.ctypes.data,
        B.ctypes.data,
        6,
        k_arr.ctypes.data,
        dx_arr.ctypes.data,
        1,
        6,
        0,
        1,
        best.ctypes.data,
    )
    assert best[0] == pytest.approx(5.0)


def _scipy_dsysv_ptr() -> int:
    from scipy.linalg import cython_lapack

    capsule = cython_lapack.__pyx_capi__["dsysv"]
    get_ptr = ct.pythonapi.PyCapsule_GetPointer
    get_ptr.argtypes = [ct.py_object, ct.c_char_p]
    get_ptr.restype = ct.c_void_p
    get_name = ct.pythonapi.PyCapsule_GetName
    get_name.argtypes = [ct.py_object]
    get_name.restype = ct.c_char_p
    name = get_name(capsule)
    return int(get_ptr(capsule, name))


def test_tps_solve_batch_and_fallbacks(tmp_path):
    assert tps.available() is True
    bad_so = tmp_path / "bad_tps.so"
    bad_so.write_bytes(b"invalid")
    assert tps.available(bad_so) is False

    # Exact affine surface f(y, x) = [2*y - 3*x + 7, -y + 4*x + 1]
    pts = np.array(
        [[0, 0], [0, 10], [10, 0], [10, 10], [5, 3], [2, 8]],
        dtype=np.int64,
    )
    a_y, a_x = pts[:, 0], pts[:, 1]
    x_vals = np.column_stack([2.0 * a_y - 3.0 * a_x + 7.0, -1.0 * a_y + 4.0 * a_x + 1.0])
    queries = np.array([[4, 6], [7, 2]], dtype=np.int64)
    b_y, b_x = queries[:, 0], queries[:, 1]
    idx = np.tile(np.arange(len(pts), dtype=np.int64), (len(queries), 1))

    lut = np.zeros(64, dtype=np.float64)
    for r2 in range(1, len(lut)):
        lut[r2] = r2 * np.log(np.sqrt(float(r2)))

    ok_count, out, status = tps.tps_solve_batch(
        _scipy_dsysv_ptr(),
        a_y,
        a_x,
        x_vals,
        b_y,
        b_x,
        idx,
        lut,
        smoothing=0.0,
        so_path=tps._DEFAULT_SO,
    )
    expected = np.column_stack([2.0 * b_y - 3.0 * b_x + 7.0, -1.0 * b_y + 4.0 * b_x + 1.0])
    assert ok_count == 2
    np.testing.assert_array_equal(status, [0, 0])
    np.testing.assert_allclose(out, expected, atol=1e-8)

    # Second call with default so_path=None exercises cached _LIB return path
    ok2, out2, _ = tps.tps_solve_batch(_scipy_dsysv_ptr(), a_y, a_x, x_vals, b_y, b_x, idx, lut)
    assert ok2 == 2
    np.testing.assert_allclose(out2, expected, atol=1e-8)


def test_lzma_mt_error_and_fallback_branches(tmp_path):
    assert lzma_mt.available() is True
    assert lzma_mt.available(tmp_path / "missing_lzma.so") is False

    # Empty payload and invalid preset / invalid stream errors
    compressed_empty = lzma_mt.compress(b"", preset=1, threads=1)
    assert lzma_mt.decompress(compressed_empty, threads=1) == b""

    with pytest.raises(RuntimeError, match="lzma_mt_compress failed"):
        lzma_mt.compress(b"hello", preset=999)

    with pytest.raises(RuntimeError, match="lzma_mt_decompress failed"):
        lzma_mt.decompress(b"not-an-xz-stream")


def test_scans_http_unpacker_and_packed_vcd3d(tmp_path, monkeypatch):
    # 1. HTTP Range, 404, and retry exhaustion in scans.read
    seen_headers = []

    class FakeResp:
        def __init__(self, payload: bytes):
            self._payload = payload

        def read(self) -> bytes:
            return self._payload

    def fake_urlopen_ok(req, timeout=20):
        seen_headers.append(dict(req.headers))
        return FakeResp(b"0123456789")

    monkeypatch.setattr(scans.urllib.request, "urlopen", fake_urlopen_ok)
    assert scans.read("scrolls/meta.json", span=(0, 9)) == b"0123456789"
    assert scans.read("https://example.org/shard", span=(-10, 0)) == b"0123456789"
    assert seen_headers[0].get("Range") == "bytes=0-9"
    assert seen_headers[1].get("Range") == "bytes=-10"

    def fake_urlopen_404(req, timeout=20):
        raise scans.urllib.error.HTTPError(req.full_url, 404, "Not Found", hdrs=None, fp=None)

    monkeypatch.setattr(scans.urllib.request, "urlopen", fake_urlopen_404)
    assert scans.read("https://example.org/missing") is None

    monkeypatch.setattr(scans.time, "sleep", lambda _: None)

    def fake_urlopen_boom(req, timeout=20):
        raise RuntimeError("transient network failure")

    monkeypatch.setattr(scans.urllib.request, "urlopen", fake_urlopen_boom)
    with pytest.raises(IOError, match="could not read"):
        scans.read("https://example.org/flaky", tries=2)

    assert scans.read(str(tmp_path / "does_not_exist.bin")) is None

    # 2. _unpacker Python package branch and VC_DELTA3D_LIB ctypes branch
    monkeypatch.delenv("VC_DELTA3D_LIB", raising=False)
    fake_vc_mod = SimpleNamespace(
        Delta3D=lambda: SimpleNamespace(decode=lambda b: bytes(range(len(b))))
    )
    monkeypatch.setitem(sys.modules, "vc_delta3d", fake_vc_mod)
    unpack_py = scans._unpacker()
    dec = unpack_py(bytes(8), 2)
    assert dec.shape == (2, 2, 2)
    assert int(dec[1, 1, 1]) == 7

    monkeypatch.setenv("VC_DELTA3D_LIB", "/fake/libvcd3d.so")

    class FakeCDLL:
        def __init__(self, status_code: int):
            def vc_decompress(buf, blen, out_ptr, out_nbytes):
                if status_code == 1:
                    ct.memset(out_ptr, 42, out_nbytes)
                return status_code

            self.vc_decompress = vc_decompress

    import ctypes

    monkeypatch.setattr(ctypes, "CDLL", lambda _: FakeCDLL(1))
    unpack_c = scans._unpacker()
    arr_c = unpack_c(b"compressed", 2)
    assert arr_c.shape == (2, 2, 2) and np.all(arr_c == 42)

    monkeypatch.setattr(ctypes, "CDLL", lambda _: FakeCDLL(0))
    unpack_fail = scans._unpacker()
    with pytest.raises(ValueError, match="could not unpack"):
        unpack_fail(b"compressed", 2)
    monkeypatch.delenv("VC_DELTA3D_LIB", raising=False)

    # 3. Missing scan metadata -> FileNotFoundError
    with pytest.raises(FileNotFoundError):
        scans.Scan(str(tmp_path / "missing_scan.zarr"))

    # 4. Zarr v2 with compressor + cache hit + forget
    z2 = tmp_path / "comp.zarr" / "0"
    z2.mkdir(parents=True)
    (z2 / ".zarray").write_text(
        json.dumps(
            {
                "shape": [4, 4, 4],
                "chunks": [4, 4, 4],
                "dtype": "|u1",
                "compressor": {"id": "fake"},
                "dimension_separator": ".",
            }
        ),
        encoding="utf-8",
    )
    raw_chunk = np.arange(64, dtype=np.uint8)
    (z2 / "0.0.0").write_bytes(b"HDR" + raw_chunk.tobytes())
    fake_numcodecs = SimpleNamespace(
        get_codec=lambda cfg: SimpleNamespace(decode=lambda b: b[3:])
    )
    monkeypatch.setitem(sys.modules, "numcodecs", fake_numcodecs)
    s2 = scans.Scan(str(tmp_path / "comp.zarr"))
    np.testing.assert_array_equal(s2.box((0, 0, 0), 4), raw_chunk.reshape(4, 4, 4))
    # Repeat chunk lookup exercises cache hit
    assert s2.chunk((0, 0, 0)) is not None
    s2.forget()
    assert s2.cache == {}

    # 5. Packed .vcd3d.zarr shard reading
    vcd = tmp_path / "sample.vcd3d.zarr" / "0"
    (vcd / "c" / "0" / "0").mkdir(parents=True)
    (vcd / "zarr.json").write_text(
        json.dumps(
            {
                "shape": [4, 4, 4],
                "chunk_grid": {"configuration": {"chunk_shape": [4, 4, 4]}},
                "codecs": [{"configuration": {"chunk_shape": [2, 2, 2]}}],
            }
        ),
        encoding="utf-8",
    )
    # per_shard = 2 -> 2x2x2 = 8 entries of (start, size) uint64 + 4-byte crc32c
    payload0 = bytes([99]) * 8
    idx_table = np.full((2, 2, 2, 2), np.uint64(2**64 - 1), dtype="<u8")
    idx_table[0, 0, 0] = [0, len(payload0)]
    shard_bytes = payload0 + idx_table.tobytes() + b"\x00\x00\x00\x00"
    (vcd / "c" / "0" / "0" / "0").write_bytes(shard_bytes)

    monkeypatch.setitem(
        sys.modules,
        "vc_delta3d",
        SimpleNamespace(Delta3D=lambda: SimpleNamespace(decode=lambda b: b)),
    )
    sp = scans.Scan(str(tmp_path / "sample.vcd3d.zarr"))
    box = sp.box((0, 0, 0), 4)
    assert box.shape == (4, 4, 4)
    assert np.all(box[:2, :2, :2] == 99)
    assert np.all(box[2:, 2:, 2:] == 0)


def test_surfaces_missing_and_mask_preservation(tmp_path):
    from PIL import Image

    with pytest.raises(FileNotFoundError, match="no tifxyz found"):
        surfaces.load_tifxyz(str(tmp_path / "nonexistent_tifxyz"))

    src = tmp_path / "src_seg"
    p = np.ones((4, 5, 3), dtype=np.float64) * 10.0
    p[:, :, 1] += np.arange(5)[None, :] * 2.0
    p[:, :, 0] += np.arange(4)[:, None] * 2.0
    surfaces.save_tifxyz(str(src), p, {"uuid": "src", "format": "tifxyz"})
    Image.fromarray(np.full((4, 5), 255, dtype=np.uint8)).save(src / "mask.png")

    p_edited = p.copy()
    p_edited[0, 0] = np.nan
    dst = tmp_path / "dst_seg"
    surfaces.save_tifxyz(str(dst), p_edited, {"uuid": "dst", "format": "tifxyz"}, source_folder=str(src))

    mask_out = np.array(Image.open(dst / "mask.png"))
    assert mask_out[0, 0] == 0
    assert mask_out[2, 3] == 255
    assert surfaces.spacing(p_edited) == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# native: kernels.py and segments.py edge/error paths
# ---------------------------------------------------------------------------


def test_native_kernels_validation_and_explicit_sorted_keys():
    with pytest.raises(ValueError, match="N x 3"):
        kernels.cell_keys([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="finite"):
        kernels.cell_keys([[np.nan, 1.0, 2.0]])
    with pytest.raises(ValueError, match="matching vectors"):
        kernels.roots([0, 1], [0])

    pts = np.array([[1.0, 1.0, 1.0], [10.0, 10.0, 10.0]], dtype=np.float64)
    raw_k = kernels.cell_keys(pts)
    order = np.argsort(raw_k, kind="mergesort").astype(np.int64)
    sorted_k = raw_k[order]

    got = kernels.nearest([[1.5, 1.5, 1.5]], pts, sorted_k, order, reach=3.0)
    np.testing.assert_array_equal(got, [0])

    with pytest.raises(ValueError, match="matching vectors"):
        kernels.nearest_neighbors([[1.0, 1.0, 1.0]], pts, sorted_keys=[0, 1], sorted_indices=[0])
    with pytest.raises(ValueError, match="outside points"):
        kernels.nearest_neighbors([[1.0, 1.0, 1.0]], pts, sorted_keys=[0, 1], sorted_indices=[0, 5])

    with pytest.raises(ValueError, match="nonempty Z x Y x X"):
        kernels.sample_layers(np.zeros((2, 2, 2), dtype=np.float32), [[0, 0, 0]], [[1, 0, 0]], [0])


def test_native_segments_fsync_and_error_cleanup(tmp_path):
    target = tmp_path / "ok.bin"
    segments.atomic_write_bytes(str(target), b"hello-fsync", fsync=True)
    assert target.read_bytes() == b"hello-fsync"

    # Simulate short write returning 0 bytes plus close/unlink OSError tolerance
    bad_target = tmp_path / "short.bin"
    with mock.patch.object(segments.os, "write", return_value=0):
        with pytest.raises(OSError, match="Short write"):
            segments.atomic_write_bytes(str(bad_target), b"payload")
    assert not bad_target.exists()

    # _close_fd ignores OSError on invalid descriptor
    segments.SegmentReader._close_fd(-9999)


# ---------------------------------------------------------------------------
# verda_fleet: tile_screen.py and ram_budget.py
# ---------------------------------------------------------------------------


def test_tile_screen_validation_and_depth_scope():
    with pytest.raises(ValueError, match="smaller than tile size"):
        tile_screen.tile_starts(128)
    with pytest.raises(ValueError, match="divisible by q_scale"):
        tile_screen.tile_boxes_q(96, 96, q_scale=5)

    hq, wq = 144, 144
    mask = np.ones((hq, wq), dtype=bool)
    v3 = {d: np.zeros((hq, wq), dtype=np.float32) for d in tile_screen.DEFAULT_DEPTHS}
    v5 = np.zeros((hq, wq), dtype=np.float32)

    with pytest.raises(ValueError, match="Unknown preset"):
        tile_screen.plan_tiles(v3, v5, mask, target_depth=-4, preset="nonexistent")
    with pytest.raises(ValueError, match="v3_scope"):
        tile_screen.plan_tiles(v3, v5, mask, target_depth=-4, v3_scope="invalid")
    with pytest.raises(ValueError, match="halo_tiles"):
        tile_screen.plan_tiles(v3, v5, mask, target_depth=-4, halo_tiles=-1)
    with pytest.raises(ValueError, match="support_mask shape"):
        tile_screen.plan_tiles(v3, v5, np.ones((10, 10), dtype=bool), target_depth=-4)
    with pytest.raises(ValueError, match="requires all five depths"):
        tile_screen.plan_tiles({0: v3[0]}, v5, mask, target_depth=-4, v3_scope="all5")

    bad_v3 = dict(v3)
    bad_v3[4] = np.zeros((10, 10), dtype=np.float32)
    with pytest.raises(ValueError, match="shape mismatch"):
        tile_screen.plan_tiles(bad_v3, v5, mask, target_depth=-4, v3_scope="all5")

    with pytest.raises(ValueError, match="Missing v3_maps"):
        tile_screen.plan_tiles({0: v3[0]}, v5, mask, target_depth=-4, v3_scope="depth")
    with pytest.raises(ValueError, match="shape mismatch"):
        tile_screen.plan_tiles({-4: np.zeros((8, 8), dtype=np.float32)}, v5, mask, target_depth=-4, v3_scope="depth")

    v3[-4][10, 10] = 0.5
    plan = tile_screen.plan_tiles(
        v3,
        v5,
        mask,
        target_depth=-4,
        preset="aggressive",
        thr_v3=0.4,
        thr_v5_d0=0.4,
        halo_tiles=0,
        v3_scope="depth",
        min_px=1,
    )
    assert plan["active_tiles"] == 1
    assert plan["skipped_nonempty_tiles"] == 3
    cov = tile_screen.core_input_coverage(plan["active_grid"], plan["nonempty_grid"], hq * 4, wq * 4)
    assert not cov.all()


def test_ram_budget_live_guard_tar_and_cli(tmp_path, monkeypatch, capsys):
    # Only-reader-5 branch and flatboi_0172 branch
    v5_only = ram_budget.predict_vram_gib("r1_r5", max_h=1024, max_w=1024, only=(5,), twins=True, n_windows=5)
    v3_only = ram_budget.predict_vram_gib("r1_r5", max_h=1024, max_w=1024, only=(3,), twins=False)
    fb = ram_budget.predict_job({"job_kind": "flatboi_0172", "flatboi_shape": [64, 64, 64], "prefetch_next_flatboi": True}, ram_budget.PROFILES["tiny"])
    assert v5_only["total_gib"] > v3_only["total_gib"]
    assert fb["gb_pool"] == 0.0

    # _read_proc_rss_gib on current PID and missing PID
    assert ram_budget._read_proc_rss_gib(os.getpid()) > 0.0
    assert ram_budget._read_proc_rss_gib(999_999_999) == 0.0

    # Mock nvidia-smi for probe_live and _query_compute_apps_gib
    def fake_run_ok(cmd, **kwargs):
        if "--query-compute-apps" in cmd[1]:
            return subprocess.CompletedProcess(cmd, 0, stdout=f"\n{os.getpid()}, 2048\n12345, not_a_float\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="183357, 4096, 179261\n", stderr="")

    monkeypatch.setattr(ram_budget.subprocess, "run", fake_run_ok)
    live = ram_budget.probe_live()
    assert live["gpu_total_gib"] == pytest.approx(183357 / 1024.0, abs=0.01)
    assert os.getpid() in live["compute_apps_gib"]

    # Exception fallback in nvidia-smi
    def fake_run_err(cmd, **kwargs):
        raise OSError("nvidia-smi missing")

    monkeypatch.setattr(ram_budget.subprocess, "run", fake_run_err)
    live_no_gpu = ram_budget.probe_live()
    assert live_no_gpu["gpu_total_gib"] == 0.0

    # Ledger validation
    bad_ledger = tmp_path / "bad_ledger.json"
    bad_ledger.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected an object"):
        ram_budget._load_ledger_unlocked(str(bad_ledger))
    assert ram_budget._load_ledger_unlocked(str(tmp_path / "missing_ledger.json")) == {}

    # BudgetGuard admission, dead-PID reaping, contention/timeout, and error checks
    lock_p = str(tmp_path / "budget.lock")
    led_p = str(tmp_path / "reservations.json")
    # Seed a dead PID and a live sibling entry
    Path(led_p).write_text(
        json.dumps({"999999998": {"pred_vram_gib": 50.0, "pred_host_gib": 10.0}}),
        encoding="utf-8",
    )

    guard_no_gpu = ram_budget.BudgetGuard("no-gpu", lock_path=lock_p, ledger_path=led_p)
    with pytest.raises(RuntimeError, match="requires one GPU"):
        guard_no_gpu.acquire({"max_h": 1024, "max_w": 1024}, timeout_s=0.1)

    with pytest.raises(ValueError, match="No valid profiles"):
        guard_no_gpu.acquire({}, preferred_profiles=("unknown",))

    # Restore fake single-GPU B200 with plenty of free VRAM & mocked host RAM
    monkeypatch.setattr(
        ram_budget,
        "probe_live",
        lambda: {
            "gpu_total_gib": 179.0,
            "gpu_used_gib": 2.0,
            "gpu_free_gib": 177.0,
            "host_total_gib": 256.0,
            "host_avail_gib": 220.0,
            "compute_apps_gib": {},
        },
    )
    guard = ram_budget.BudgetGuard("job-1", lock_path=lock_p, ledger_path=led_p)
    prof, est = guard.acquire({"max_h": 2048, "max_w": 2048, "n_windows": 10}, timeout_s=1.0)
    assert prof["name"] == "solo_full"
    assert est["pred_vram_gib"] > 0

    with pytest.raises(RuntimeError, match="release it before reuse"):
        guard.acquire({"max_h": 1024, "max_w": 1024})

    dup_guard = ram_budget.BudgetGuard("dup-same-pid", lock_path=lock_p, ledger_path=led_p)
    with pytest.raises(RuntimeError, match="already holds a reservation"):
        dup_guard.acquire({"max_h": 1024, "max_w": 1024})

    guard.release()
    guard.release()  # idempotent when not held

    # Contention WAIT + TimeoutError branch
    monkeypatch.setattr(
        ram_budget,
        "probe_live",
        lambda: {
            "gpu_total_gib": 179.0,
            "gpu_used_gib": 170.0,
            "gpu_free_gib": 9.0,
            "host_total_gib": 256.0,
            "host_avail_gib": 20.0,
            "compute_apps_gib": {},
        },
    )
    # Seed a dead PID so `if changed: _save_ledger_unlocked(...)` runs when unchosen
    Path(led_p).write_text(json.dumps({"999999997": {"pred_vram_gib": 10.0, "pred_host_gib": 5.0}}), encoding="utf-8")
    clock = [1000.0]

    def fake_time():
        val = clock[0]
        clock[0] += 35.0
        return val

    monkeypatch.setattr(ram_budget.time, "time", fake_time)
    monkeypatch.setattr(ram_budget.time, "sleep", lambda _: None)
    tight_guard = ram_budget.BudgetGuard("wait-job", lock_path=lock_p, ledger_path=led_p)
    with pytest.raises(TimeoutError, match="BudgetGuard timeout"):
        tight_guard.acquire({"max_h": 2048, "max_w": 2048, "n_windows": 10}, timeout_s=50.0)

    # inspect_r1r5_tar
    empty_tar = tmp_path / "empty.tar"
    with tarfile.open(empty_tar, "w"):
        pass
    with pytest.raises(ValueError, match="no manifest.json"):
        ram_budget.inspect_r1r5_tar(str(empty_tar))

    good_tar = tmp_path / "bundle.tar"
    manifest_bytes = json.dumps(
        {
            "job_id": "j42",
            "scroll": "synthetic",
            "depths": [0, -4, 4, -8, 8],
            "zarr_url": "https://vesuvius-challenge-open-data.s3.amazonaws.com/synthetic.zarr/",
        }
    ).encode("utf-8")
    npz_buf = io.BytesIO()
    np.savez(npz_buf, z=np.zeros((64, 80), dtype=np.float32), step_vox=np.float32(4.0))
    npz_bytes = npz_buf.getvalue()
    with tarfile.open(good_tar, "w") as tf:
        ti_m = tarfile.TarInfo("manifest.json")
        ti_m.size = len(manifest_bytes)
        tf.addfile(ti_m, io.BytesIO(manifest_bytes))
        ti_z = tarfile.TarInfo("s0.npz")
        ti_z.size = len(npz_bytes)
        tf.addfile(ti_z, io.BytesIO(npz_bytes))
    spec = ram_budget.inspect_r1r5_tar(str(good_tar))
    assert spec["job_id"] == "j42"
    assert spec["vol_rel"] == "synthetic.zarr"
    assert spec["n_surfs"] == 1

    # CLI main(): --live, --job dict, --job invalid list, and default calibration
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["ram_budget.py", "--live"])
    assert ram_budget.main() == 0
    assert "gpu_total_gib" in json.loads(capsys.readouterr().out)

    job_file = tmp_path / "job.json"
    job_file.write_text(json.dumps({"job_kind": "r1_r5", "max_h": 1024, "max_w": 1024, "n_windows": 4}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["ram_budget.py", "--job", str(job_file), "--profile", "tiny", "--pool-gb", "6"])
    assert ram_budget.main() == 0
    assert json.loads(capsys.readouterr().out)["profile"]["name"] == "tiny"

    monkeypatch.setattr(sys, "argv", ["ram_budget.py"])
    assert ram_budget.main() == 0
    assert json.loads(capsys.readouterr().out)["pred_vram_gib"] == pytest.approx(98.025)

    bad_job = tmp_path / "bad_job.json"
    bad_job.write_text("[1, 2]", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["ram_budget.py", "--job", str(bad_job)])
    with pytest.raises(SystemExit):
        ram_budget.main()


# ---------------------------------------------------------------------------
# join_unroll_opt/wrap_clamped_tracer.py (imported via package path)
# ---------------------------------------------------------------------------


def test_wrap_clamped_tracer_package_coverage():
    H, W = 36, 36
    d_vox = np.arange(-24.0, 25.0, 1.0)
    uu = np.arange(H, dtype=np.float64)[:, None] - H / 2.0
    vv = np.arange(W, dtype=np.float64)[None, :] - W / 2.0
    h_true = 0.002 * (uu**2) - 0.001 * (vv**2)

    # Three-wrap slab so estimate_wrap_spacing detects both left (-12) and right (+12) peaks
    slab = np.full((H, W, len(d_vox)), 12.0, dtype=np.float64)
    for shift, amp in ((-12.0, 160.0), (0.0, 190.0), (12.0, 170.0)):
        diff = d_vox[None, None, :] - (h_true[:, :, None] + shift)
        slab += amp * np.exp(-0.5 * (diff / 1.7) ** 2)
    # Add a small torn hole away from seed
    slab[4:9, 4:9, :] = 12.0

    # Spacing variants: both_sides, left_peak, right_peak, fallback
    sp_both = wct.estimate_wrap_spacing(slab, d_vox, (18, 18), 0.0)
    assert sp_both["source"] == "both_sides" and sp_both["estimated"] is True

    slab_left = np.full((12, 12, len(d_vox)), 10.0)
    for shift in (-11.0, 0.0):
        slab_left += 150.0 * np.exp(-0.5 * ((d_vox[None, None, :] - shift) / 1.5) ** 2)
    assert wct.estimate_wrap_spacing(slab_left, d_vox, (6, 6), 0.0)["source"] == "left_peak"

    slab_right = np.full((12, 12, len(d_vox)), 10.0)
    for shift in (0.0, 11.0):
        slab_right += 150.0 * np.exp(-0.5 * ((d_vox[None, None, :] - shift) / 1.5) ** 2)
    assert wct.estimate_wrap_spacing(slab_right, d_vox, (6, 6), 0.0)["source"] == "right_peak"

    slab_single = 10.0 + 150.0 * np.exp(-0.5 * (d_vox[None, None, :] / 1.5) ** 2)
    slab_single = np.broadcast_to(slab_single, (12, 12, len(d_vox))).copy()
    assert wct.estimate_wrap_spacing(slab_single, d_vox, (6, 6), 0.0)["source"] == "fallback"

    # Low-order corridor (deg 1, deg 2, radius filter, and sparse fallback)
    P0 = np.array([50.0, 50.0, 50.0])
    u_vec = np.array([0.0, 1.0, 0.0])
    v_vec = np.array([0.0, 0.0, 1.0])
    w_vec = np.array([1.0, 0.0, 0.0])
    u_coords = (np.arange(H) - 18) * 4.0
    v_coords = (np.arange(W) - 18) * 4.0
    U, V = np.meshgrid(u_coords, v_coords, indexing="ij")
    S_true = (
        P0[None, None, :]
        + U[:, :, None] * u_vec
        + V[:, :, None] * v_vec
        + h_true[:, :, None] * w_vec
    )
    ref_pts = S_true.reshape(-1, 3)

    corr2 = wct.fit_low_order_corridor(ref_pts, P0, u_vec, v_vec, w_vec, u_coords, v_coords, deg=2, max_radius_vox=80.0)
    corr1 = wct.fit_low_order_corridor(ref_pts, P0, u_vec, v_vec, w_vec, u_coords, v_coords, deg=1)
    corr_empty = wct.fit_low_order_corridor(ref_pts[:2], P0, u_vec, v_vec, w_vec, u_coords, v_coords, deg=2)
    assert corr2.shape == (H, W) and corr1.shape == (H, W)
    assert np.all(corr_empty == 0.0)

    # Validation errors on trace_wrap_clamped
    with pytest.raises(ValueError, match="d_vox length"):
        wct.trace_wrap_clamped(slab, d_vox[:5], (18, 18))
    with pytest.raises(ValueError, match="corridor_h shape"):
        wct.trace_wrap_clamped(slab, d_vox, (18, 18), corridor_h=np.zeros((4, 4)))

    # Full trace with corridor (including a NaN corridor cell to hit rejected_corridor_empty)
    corr_with_nan = corr2.copy()
    corr_with_nan[0, 0] = np.nan
    res = wct.trace_wrap_clamped(slab, d_vox, seed_yx=(18, 18), seed_h_vox=0.0, corridor_h=corr_with_nan)
    assert res["M"][18, 18]
    assert not res["M"][6, 6]  # torn hole remains masked
    assert res["stats"]["rejected_corridor_empty"] >= 1

    # FIFO baseline
    fifo = wct.grow_fifo_baseline(slab, d_vox, seed_yx=(18, 18), seed_h_vox=0.0)
    assert fifo["M"].shape == (H, W)

    # evaluate_against_reference: non-empty with box_mm + dip + dense reference points for angle_to_old
    S_est = (
        P0[None, None, :]
        + U[:, :, None] * u_vec
        + V[:, :, None] * v_vec
        + np.where(res["M"], res["H"], 0.0)[:, :, None] * w_vec
    )
    dip = np.full((H, W), 3.0, dtype=np.float64)
    # Dense reference cloud (step 1 vox) so 0.6 mm ball has >= 20 points for PCA angle comparison
    ug_dense, vg_dense = np.meshgrid(np.arange(-72, 73, 2.0), np.arange(-72, 73, 2.0), indexing="ij")
    hd_dense = 0.002 * ((ug_dense / 4.0) ** 2) - 0.001 * ((vg_dense / 4.0) ** 2)
    dense_ref = (
        P0[None, None, :]
        + ug_dense[:, :, None] * u_vec
        + vg_dense[:, :, None] * v_vec
        + hd_dense[:, :, None] * w_vec
    ).reshape(-1, 3)

    ev = wct.evaluate_against_reference(
        S_est,
        res["M"],
        dense_ref,
        u_vec,
        v_vec,
        P0,
        um=20.0,
        step_uv_vox=4.0,
        box_mm=(1.5, 1.5, 1.5, 1.5),
        dip=dip,
    )
    assert ev["within_4"] > 0.95
    assert ev["along_layers"] == 1.0
    assert ev["angle_to_old"] is not None

    # Empty mask evaluation branch
    ev_empty = wct.evaluate_against_reference(
        S_est,
        np.zeros((H, W), dtype=bool),
        dense_ref,
        u_vec,
        v_vec,
        P0,
        um=20.0,
        dip=dip,
    )
    assert ev_empty["valid_px"] == 0
    assert ev_empty["along_layers"] == 0.0


def test_wrap_clamped_tracer_edge_branches():
    prof = np.array([5.0, 20.0, 80.0, 20.0, 5.0], dtype=np.float64)
    assert wct._interp_profile(prof, -2.0) == 5.0
    assert wct._interp_profile(prof, 99.0) == 5.0

    # Default half_win=4, sigma=1.2 branch + out-of-bounds index skip
    top, dl, cval = wct._weighted_depth_score(prof, 0.0, half_win=4, sigma=1.2)
    assert top >= 20.0 and cval == 5.0 and math.isfinite(dl)

    # _sample_clamped_peak reversed bounds + asymmetric step rejection + narrow tol rejection
    ok_rev, _, _, _ = wct._sample_clamped_peak(prof, -2.0, 1.0, 5.0, -5.0, 0.0, thr=10.0, tol_vox=1.0)
    assert ok_rev is False

    asym = np.array([0.0, 0.0, 0.0, 0.0, 100.0, 200.0, 300.0], dtype=np.float64)
    ok_nar, _, _, _ = wct._sample_clamped_peak(asym, 0.0, 1.0, 2.5, 3.6, 2.5, thr=50.0, tol_vox=0.6, half_win=2)
    assert ok_nar is False

    # estimate_wrap_spacing with asymmetric left (-6) & right (+20) wraps (>1.5x ratio) + shallow bump
    d_vox = np.arange(-25.0, 26.0, 1.0)
    slab_asym = np.full((8, 8, len(d_vox)), 15.0, dtype=np.float64)
    for shift in (-6.0, 0.0, 20.0):
        slab_asym += 160.0 * np.exp(-0.5 * ((d_vox[None, None, :] - shift) / 1.2) ** 2)
    # Shallow non-separated shoulder at +4
    slab_asym += 130.0 * np.exp(-0.5 * ((d_vox[None, None, :] - 2.0) / 2.0) ** 2)
    sp_asym = wct.estimate_wrap_spacing(slab_asym, d_vox, (4, 4), 0.0)
    assert sp_asym["w_sep_vox"] <= 10.0

    # _passes_valley_barrier where interior minimum dips below midpoint
    prof_v = np.array([150.0, 20.0, 140.0, 150.0], dtype=np.float64)
    assert not wct._passes_valley_barrier(prof_v, 0.0, 1.0, 0.0, 150.0, 3.0, 150.0, min_delta_vox=1.0, valley_frac=0.5)

    # _fit_local_plane empty neighborhood
    n0, hp0 = wct._fit_local_plane(np.zeros((5, 5)), np.zeros((5, 5), dtype=np.int8), 2, 2, radius=1)
    assert n0 == 0 and math.isnan(hp0)

    # _segment_jumps_and_keep_seed_cc: NaN seed and isolated single finite seed
    all_nan = np.full((5, 5), np.nan)
    assert not wct._segment_jumps_and_keep_seed_cc(all_nan, (2, 2), 3.0, 4.0, 2.0).any()
    iso = np.full((5, 5), np.nan)
    iso[2, 2] = 0.0
    iso_cc = wct._segment_jumps_and_keep_seed_cc(iso, (2, 2), 3.0, 4.0, 2.0)
    assert int(iso_cc.sum()) == 1 and iso_cc[2, 2]

    # trace_wrap_clamped on flat zero slab + out-of-bounds corridor -> hits !ok0 fallback,
    # corridor empty/out-of-range branches, and isolated-seed empty-mask branch
    zero_slab = np.zeros((8, 8, len(d_vox)), dtype=np.float64)
    far_corr = np.full((8, 8), 999.0, dtype=np.float64)
    res_zero = wct.trace_wrap_clamped(zero_slab, d_vox, seed_yx=(4, 4), seed_h_vox=0.0, corridor_h=far_corr, w_sep_vox=8.0)
    assert res_zero["cover"] == 0.0

    # Out-of-bounds corridor within corr clamp but outside slab d_vox range
    oob_corr = np.full((8, 8), 28.0, dtype=np.float64)
    bright_slab = np.full((8, 8, len(d_vox)), 150.0, dtype=np.float64)
    res_oob = wct.trace_wrap_clamped(bright_slab, d_vox, seed_yx=(4, 4), seed_h_vox=24.0, corridor_h=oob_corr, w_sep_vox=4.0)
    assert res_oob["M"].shape == (8, 8)

    # Sparse reference cloud for evaluate_against_reference (len(nb_idx) < 20 branch)
    U, V = np.meshgrid(np.arange(36) * 4.0, np.arange(36) * 4.0, indexing="ij")
    S_flat = np.stack([np.zeros_like(U), U, V], axis=-1)
    sparse_ref = S_flat[::10, ::10].reshape(-1, 3)
    ev_sparse = wct.evaluate_against_reference(
        S_flat,
        np.ones((36, 36), dtype=bool),
        sparse_ref,
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 0.0, 0.0]),
        um=20.0,
    )
    assert ev_sparse["angle_to_old"] is None


# ---------------------------------------------------------------------------
# results/charts.py (isolated into tmp_path so repo PNGs stay untouched)
# ---------------------------------------------------------------------------


def test_charts_generation_into_tmp_path(tmp_path, monkeypatch):
    src_results = Path(charts.__file__).resolve().parent
    for csv_file in src_results.glob("*.csv"):
        shutil.copy2(csv_file, tmp_path / csv_file.name)

    monkeypatch.setattr(charts, "ROOT", tmp_path)
    charts.ram_profiles()
    charts.tracer_and_screen()

    # Also test zero-length bar early return
    fig = charts.Chart(120, "Title", "Subtitle")
    fig.bar(10, 10, 0, charts.BLUE)

    assert (tmp_path / "ram-profiles.png").is_file()
    assert (tmp_path / "tracer-and-screen.png").is_file()
