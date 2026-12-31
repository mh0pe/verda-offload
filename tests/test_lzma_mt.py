"""Tests for vesuvius_core.lzma_mt and vesuvius_core.fleet."""
import lzma
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vesuvius_core import fleet, lzma_mt
from native import kernels


def test_lzma_mt_roundtrip():
    if not lzma_mt.available():
        pytest.skip("liblzma_mt.so not built")
    payload = (b"vesuvius-challenge-test-" * 5000) + bytes(range(256)) * 100
    compressed = lzma_mt.compress(payload, preset=2, threads=2, block_size=65536)
    assert lzma.decompress(compressed) == payload
    assert lzma_mt.decompress(compressed, threads=2) == payload
    # Cross-check with stdlib-compressed input
    stdlib_xz = lzma.compress(payload, preset=2)
    assert lzma_mt.decompress(stdlib_xz, threads=2) == payload


def test_fleet_reexport():
    assert hasattr(fleet, "ram_budget")


def test_kernels_cells_and_nearest():
    pts = np.array(
        [[10.0, 20.0, 30.0], [12.0, 20.0, 30.0], [100.0, 200.0, 300.0]],
        dtype=np.float32,
    )
    k = kernels.cells(pts)
    order = np.argsort(k, kind="stable")
    ks, is_ = k[order], order.astype(np.int64)
    q = np.array([[10.5, 20.0, 30.0], [500.0, 500.0, 500.0]], dtype=np.float32)
    idx = kernels.nearest(q, pts, ks, is_, reach=5.5)
    np.testing.assert_array_equal(idx, np.array([0, -1], dtype=np.int64))
