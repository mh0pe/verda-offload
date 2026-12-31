"""Tests for vesuvius_core.surfaces."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vesuvius_core import surfaces


def test_tifxyz_roundtrip(tmp_path):
    pytest.importorskip("tifffile")
    p = np.zeros((4, 5, 3), dtype=np.float64)
    for r in range(4):
        for c in range(5):
            p[r, c] = [100.0 + r * 8.0, 200.0 + c * 8.0, 300.0]
    p[1, 2] = np.nan
    out = tmp_path / "surf"
    surfaces.save_tifxyz(str(out), p, {"uuid": "test", "scale": [0.125, 0.125]})
    loaded, meta = surfaces.load_tifxyz(str(out))
    np.testing.assert_allclose(loaded, p, equal_nan=True)
    assert meta["uuid"] == "test"
    assert meta["bbox"] == [[300.0, 200.0, 100.0], [300.0, 232.0, 124.0]]
    assert np.isclose(surfaces.spacing(loaded), 8.0)
