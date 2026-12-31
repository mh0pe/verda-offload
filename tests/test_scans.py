"""Tests for vesuvius_core.scans."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vesuvius_core import scans


def test_local_zarr_v2_box(tmp_path):
    root = tmp_path / "vol.zarr" / "0"
    root.mkdir(parents=True)
    meta = {
        "shape": [8, 8, 8],
        "chunks": [4, 4, 4],
        "dtype": "|u1",
        "compressor": None,
        "dimension_separator": "/",
    }
    (root / ".zarray").write_text(json.dumps(meta))
    arr = np.arange(512, dtype=np.uint8).reshape(8, 8, 8)
    for cz in range(2):
        for cy in range(2):
            for cx in range(2):
                p = root / str(cz) / str(cy) / str(cx)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(arr[cz*4:(cz+1)*4, cy*4:(cy+1)*4, cx*4:(cx+1)*4].tobytes())
    s = scans.Scan(str(tmp_path / "vol.zarr"), level=0)
    box = s.box((2, 2, 2), 4)
    np.testing.assert_array_equal(box, arr[2:6, 2:6, 2:6])
    oob = s.box((-2, 0, 0), 4)
    assert np.all(oob[:2] == 0)
    np.testing.assert_array_equal(oob[2:], arr[0:2, 0:4, 0:4])
    s.forget()
    assert s.cache == {}


def test_read_local_span(tmp_path):
    p = tmp_path / "data.bin"
    p.write_bytes(bytes(range(32)))
    assert scans.read(str(p), (4, 9)) == bytes(range(4, 10))
    assert scans.read(str(p), (-5, 0)) == bytes(range(27, 32))
    assert scans.read(str(tmp_path / "missing.bin")) is None
