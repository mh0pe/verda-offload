"""Shared tifxyz surface I/O helpers matching marks-between-scans (9925d976df) and cut-and-rejoin."""
from __future__ import annotations

import io
import json
import os

import numpy as np

from .scans import read


def load_tifxyz(folder: str):
    """Load positions as rows x columns x (z, y, x) float64 (NaN where empty) and meta dict."""
    import tifffile

    if os.path.isdir(folder):
        folder = os.path.abspath(folder)
    folder = folder.rstrip("/")
    get = lambda n: read(f"{folder}/{n}")
    meta = get("meta.json")
    if meta is None:
        raise FileNotFoundError(f"no tifxyz found at {folder}")
    p = np.stack([tifffile.imread(io.BytesIO(get(f"{a}.tif"))).astype("f8") for a in "zyx"], -1)
    p[~(p > 0).all(-1)] = np.nan
    return p, json.loads(meta)


def save_tifxyz(folder: str, p: np.ndarray, meta: dict, source_folder: str | None = None) -> None:
    """Write a tifxyz folder using float32 z/y/x GeoTIFFs (-1 where empty) and meta.json.

    When source_folder is supplied and contains a matching mask.png, preserves it
    with invalid/lost cells zeroed (matching marks-between-scans 9925d976df).
    """
    import tifffile

    os.makedirs(folder, exist_ok=True)
    ok = np.isfinite(p).all(-1)
    for i, a in enumerate("zyx"):
        tifffile.imwrite(f"{folder}/{a}.tif", np.where(ok, p[..., i], -1).astype("f4"))
    bbox = [p[ok].min(0)[::-1].tolist(), p[ok].max(0)[::-1].tolist()] if ok.any() else [[0, 0, 0], [0, 0, 0]]
    out_meta = dict(meta, bbox=bbox)
    with open(f"{folder}/meta.json", "w") as f:
        json.dump(out_meta, f, indent=1)
    if source_folder:
        src = os.path.abspath(source_folder) if os.path.isdir(source_folder) else source_folder.rstrip("/")
        mask_bytes = read(f"{src}/mask.png")
        if mask_bytes is not None:
            from PIL import Image

            im = Image.open(io.BytesIO(mask_bytes))
            if (im.height, im.width) == p.shape[:2]:
                arr = np.array(im)
                arr[~ok] = 0
                Image.fromarray(arr).save(f"{folder}/mask.png")


def spacing(p: np.ndarray) -> float:
    """Median voxel distance between neighboring grid cells."""
    return float(
        np.nanmedian(
            [np.nanmedian(np.linalg.norm(np.diff(p, axis=i), axis=-1)) for i in (0, 1)]
        )
    )
