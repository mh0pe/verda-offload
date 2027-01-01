"""Portable Stage-2 tile screening planner with exact edge-aligned overlap halos.

Implements the 384x384 (stride 192) coarse-to-fine discovery planner used to skip
off-depth Reader V5 tiles where Stage-1 full-coverage screening (Reader V3 across
all five depths plus Reader V5 at depth 0) shows no signal above threshold.

Key properties:
  - Uses exact quarter-resolution tile output-footprint overlap for halo dilation
    so shortened edge-aligned terminal tiles never omit a contributing neighbor.
  - Supports the experimental `direct20` preset (thr=0.20, halo_tiles=0) computed
    via disjoint-strip rectangle sums.
  - Marks skipped coordinates explicitly as SCREENED-NEGATIVE (unknown, never
    dense-evaluated negative evidence).
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

TILE_SIZE = 384
TILE_STRIDE = 192
Q_SCALE = 4
DEFAULT_DEPTHS: Tuple[int, ...] = (-8, -4, 0, 4, 8)
DEFAULT_OFF_DEPTHS: Tuple[int, ...] = (-4, 4, -8, 8)

NEGATIVE_EVIDENCE_NOTE = (
    "Skipped coordinates are SCREENED-NEGATIVE: they have no off-depth Reader V5 "
    "evaluation and must be treated as unknown in scientific comparisons. "
    "Geometric overlap coverage does not establish model recall on new scrolls."
)

PRESETS: Dict[str, dict] = {
    "safe": {
        "thr_v3": 0.30,
        "thr_v5_d0": 0.30,
        "halo_tiles": 1,
        "v3_scope": "all5",
        "min_px": 1,
        "note": "0 / 97,577,622 missed V5 >=0.35 px on 289 calibration sheets.",
    },
    "strict_low": {
        "thr_v3": 0.05,
        "thr_v5_d0": 0.05,
        "halo_tiles": 1,
        "v3_scope": "all5",
        "min_px": 1,
        "note": "Ultra-conservative; skips only near-zero background.",
    },
    "balanced": {
        "thr_v3": 0.35,
        "thr_v5_d0": 0.35,
        "halo_tiles": 1,
        "v3_scope": "all5",
        "min_px": 1,
        "note": "0 / 97,577,622 missed V5 >=0.35 px on 289 calibration sheets.",
    },
    "aggressive": {
        "thr_v3": 0.35,
        "thr_v5_d0": 0.35,
        "halo_tiles": 1,
        "v3_scope": "depth",
        "min_px": 1,
        "note": "Missed 594 / 49,406,710 V5 >=0.35 px on 148 replay sheets.",
    },
    "direct20": {
        "thr_v3": 0.20,
        "thr_v5_d0": 0.20,
        "halo_tiles": 0,
        "v3_scope": "all5",
        "min_px": 1,
        "note": "Experimental: 0 / 49,406,710 missed V5 >=0.35 px on 148 sheets; no whole-tile halo.",
    },
}


def tile_starts(length: int, tile: int = TILE_SIZE, stride: int = TILE_STRIDE) -> List[int]:
    """Return full-resolution tile start coordinates matching a stride-192 edge-aligned grid."""
    if length < tile:
        raise ValueError(f"Dimension {length} is smaller than tile size {tile}")
    starts = list(range(0, length - tile + 1, stride))
    last = length - tile
    if starts[-1] != last:
        starts.append(last)
    return starts


def tile_boxes_q(height_q: int, width_q: int, *, tile: int = TILE_SIZE,
                 stride: int = TILE_STRIDE, q_scale: int = Q_SCALE) -> List[Tuple[int, int, int, int]]:
    """Return (y0, y1, x0, x1) quarter-resolution tile boxes in row-major order."""
    if tile % q_scale or stride % q_scale:
        raise ValueError("tile and stride must be divisible by q_scale")
    tq = tile // q_scale
    ys = tile_starts(height_q * q_scale, tile, stride)
    xs = tile_starts(width_q * q_scale, tile, stride)
    return [(y // q_scale, y // q_scale + tq, x // q_scale, x // q_scale + tq)
            for y in ys for x in xs]


def _overlaps_mask(active_grid: np.ndarray, boxes: Sequence[Tuple[int, int, int, int]],
                   hq: int, wq: int) -> np.ndarray:
    """Boolean (ny, nx) mask of tiles whose footprint intersects any active tile."""
    ny, nx = active_grid.shape
    cov = np.zeros((hq, wq), dtype=bool)
    flat_active = active_grid.ravel()
    for is_on, (y0, y1, x0, x1) in zip(flat_active, boxes):
        if is_on:
            cov[y0:y1, x0:x1] = True
    out = np.zeros(ny * nx, dtype=bool)
    for i, (y0, y1, x0, x1) in enumerate(boxes):
        if cov[y0:y1, x0:x1].any():
            out[i] = True
    return out.reshape(ny, nx)


def _tile_hit_counts(hit: np.ndarray, ys_q: Sequence[int], xs_q: Sequence[int], tq: int) -> np.ndarray:
    """Count True pixels in every (y, y+tq) x (x, x+tq) box via disjoint-strip prefix sums."""
    ny, nx = len(ys_q), len(xs_q)
    integral = np.pad(hit.astype(np.int32), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    y0 = np.asarray(ys_q, dtype=np.intp)[:, None]
    y1 = y0 + tq
    x0 = np.asarray(xs_q, dtype=np.intp)[None, :]
    x1 = x0 + tq
    return integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]


def core_input_coverage(active_grid: np.ndarray, nonempty_grid: np.ndarray,
                        height_full: int, width_full: int,
                        *, tile: int = TILE_SIZE, stride: int = TILE_STRIDE,
                        q_scale: int = Q_SCALE) -> np.ndarray:
    """Return quarter-resolution mask of pixels retaining every contributing nonempty tile."""
    hq, wq = height_full // q_scale, width_full // q_scale
    boxes = tile_boxes_q(hq, wq, tile=tile, stride=stride, q_scale=q_scale)
    missing = np.zeros((hq, wq), dtype=bool)
    for is_act, is_ne, (y0, y1, x0, x1) in zip(active_grid.ravel(), nonempty_grid.ravel(), boxes):
        if is_ne and not is_act:
            missing[y0:y1, x0:x1] = True
    return ~missing


def plan_tiles(
    v3_maps: Mapping[int, np.ndarray],
    v5_d0: np.ndarray,
    support_mask: np.ndarray,
    *,
    target_depth: int,
    preset: str = "safe",
    thr_v3: Optional[float] = None,
    thr_v5_d0: Optional[float] = None,
    halo_tiles: Optional[int] = None,
    v3_scope: Optional[str] = None,
    min_px: Optional[int] = None,
) -> dict:
    """Compute Stage-2 active tile grid and provenance summary for one off-center depth."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    cfg = dict(PRESETS[preset])
    if thr_v3 is not None:
        cfg["thr_v3"] = float(thr_v3)
    if thr_v5_d0 is not None:
        cfg["thr_v5_d0"] = float(thr_v5_d0)
    if halo_tiles is not None:
        cfg["halo_tiles"] = int(halo_tiles)
    if v3_scope is not None:
        cfg["v3_scope"] = str(v3_scope)
    if min_px is not None:
        cfg["min_px"] = int(min_px)

    if cfg["v3_scope"] not in ("all5", "depth"):
        raise ValueError("v3_scope must be 'all5' or 'depth'")
    if cfg["halo_tiles"] < 0 or cfg["min_px"] < 1:
        raise ValueError("halo_tiles must be >= 0 and min_px must be >= 1")

    v5_d0 = np.asarray(v5_d0, dtype=np.float32)
    mask = np.asarray(support_mask, dtype=bool)
    hq, wq = v5_d0.shape
    if mask.shape != (hq, wq):
        raise ValueError("support_mask shape must match v5_d0")
    if cfg["v3_scope"] == "all5":
        if not set(DEFAULT_DEPTHS).issubset(v3_maps.keys()):
            raise ValueError("v3_scope='all5' requires all five depths (-8, -4, 0, 4, 8)")
        v3_hit = np.zeros((hq, wq), dtype=bool)
        for d in DEFAULT_DEPTHS:
            arr = np.asarray(v3_maps[d], dtype=np.float32)
            if arr.shape != (hq, wq):
                raise ValueError(f"v3_maps[{d}] shape mismatch")
            v3_hit |= arr >= cfg["thr_v3"]
    else:
        if target_depth not in v3_maps:
            raise ValueError(f"Missing v3_maps[{target_depth}]")
        arr = np.asarray(v3_maps[target_depth], dtype=np.float32)
        if arr.shape != (hq, wq):
            raise ValueError(f"v3_maps[{target_depth}] shape mismatch")
        v3_hit = arr >= cfg["thr_v3"]

    hit = v3_hit | (v5_d0 >= cfg["thr_v5_d0"])
    tq = TILE_SIZE // Q_SCALE
    ys_q = [y // Q_SCALE for y in tile_starts(hq * Q_SCALE)]
    xs_q = [x // Q_SCALE for x in tile_starts(wq * Q_SCALE)]
    boxes = tile_boxes_q(hq, wq)

    nonempty = _tile_hit_counts(mask, ys_q, xs_q, tq) > 0
    core_active = _tile_hit_counts(hit, ys_q, xs_q, tq) >= cfg["min_px"]
    active = core_active.copy()
    for _ in range(cfg["halo_tiles"]):
        active = _overlaps_mask(active, boxes, hq, wq)

    # Keep blank-anchor neighbors eligible whenever dilation selects them,
    # because Stage-2 off-depth support can extend beyond the Stage-1 mask.
    ny, nx = active.shape
    return {
        "preset": preset,
        "target_depth": int(target_depth),
        "grid_hw": [ny, nx],
        "total_tiles": int(ny * nx),
        "nonempty_tiles": int(nonempty.sum()),
        "core_active_tiles": int(core_active.sum()),
        "active_tiles": int(active.sum()),
        "skipped_nonempty_tiles": int((nonempty & ~active).sum()),
        "active_grid": active,
        "nonempty_grid": nonempty,
        "note": NEGATIVE_EVIDENCE_NOTE,
    }
