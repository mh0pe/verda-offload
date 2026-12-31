"""Unit tests for verda_fleet.tile_screen overlap halos and Direct20 retention."""
import numpy as np

from verda_fleet.tile_screen import (
    DEFAULT_DEPTHS,
    NEGATIVE_EVIDENCE_NOTE,
    core_input_coverage,
    plan_tiles,
    tile_boxes_q,
    tile_starts,
)


def _blank_inputs(hq, wq):
    mask = np.ones((hq, wq), dtype=bool)
    v3 = {d: np.zeros((hq, wq), dtype=np.float32) for d in DEFAULT_DEPTHS}
    v5 = np.zeros((hq, wq), dtype=np.float32)
    return v3, v5, mask


def test_terminal_tile_edge_overlap_width_580():
    # Width 580 -> starts 0, 192, 196 (quarter-res width 145, starts 0, 48, 49).
    assert tile_starts(580) == [0, 192, 196]
    v3, v5, mask = _blank_inputs(96, 145)
    v3[-4][0, 0] = 0.40
    res = plan_tiles(v3, v5, mask, target_depth=-4, preset="safe")
    assert res["active_tiles"] == 3
    cov = core_input_coverage(res["active_grid"], res["nonempty_grid"], 384, 580)
    assert int((~cov[:, :96]).sum()) == 0
    assert "SCREENED-NEGATIVE" in NEGATIVE_EVIDENCE_NOTE


def test_non_adjacent_overlap_preserved_with_blank_anchor():
    # Width 640 -> quarter-res 160; blank tile at index 1 still propagates to index 2.
    v3, v5, mask = _blank_inputs(96, 160)
    mask[:, 48:144] = False
    v3[0][10, 10] = 0.50
    res = plan_tiles(v3, v5, mask, target_depth=-4, preset="safe")
    assert res["active_grid"][0, 0]
    assert res["active_grid"][0, 1]


def test_direct20_keeps_all_contributors_without_halo():
    hq, wq = 144, 192
    v3, v5, mask = _blank_inputs(hq, wq)
    # Place a sub-0.30 pixel inside an overlapping corner shared by multiple tiles.
    v3[8][60, 70] = 0.22
    res = plan_tiles(v3, v5, mask, target_depth=-4, preset="direct20")
    boxes = tile_boxes_q(hq, wq)
    for is_on, (y0, y1, x0, x1) in zip(res["active_grid"].ravel(), boxes):
        covers = (y0 <= 60 < y1) and (x0 <= 70 < x1)
        assert bool(is_on) == covers
