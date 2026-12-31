"""CPU unit tests for experiments/verda_offload/join_unroll_opt/wrap_clamped_tracer.py."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

OFFLOAD_ROOT = Path(__file__).resolve().parents[1]
JOIN_DIR = OFFLOAD_ROOT / "join_unroll_opt"
if str(JOIN_DIR) not in sys.path:
    sys.path.insert(0, str(JOIN_DIR))

import wrap_clamped_tracer as wct  # noqa: E402


def _make_two_wrap_torn_slab(
    H: int = 80,
    W: int = 80,
    d_min: float = -30.0,
    d_max: float = 30.0,
    step_d: float = 1.0,
    wrap_sep: float = 12.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic 3D slab (H, W, D) with:
    - Target wrap near d = 0 (gentle curved sheet)
    - Adjacent wrap at d = +wrap_sep (brighter, intact everywhere!)
    - An abrupt torn strip across target wrap (u in [40, 48], all v) plus a
      wide torn region above u >= 48 where target wrap is missing on the left
      side (v < 50) while continuing cleanly through a narrow intact bridge
      (v >= 50) — testing that best-first growth wraps around the tear
      without jumping onto the adjacent wrap AND keeps the torn void masked.
    """
    rng = np.random.default_rng(seed)
    d_vox = np.arange(d_min, d_max + 0.5 * step_d, step_d, dtype=np.float64)
    D = d_vox.shape[0]
    uu = np.arange(H, dtype=np.float64)[:, None] - H / 2.0
    vv = np.arange(W, dtype=np.float64)[None, :] - W / 2.0

    # Gentle cylindrical curvature on target wrap (amplitude ~2.5 vx)
    h_target = 0.0012 * (uu ** 2) - 0.0005 * (vv ** 2)
    h_adj = h_target + wrap_sep

    # Torn region on target wrap: strip u in [38, 46], v < 54 (no papyrus in target wrap)
    # Plus an abrupt tear void in u in [50, 62], v in [10, 34]
    torn = np.zeros((H, W), dtype=bool)
    torn[38:47, :54] = True
    torn[50:63, 10:35] = True

    sigma_sheet = 1.8
    slab = np.full((H, W, D), 15.0, dtype=np.float64)

    diff_t = d_vox[None, None, :] - h_target[:, :, None]
    peak_t = 175.0 * np.exp(-0.5 * (diff_t / sigma_sheet) ** 2)
    peak_t[torn, :] = 0.0

    # Adjacent wrap is intact EVERYWHERE and slightly brighter (210 vs 175)
    # so any unclamped follower jumps straight onto it at the torn edge!
    diff_a = d_vox[None, None, :] - h_adj[:, :, None]
    peak_a = 210.0 * np.exp(-0.5 * (diff_a / sigma_sheet) ** 2)

    slab += peak_t + peak_a
    slab += rng.normal(0.0, 2.5, size=slab.shape)
    slab = np.clip(slab, 0.0, 255.0)
    return slab, d_vox, h_target, torn


def test_wrap_clamped_beats_fifo_on_torn_adjacent_wrap() -> None:
    slab, d_vox, h_target, torn = _make_two_wrap_torn_slab(wrap_sep=12.0, seed=42)
    seed_yx = (20, 20)
    seed_h = float(h_target[seed_yx])

    # Baseline plain FIFO BFS (no wrap clamp / no valley barrier / no corridor)
    fifo = wct.grow_fifo_baseline(
        slab, d_vox, seed_yx=seed_yx, seed_h_vox=seed_h, thr=70.0, search_half_vox=16.0
    )
    fifo_m = fifo["M"]
    fifo_err = np.abs(fifo["H"][fifo_m] - h_target[fifo_m])
    fifo_w8 = float((fifo_err <= 8.0).mean())
    fifo_med = float(np.median(fifo_err))

    # Wrap-clamped tracer WITH smooth low-order corridor = flat tangent (0.0)
    # (No copy of true curvature — only loose ±0.45 * W_sep = ±5.4 vx bound)
    corridor = np.zeros_like(h_target)
    wc = wct.trace_wrap_clamped(
        slab,
        d_vox,
        seed_yx=seed_yx,
        seed_h_vox=seed_h,
        corridor_h=corridor,
        cfg=wct.TraceConfig(step_uv_vox=4.0, thr=70.0, valley_frac=0.65),
    )
    wc_m = wc["M"]
    wc_err = np.abs(wc["H"][wc_m] - h_target[wc_m])
    wc_w8 = float((wc_err <= 8.0).mean())
    wc_med = float(np.median(wc_err))

    # Verify baseline jumps onto adjacent wrap
    assert fifo_w8 < 0.5, f"expected FIFO to jump wraps, got w8={fifo_w8:.3f}"
    assert 9.0 <= fifo_med <= 15.0, f"expected FIFO med_dd ~12 vx, got {fifo_med:.3f}"

    # Verify wrap-clamped tracer stays strictly on target wrap AND wraps around tear
    assert abs(wc["w_sep_vox"] - 12.0) <= 1.5, f"bad W_sep estimate: {wc['w_sep_vox']}"
    assert wc["w_sep_info"]["estimated"] is True
    assert wc_w8 >= 0.95, f"expected wc w8 >= 0.95, got {wc_w8:.3f}"
    assert wc_med < 1.5, f"expected wc med_dd < 1.5 vx, got {wc_med:.3f}"

    # Honest torn-void masking: interior of torn region must NOT be marked valid
    torn_interior = np.zeros_like(torn)
    torn_interior[40:45, 5:45] = True
    torn_interior[52:61, 12:33] = True
    assert not np.any(wc_m & torn_interior), "torn void interior must stay honestly masked!"

    # Also verify it actually expanded past the torn strip via the intact bridge (u >= 50)
    assert np.sum(wc_m[50:, :]) > 500, "expected best-first growth to wrap around the tear"

    # Also verify wrap-clamped tracer STILL works WITHOUT any corridor
    wc_nocorr = wct.trace_wrap_clamped(
        slab,
        d_vox,
        seed_yx=seed_yx,
        seed_h_vox=seed_h,
        corridor_h=None,
        cfg=wct.TraceConfig(step_uv_vox=4.0, thr=70.0, valley_frac=0.65),
    )
    nc_err = np.abs(wc_nocorr["H"][wc_nocorr["M"]] - h_target[wc_nocorr["M"]])
    assert float((nc_err <= 8.0).mean()) >= 0.95
    assert float(np.median(nc_err)) < 1.5


def test_estimate_wrap_spacing_and_fallback() -> None:
    slab2, d_vox, h_t, _ = _make_two_wrap_torn_slab(wrap_sep=12.0, seed=7)
    info = wct.estimate_wrap_spacing(slab2, d_vox, (15, 15), float(h_t[15, 15]))
    assert info["estimated"] is True
    assert abs(info["w_sep_vox"] - 12.0) <= 1.0

    # Single-sheet slab must fall back cleanly to 12.0 vx
    D = d_vox.shape[0]
    single = np.full((32, 32, D), 15.0, dtype=np.float64)
    single += 180.0 * np.exp(-0.5 * (d_vox[None, None, :] / 1.8) ** 2)
    info_fb = wct.estimate_wrap_spacing(single, d_vox, (16, 16), 0.0, fallback_vox=12.0)
    assert info_fb["estimated"] is False
    assert info_fb["source"] == "fallback"
    assert math.isclose(info_fb["w_sep_vox"], 12.0)


def test_valley_barrier_blocks_close_cross_wrap_hop() -> None:
    # Put an adjacent wrap ONLY 3.5 vx away (inside max_step=4.0 vx!) separated by a deep air gap
    H, W = 32, 48
    d_vox = np.arange(-12.0, 16.5, 0.5, dtype=np.float64)
    slab = np.full((H, W, d_vox.size), 10.0, dtype=np.float64)
    # Left half has target wrap at d=0; right half ONLY has wrap at d=+3.8 vx
    # Separated by deep air gap at d=+1.9 vx (intensity ~15 vs peaks ~180)
    slab[:, :24, :] += 180.0 * np.exp(-0.5 * (d_vox[None, None, :] / 0.8) ** 2)
    slab[:, 24:, :] += 180.0 * np.exp(-0.5 * ((d_vox[None, None, :] - 3.8) / 0.8) ** 2)

    res = wct.trace_wrap_clamped(
        slab,
        d_vox,
        seed_yx=(16, 8),
        seed_h_vox=0.0,
        w_sep_vox=12.0,
        cfg=wct.TraceConfig(thr=70.0, max_step_vox=4.2, valley_min_delta_vox=1.5, valley_frac=0.65),
    )
    assert res["stats"]["rejected_valley"] > 0, "expected valley barrier rejections"
    assert not np.any(res["M"][:, 25:]), "must NOT hop across air gap onto wrap at +3.8 vx"


def test_corridor_never_fills_empty_air() -> None:
    H, W = 24, 24
    d_vox = np.arange(-16.0, 16.5, 1.0, dtype=np.float64)
    slab = np.full((H, W, d_vox.size), 12.0, dtype=np.float64)
    # Only a tiny valid island around seed (12, 12); everywhere else is empty air
    slab[9:16, 9:16, :] += 180.0 * np.exp(-0.5 * (d_vox[None, None, :] / 1.5) ** 2)
    corridor = np.zeros((H, W), dtype=np.float64)
    res = wct.trace_wrap_clamped(slab, d_vox, seed_yx=(12, 12), seed_h_vox=0.0, corridor_h=corridor)
    assert np.all(~res["M"][:7, :]) and np.all(~res["M"][18:, :])
    assert np.all(~res["M"][:, :7]) and np.all(~res["M"][:, 18:])
    assert res["M"][12, 12]


def test_pre_smooth_jump_segmentation_and_determinism() -> None:
    H, W = 32, 32
    h_raw = np.zeros((H, W), dtype=np.float64)
    h_raw[:, 16:] = 10.0  # sudden 10 vx jump (other wrap)
    h_raw[5:8, 5:8] = np.nan  # tear hole
    seg = wct._segment_jumps_and_keep_seed_cc(
        h_raw, seed_yx=(16, 8), jump_thr_vox=3.6, step_uv_vox=4.0, max_raw_slope=2.0
    )
    assert seg[16, 8]
    assert not np.any(seg[:, 16:]), "disconnected adjacent wrap must be pruned"
    assert not np.any(seg[5:8, 5:8]), "torn hole must remain invalid"

    slab, d_vox, h_t, _ = _make_two_wrap_torn_slab(H=48, W=48, seed=123)
    r1 = wct.trace_wrap_clamped(slab, d_vox, (12, 12), float(h_t[12, 12]))
    r2 = wct.trace_wrap_clamped(slab, d_vox, (12, 12), float(h_t[12, 12]))
    assert np.array_equal(r1["M"], r2["M"])
    assert np.allclose(r1["H"][r1["M"]], r2["H"][r2["M"]], atol=0.0, rtol=0.0)


def test_fit_low_order_corridor_and_evaluate_metrics() -> None:
    rng = np.random.default_rng(0)
    u = np.array([1.0, 0.0, 0.0])
    v = np.array([0.0, 1.0, 0.0])
    w = np.array([0.0, 0.0, 1.0])
    P0 = np.array([100.0, 200.0, 300.0])
    ug = np.linspace(-80, 80, 41)
    vg = np.linspace(-80, 80, 41)
    U, V = np.meshgrid(ug, vg, indexing="ij")
    D_true = 0.0005 * U ** 2 - 0.0003 * V ** 2
    pts = P0 + U.ravel()[:, None] * u + V.ravel()[:, None] * v + D_true.ravel()[:, None] * w
    # Inject a small number of outlier points on an adjacent wrap
    out_pts = pts[:20] + 12.0 * w
    all_pts = np.concatenate([pts, out_pts], axis=0)
    corr = wct.fit_low_order_corridor(all_pts, P0, u, v, w, ug, vg, deg=2)
    assert np.median(np.abs(corr - D_true)) < 0.5

    S = P0 + U[..., None] * u + V[..., None] * v + (D_true + rng.normal(0, 0.3, U.shape))[..., None] * w
    M = np.ones(U.shape, dtype=bool)
    metrics = wct.evaluate_against_reference(S, M, pts, u, v, P0, um=9.596, step_uv_vox=4.0)
    assert metrics["within_4"] >= 0.99
    assert metrics["within_8"] >= 0.99
    assert metrics["med_dd"] < 1.0
