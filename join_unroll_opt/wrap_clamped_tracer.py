#!/usr/bin/env python3
"""Deterministic wrap-clamped height-field sheet follower.

Pure NumPy/SciPy implementation (no Numba, no OpenCV, no CUDA) designed to
prevent cross-wrap jumps at torn edges via four physical anti-jump constraints:

1. Local wrap-spacing estimator (``W_sep``) + dual-anchor corridor clamp:
   Estimates inter-wrap spacing ``W_sep`` from 1D normal profile peaks around
   seed ``P0`` (outside ``±3`` vx, fallback ``12.0`` vx). Clamps every step to
   ``|h - h_pred| <= min(0.35 * W_sep, max_step_vox)`` and clamps free-space
   extension against a smooth low-order tangent/cylindrical wrap corridor
   ``|h - h_extrap| <= 0.45 * W_sep``. The corridor is used ONLY as a loose
   half-wrap bound and never as a hard copy or synthetic fill.
2. Inter-wrap air-gap valley barrier:
   Rejects any step with ``|h_cand - h0| > 1.5`` vx when the normal profile
   between ``h0`` and ``h_cand`` dips below ``valley_frac * min(peak0, peak1)``.
3. Best-first priority-queue (max-confidence min-heap) frontier growth:
   Expands crisp, high-confidence intact papyrus around torn edges before
   low-confidence tear margins instead of plain FIFO BFS.
4. Pre-smooth jump segmentation + honest torn-void masking:
   Disconnects neighbor jumps ``> min(0.30 * W_sep, 4.0)`` vx and prunes
   high-slope cells BEFORE smoothing, keeps only the connected component
   containing ``P0``, and leaves torn voids honestly masked invalid (no fake
   bridging or inward/outward dilation across tears).

Coordinate convention
---------------------
A slab has shape ``(H, W, D)`` where axis 0 is ``u``, axis 1 is ``v``, and
axis 2 is normal depth ``d``. ``d_vox`` maps depth index ``k`` to signed
normal offset in voxels (e.g. ``np.arange(D) * step_d - d_half``).
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


# Default Gaussian depth weighting inspired by follow_dir.py (EW sigma=1.2)
_EW_DEFAULT = np.array(
    [
        0.00064432,
        0.0073228223,
        0.0415587015,
        0.117774713,
        0.1666666667,
        0.117774713,
        0.0415587015,
        0.0073228223,
        0.00064432,
    ],
    dtype=np.float64,
)
_EW_DEFAULT /= _EW_DEFAULT.sum()


@dataclass(frozen=True)
class TraceConfig:
    """Parameters for :func:`trace_wrap_clamped`."""

    step_uv_vox: float = 4.0
    thr: float = 70.0
    fit_radius: int = 3
    tol_vox: float = 1.6
    max_step_vox: float = 4.0
    step_wsep_frac: float = 0.35
    corridor_wsep_frac: float = 0.45
    jump_wsep_frac: float = 0.30
    jump_max_vox: float = 4.0
    valley_min_delta_vox: float = 1.5
    valley_frac: float = 0.65
    seed_search_vox: float = 6.0
    w_sep_min_vox: float = 3.0
    w_sep_max_vox: float = 40.0
    w_sep_fallback_vox: float = 12.0
    max_tries: int = 4
    smooth_sigma: float = 1.5
    max_slope: float = 1.5
    max_raw_slope: float = 2.0
    min_smooth_weight: float = 0.45
    plane_reg: float = 0.8
    profile_half_win: int = 4


def _interp_profile(prof: np.ndarray, idx_f: float) -> float:
    """Linear interpolation of a 1D depth profile at float index ``idx_f``."""
    n = prof.shape[0]
    if idx_f <= 0.0:
        return float(prof[0])
    if idx_f >= n - 1:
        return float(prof[n - 1])
    i0 = int(math.floor(idx_f))
    t = idx_f - i0
    return float(prof[i0] * (1.0 - t) + prof[i0 + 1] * t)


def _vox_to_idx(d_vox: float, d0_vox: float, step_d_vox: float) -> float:
    return (d_vox - d0_vox) / step_d_vox


def _idx_to_vox(idx_f: float, d0_vox: float, step_d_vox: float) -> float:
    return d0_vox + idx_f * step_d_vox


def _local_profile_patch(
    slab: np.ndarray, a: int, b: int, radius: int = 1
) -> np.ndarray:
    """Mean 1D depth profile in a small ``(2r+1)x(2r+1)`` neighborhood."""
    H, W, _ = slab.shape
    y0 = max(0, a - radius)
    y1 = min(H, a + radius + 1)
    x0 = max(0, b - radius)
    x1 = min(W, b + radius + 1)
    return slab[y0:y1, x0:x1, :].mean(axis=(0, 1), dtype=np.float64)


def _weighted_depth_score(
    prof: np.ndarray, center_idx: float, half_win: int = 4, sigma: float = 1.2
) -> Tuple[float, float, float]:
    """Compute weighted peak response, centroid offset (in idx), and center val.

    Returns ``(top_score, delta_idx, peak_val_at_center)``.
    """
    n = prof.shape[0]
    if half_win == 4 and abs(sigma - 1.2) < 1e-6:
        ew = _EW_DEFAULT
    else:
        e = np.arange(-half_win, half_win + 1, dtype=np.float64)
        ew = np.exp(-0.5 * (e / sigma) ** 2)
        ew /= ew.sum()

    t_sum = 0.0
    g_sum = 0.0
    top = 0.0
    for k in range(-half_win, half_win + 1):
        idx = center_idx + k
        if idx < 0.0 or idx > n - 1:
            continue
        val = _interp_profile(prof, idx)
        wval = val * float(ew[k + half_win])
        t_sum += wval
        g_sum += wval * k
        if val > top:
            top = val
    dl = (g_sum / t_sum) if t_sum > 1e-9 else 9.0
    cval = _interp_profile(prof, min(max(center_idx, 0.0), float(n - 1)))
    return top, dl, cval


def _sample_clamped_peak(
    prof: np.ndarray,
    d0_vox: float,
    step_d_vox: float,
    lo_vox: float,
    hi_vox: float,
    h_pred_vox: float,
    thr: float,
    tol_vox: float,
    half_win: int = 4,
) -> Tuple[bool, float, float, float]:
    """Locate the strongest valid peak inside ``[lo_vox, hi_vox]``.

    Biases slightly toward ``h_pred_vox`` only to break exact ties; refuses to
    return any height outside ``[lo_vox, hi_vox]``.

    Returns ``(ok, h_cand_vox, conf_score, peak_val)``.
    """
    n = prof.shape[0]
    lo_idx = max(0.0, _vox_to_idx(lo_vox, d0_vox, step_d_vox))
    hi_idx = min(float(n - 1), _vox_to_idx(hi_vox, d0_vox, step_d_vox))
    if hi_idx < lo_idx - 1e-9:
        return False, float("nan"), 0.0, 0.0

    # Sample densely at <= 0.5 depth-index steps (and always include endpoints)
    n_steps = max(1, int(math.ceil((hi_idx - lo_idx) / 0.5)))
    best_score = -1.0
    best_idx = lo_idx
    best_val = 0.0
    pred_idx = _vox_to_idx(h_pred_vox, d0_vox, step_d_vox)

    for s in range(n_steps + 1):
        idx = lo_idx + (hi_idx - lo_idx) * (s / n_steps)
        val = _interp_profile(prof, idx)
        # Tiny tie-breaker (1e-4) favoring proximity to h_pred_vox
        tie = -1e-4 * abs(idx - pred_idx)
        if val + tie > best_score:
            best_score = val + tie
            best_idx = idx
            best_val = val

    if best_val < thr:
        return False, float("nan"), float(best_val), float(best_val)

    # Local centroid refinement strictly inside [lo_vox, hi_vox]
    _, dl_idx, _ = _weighted_depth_score(prof, best_idx, half_win=min(half_win, 2), sigma=1.2)
    dl_vox = dl_idx * step_d_vox
    if abs(dl_vox) > max(tol_vox * 1.5, 2.5):
        # Asymmetric half-peak / broad tear margin; reject if strongly uncentered
        return False, float("nan"), float(best_val), float(best_val)

    h_cand = _idx_to_vox(best_idx, d0_vox, step_d_vox) + 0.5 * dl_vox
    if h_cand < lo_vox or h_cand > hi_vox:
        h_cand = min(max(h_cand, lo_vox), hi_vox)

    # Confirm the actual profile intensity at the refined peak still clears thr
    cand_idx = _vox_to_idx(h_cand, d0_vox, step_d_vox)
    cand_val = _interp_profile(prof, cand_idx)
    if cand_val < thr:
        return False, float("nan"), float(cand_val), float(cand_val)

    # Also enforce centroid offset relative to h_pred is bounded when close
    if abs(h_cand - h_pred_vox) > tol_vox and (hi_vox - lo_vox) <= 2.0 * tol_vox:
        return False, float("nan"), float(cand_val), float(cand_val)

    return True, float(h_cand), float(cand_val), float(cand_val)


def estimate_wrap_spacing(
    slab: np.ndarray,
    d_vox: np.ndarray,
    seed_yx: Tuple[int, int],
    seed_h_vox: float,
    min_sep_vox: float = 3.0,
    max_sep_vox: float = 40.0,
    fallback_vox: float = 12.0,
    patch_radius: int = 3,
    valley_ratio_max: float = 0.85,
) -> Dict[str, Any]:
    """Estimate local inter-wrap spacing ``W_sep`` (voxels) from 1D normal peaks.

    Looks for distinct local maxima outside ``±min_sep_vox`` from the seed peak
    that are separated from the seed peak by an inter-wrap valley dipping below
    ``valley_ratio_max * min(seed_peak, cand_peak)``. Falls back to
    ``fallback_vox`` (12.0 vx) when no adjacent wrap peak is detected.
    """
    d_vox = np.asarray(d_vox, dtype=np.float64)
    d0 = float(d_vox[0])
    step_d = float(d_vox[1] - d_vox[0]) if len(d_vox) > 1 else 1.0
    sy, sx = int(seed_yx[0]), int(seed_yx[1])
    prof = _local_profile_patch(slab, sy, sx, radius=patch_radius)
    smooth_sigma = max(0.5, 0.8 / max(step_d, 1e-6))
    ps = gaussian_filter1d(prof, sigma=smooth_sigma, mode="nearest")

    seed_idx_f = min(max(_vox_to_idx(seed_h_vox, d0, step_d), 0.0), float(len(ps) - 1))
    seed_i = int(round(seed_idx_f))
    # Snap seed peak within ±2 vx for spacing reference
    sr = max(1, int(round(2.0 / max(step_d, 1e-6))))
    sl0, sl1 = max(0, seed_i - sr), min(len(ps), seed_i + sr + 1)
    seed_peak_i = sl0 + int(np.argmax(ps[sl0:sl1]))
    seed_peak_val = float(ps[seed_peak_i])
    seed_peak_vox = float(d_vox[seed_peak_i])

    bg = float(np.median(ps))
    min_peak_h = bg + 0.25 * max(1.0, seed_peak_val - bg)

    left_d: Optional[float] = None
    right_d: Optional[float] = None
    cand_peaks = []
    for k in range(1, len(ps) - 1):
        if ps[k] >= ps[k - 1] and ps[k] > ps[k + 1] and ps[k] >= min_peak_h:
            sep = float(d_vox[k]) - seed_peak_vox
            asep = abs(sep)
            if asep <= min_sep_vox or asep > max_sep_vox:
                continue
            lo_k, hi_k = (k, seed_peak_i) if k < seed_peak_i else (seed_peak_i, k)
            if hi_k - lo_k < 2:
                continue
            valley = float(np.min(ps[lo_k + 1 : hi_k]))
            if valley > valley_ratio_max * min(seed_peak_val, float(ps[k])):
                continue
            cand_peaks.append((asep, sep, float(d_vox[k]), float(ps[k]), valley))

    cand_peaks.sort(key=lambda t: t[0])
    for asep, sep, _, _, _ in cand_peaks:
        if sep < 0 and left_d is None:
            left_d = asep
        elif sep > 0 and right_d is None:
            right_d = asep

    if left_d is not None and right_d is not None:
        if max(left_d, right_d) <= 1.5 * min(left_d, right_d):
            w_sep = 0.5 * (left_d + right_d)
        else:
            w_sep = min(left_d, right_d)
        source = "both_sides"
        estimated = True
    elif left_d is not None:
        w_sep = left_d
        source = "left_peak"
        estimated = True
    elif right_d is not None:
        w_sep = right_d
        source = "right_peak"
        estimated = True
    else:
        w_sep = float(fallback_vox)
        source = "fallback"
        estimated = False

    return {
        "w_sep_vox": float(w_sep),
        "estimated": estimated,
        "source": source,
        "seed_peak_vox": seed_peak_vox,
        "seed_peak_val": seed_peak_val,
        "bg_median": bg,
        "left_sep_vox": left_d,
        "right_sep_vox": right_d,
        "n_peaks": len(cand_peaks),
    }


def _passes_valley_barrier(
    prof: np.ndarray,
    d0_vox: float,
    step_d_vox: float,
    h0_vox: float,
    peak0_val: float,
    h1_vox: float,
    peak1_val: float,
    min_delta_vox: float,
    valley_frac: float,
) -> bool:
    """Return False if an air-gap valley lies between ``h0_vox`` and ``h1_vox``."""
    delta = abs(h1_vox - h0_vox)
    if delta <= min_delta_vox:
        return True
    i0 = _vox_to_idx(h0_vox, d0_vox, step_d_vox)
    i1 = _vox_to_idx(h1_vox, d0_vox, step_d_vox)
    lo_i, hi_i = (i0, i1) if i0 < i1 else (i1, i0)
    # Check midpoint AND interior minimum between h0 and h1
    mid_val = _interp_profile(prof, 0.5 * (lo_i + hi_i))
    pad = min(0.5, 0.25 * (hi_i - lo_i))
    n_samp = max(3, int(math.ceil((hi_i - lo_i) / 0.5)))
    min_interior = mid_val
    for s in range(n_samp + 1):
        f = lo_i + pad + max(0.0, (hi_i - lo_i - 2.0 * pad)) * (s / n_samp)
        v = _interp_profile(prof, f)
        if v < min_interior:
            min_interior = v
    ref_peak = min(float(peak0_val), float(peak1_val))
    return min_interior >= valley_frac * ref_peak


def _fit_local_plane(
    h: np.ndarray,
    st: np.ndarray,
    a: int,
    b: int,
    radius: int,
    reg: float = 0.8,
) -> Tuple[int, float]:
    """Regularized local plane fit returning ``(n_used, h_pred_at_ab)``."""
    H, W = h.shape
    y0, y1 = max(0, a - radius), min(H, a + radius + 1)
    x0, x1 = max(0, b - radius), min(W, b + radius + 1)
    sub_st = st[y0:y1, x0:x1]
    yy, xx = np.nonzero(sub_st == 2)
    n = int(yy.size)
    if n == 0:
        return 0, float("nan")
    p = (yy + y0 - a).astype(np.float64)
    r = (xx + x0 - b).astype(np.float64)
    k = h[yy + y0, xx + x0].astype(np.float64)
    if n < 3:
        return n, float(k.mean())
    my = p.mean()
    mx = r.mean()
    mh = k.mean()
    cyy = float(np.mean(p * p) - my * my + reg)
    cxx = float(np.mean(r * r) - mx * mx + reg)
    cxy = float(np.mean(p * r) - my * mx)
    cyh = float(np.mean(p * k) - my * mh)
    cxh = float(np.mean(r * k) - mx * mh)
    dt = cyy * cxx - cxy * cxy
    if abs(dt) < 1e-12:
        return n, float(mh)
    gy = (cyh * cxx - cxh * cxy) / dt
    gx = (cxh * cyy - cyh * cxy) / dt
    return n, float(mh - gy * my - gx * mx)


def fit_low_order_corridor(
    ref_points_zyx: np.ndarray,
    P0: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    u_coords_vox: np.ndarray,
    v_coords_vox: np.ndarray,
    deg: int = 2,
    max_radius_vox: Optional[float] = None,
) -> np.ndarray:
    """Fit a smooth low-order (linear or quadratic) tangent/cylindrical corridor.

    The returned ``(H, W)`` array is in signed depth voxels relative to ``P0``
    along ``w``. It is intentionally low-order (``deg <= 2``) so it captures
    only the macroscopic cylindrical wrap curvature and NEVER copies fine
    reference ripples or bridges torn voids.
    """
    assert deg in (1, 2), f"corridor degree must be 1 or 2, got {deg}"
    pts = np.asarray(ref_points_zyx, dtype=np.float64)
    rel = pts - np.asarray(P0, dtype=np.float64)
    uu = rel @ np.asarray(u, dtype=np.float64)
    vv = rel @ np.asarray(v, dtype=np.float64)
    dd = rel @ np.asarray(w, dtype=np.float64)

    if max_radius_vox is not None:
        keep = (np.abs(uu) <= max_radius_vox) & (np.abs(vv) <= max_radius_vox)
        uu, vv, dd = uu[keep], vv[keep], dd[keep]

    U, V = np.meshgrid(
        np.asarray(u_coords_vox, dtype=np.float64),
        np.asarray(v_coords_vox, dtype=np.float64),
        indexing="ij",
    )
    if len(dd) < (6 if deg == 2 else 3):
        return np.zeros_like(U, dtype=np.float64)

    scale = max(float(np.max(np.abs(u_coords_vox))), float(np.max(np.abs(v_coords_vox))), 1.0)
    un, vn = uu / scale, vv / scale
    Un, Vn = U / scale, V / scale

    def _design(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        cols = [np.ones_like(a), a, b]
        if deg == 2:
            cols.extend([a * a, a * b, b * b])
        return np.stack(cols, axis=-1)

    A = _design(un, vn)
    # Robust Huber-like IRLS (3 iterations) so stray reference points don't skew corridor
    wts = np.ones_like(dd)
    coef = np.zeros(A.shape[1], dtype=np.float64)
    for _ in range(3):
        sw = np.sqrt(wts)
        coef, *_ = np.linalg.lstsq(A * sw[:, None], dd * sw, rcond=None)
        res = np.abs(dd - A @ coef)
        mad = max(1.0, float(np.median(res)) * 1.4826)
        wts = np.minimum(1.0, (2.0 * mad) / np.maximum(res, 1e-6))

    Ag = _design(Un.ravel(), Vn.ravel())
    return (Ag @ coef).reshape(U.shape)


def _segment_jumps_and_keep_seed_cc(
    h_raw: np.ndarray,
    seed_yx: Tuple[int, int],
    jump_thr_vox: float,
    step_uv_vox: float,
    max_raw_slope: float,
) -> np.ndarray:
    """Pre-smooth jump segmentation: cut edges with ``|dh| > jump_thr_vox``,
    prune high-slope cells, and keep ONLY the connected component containing
    ``seed_yx``.
    """
    H, W = h_raw.shape
    ok = np.isfinite(h_raw)
    sy, sx = int(seed_yx[0]), int(seed_yx[1])
    if not ok[sy, sx]:
        return np.zeros((H, W), dtype=bool)

    # Build 4-connected graph using ONLY uncut edges (|dh| <= jump_thr_vox)
    rows = []
    cols = []
    # Vertical edges
    v_ok = ok[:-1, :] & ok[1:, :] & (np.abs(h_raw[1:, :] - h_raw[:-1, :]) <= jump_thr_vox)
    vy, vx = np.nonzero(v_ok)
    if vy.size:
        u_id = vy * W + vx
        v_id = (vy + 1) * W + vx
        rows.append(u_id)
        cols.append(v_id)
    # Horizontal edges
    h_ok = ok[:, :-1] & ok[:, 1:] & (np.abs(h_raw[:, 1:] - h_raw[:, :-1]) <= jump_thr_vox)
    hy, hx = np.nonzero(h_ok)
    if hy.size:
        u_id = hy * W + hx
        v_id = hy * W + (hx + 1)
        rows.append(u_id)
        cols.append(v_id)

    if not rows:
        out = np.zeros((H, W), dtype=bool)
        out[sy, sx] = True
        return out

    rr = np.concatenate(rows)
    cc = np.concatenate(cols)
    n_nodes = H * W
    g = coo_matrix(
        (np.ones(rr.size, dtype=np.int8), (rr, cc)), shape=(n_nodes, n_nodes)
    )
    _, labels = connected_components(g, directed=False, return_labels=True)
    seed_lbl = labels[sy * W + sx]
    seg_ok = (labels.reshape(H, W) == seed_lbl) & ok
    # Also prune isolated high-slope spikes inside the kept component
    raw_slope_ok = np.ones((H, W), dtype=bool)
    raw_gy = np.zeros((H, W), dtype=np.float64)
    raw_gx = np.zeros((H, W), dtype=np.float64)
    both_y = seg_ok[:-1, :] & seg_ok[1:, :]
    raw_gy[1:, :][both_y] = (h_raw[1:, :][both_y] - h_raw[:-1, :][both_y]) / step_uv_vox
    both_x = seg_ok[:, :-1] & seg_ok[:, 1:]
    raw_gx[:, 1:][both_x] = (h_raw[:, 1:][both_x] - h_raw[:, :-1][both_x]) / step_uv_vox
    raw_slope_ok = np.hypot(raw_gy, raw_gx) <= max_raw_slope
    raw_slope_ok[sy, sx] = True
    seg_ok &= raw_slope_ok

    # Re-keep strictly the seed's connected component
    lbl2, _ = label(seg_ok)
    if lbl2[sy, sx] == 0:
        return np.zeros((H, W), dtype=bool)
    return lbl2 == lbl2[sy, sx]


def trace_wrap_clamped(
    slab: np.ndarray,
    d_vox: np.ndarray,
    seed_yx: Tuple[int, int],
    seed_h_vox: float = 0.0,
    corridor_h: Optional[np.ndarray] = None,
    w_sep_vox: Optional[float] = None,
    cfg: Optional[TraceConfig] = None,
) -> Dict[str, Any]:
    """Run deterministic wrap-clamped height-field tracing on ``slab (H, W, D)``.

    Parameters
    ----------
    slab:
        3D intensity/surface-prediction volume with shape ``(H, W, D)``.
    d_vox:
        1D evenly spaced array of signed normal coordinates (voxels) of length ``D``.
    seed_yx:
        ``(row, col)`` index of seed ``P0`` inside ``slab``.
    seed_h_vox:
        Initial expected depth (voxels) at ``P0``. Snapped locally within
        ``±cfg.seed_search_vox`` (never allowed to jump to another wrap).
    corridor_h:
        Optional ``(H, W)`` smooth low-order wrap corridor surface (voxels).
        Used ONLY as a loose ``±0.45 * W_sep`` bound — never copied or filled.
    w_sep_vox:
        Optional override for local wrap spacing ``W_sep``. Estimated
        automatically from ``slab`` around ``seed_yx`` when ``None``.
    cfg:
        Optional :class:`TraceConfig`.
    """
    cfg = cfg or TraceConfig()
    slab_f = np.asarray(slab, dtype=np.float64)
    H, W, D = slab_f.shape
    d_arr = np.asarray(d_vox, dtype=np.float64)
    if d_arr.shape[0] != D:
        raise ValueError(f"d_vox length {d_arr.shape[0]} != slab depth {D}")
    d0 = float(d_arr[0])
    step_d = float(d_arr[1] - d_arr[0]) if D > 1 else 1.0
    sy, sx = int(seed_yx[0]), int(seed_yx[1])

    if corridor_h is not None:
        corr = np.asarray(corridor_h, dtype=np.float64)
        if corr.shape != (H, W):
            raise ValueError(f"corridor_h shape {corr.shape} != ({H}, {W})")
    else:
        corr = None

    # Snap seed height strictly within ±seed_search_vox
    seed_prof = _local_profile_patch(slab_f, sy, sx, radius=1)
    ok0, h0, q0, p0 = _sample_clamped_peak(
        seed_prof,
        d0,
        step_d,
        seed_h_vox - cfg.seed_search_vox,
        seed_h_vox + cfg.seed_search_vox,
        seed_h_vox,
        thr=min(cfg.thr, float(np.max(seed_prof)) * 0.5),
        tol_vox=cfg.seed_search_vox,
        half_win=cfg.profile_half_win,
    )
    if not ok0:
        # Still anchor at argmax inside ±seed_search_vox if signal exists
        lo_i = max(0, int(math.floor(_vox_to_idx(seed_h_vox - cfg.seed_search_vox, d0, step_d))))
        hi_i = min(D - 1, int(math.ceil(_vox_to_idx(seed_h_vox + cfg.seed_search_vox, d0, step_d))))
        pk_i = lo_i + int(np.argmax(seed_prof[lo_i : hi_i + 1]))
        h0 = float(d_arr[pk_i])
        q0 = float(seed_prof[pk_i])
        p0 = q0

    # Constraint 1a: Estimate local wrap spacing W_sep
    if w_sep_vox is None:
        w_info = estimate_wrap_spacing(
            slab_f,
            d_arr,
            (sy, sx),
            h0,
            min_sep_vox=cfg.w_sep_min_vox,
            max_sep_vox=cfg.w_sep_max_vox,
            fallback_vox=cfg.w_sep_fallback_vox,
        )
        w_sep = float(w_info["w_sep_vox"])
    else:
        w_sep = float(w_sep_vox)
        w_info = {"w_sep_vox": w_sep, "estimated": False, "source": "override"}

    max_step = min(cfg.step_wsep_frac * w_sep, cfg.max_step_vox)
    corridor_half = cfg.corridor_wsep_frac * w_sep
    jump_thr = min(cfg.jump_wsep_frac * w_sep, cfg.jump_max_vox)

    # State arrays
    h_raw = np.full((H, W), np.nan, dtype=np.float64)
    qv = np.zeros((H, W), dtype=np.float64)
    pv = np.zeros((H, W), dtype=np.float64)
    st = np.zeros((H, W), dtype=np.int8)  # 0=unvisited, 2=accepted
    tries = np.zeros((H, W), dtype=np.int8)
    best_pushed = np.full((H, W), -1.0, dtype=np.float64)

    h_raw[sy, sx] = h0
    qv[sy, sx] = q0
    pv[sy, sx] = p0
    st[sy, sx] = 2

    stats = {
        "rejected_thr_or_tol": 0,
        "rejected_corridor_empty": 0,
        "rejected_valley": 0,
        "rejected_jump_vs_parent": 0,
        "expanded_cells": 1,
    }

    # Constraint 3: Best-first priority-queue (max-confidence min-heap)
    # Entry: (-priority, cell_id, a, b, pa, pb)
    heap: list[Tuple[float, int, int, int, int, int]] = []
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        ny, nx = sy + dy, sx + dx
        if 0 <= ny < H and 0 <= nx < W:
            cid = ny * W + nx
            best_pushed[ny, nx] = q0
            heapq.heappush(heap, (-q0, cid, ny, nx, sy, sx))

    while heap:
        _, _, a, b, pa, pb = heapq.heappop(heap)
        if st[a, b] == 2 or tries[a, b] >= cfg.max_tries:
            continue
        tries[a, b] += 1

        n_used, h_pred = _fit_local_plane(h_raw, st, a, b, cfg.fit_radius, reg=cfg.plane_reg)
        if n_used == 0 or not math.isfinite(h_pred):
            continue

        # Constraint 1b: Dual-anchor clamp (local step clamp + smooth corridor clamp)
        lo_vox = h_pred - max_step
        hi_vox = h_pred + max_step
        if corr is not None:
            c_val = float(corr[a, b])
            if not math.isfinite(c_val):
                stats["rejected_corridor_empty"] += 1
                continue
            lo_vox = max(lo_vox, c_val - corridor_half)
            hi_vox = min(hi_vox, c_val + corridor_half)
            if hi_vox < lo_vox:
                stats["rejected_corridor_empty"] += 1
                continue

        # Keep inside slab depth bounds
        lo_vox = max(lo_vox, float(d_arr[0]))
        hi_vox = min(hi_vox, float(d_arr[-1]))
        if hi_vox < lo_vox:
            stats["rejected_corridor_empty"] += 1
            continue

        prof = _local_profile_patch(slab_f, a, b, radius=1)
        ok, h_cand, q_cand, p_cand = _sample_clamped_peak(
            prof,
            d0,
            step_d,
            lo_vox,
            hi_vox,
            min(max(h_pred, lo_vox), hi_vox),
            thr=cfg.thr,
            tol_vox=cfg.tol_vox,
            half_win=cfg.profile_half_win,
        )
        if not ok:
            stats["rejected_thr_or_tol"] += 1
            continue

        # Also check direct step jump against parent anchor (and best accepted 4-neighbor)
        best_nb_q = -1.0
        anchor_h = float(h_raw[pa, pb])
        anchor_p = float(pv[pa, pb])
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            ny, nx = a + dy, b + dx
            if 0 <= ny < H and 0 <= nx < W and st[ny, nx] == 2:
                if qv[ny, nx] > best_nb_q:
                    best_nb_q = float(qv[ny, nx])
                    anchor_h = float(h_raw[ny, nx])
                    anchor_p = float(pv[ny, nx])

        if abs(h_cand - anchor_h) > max_step + 1e-6:
            stats["rejected_jump_vs_parent"] += 1
            continue

        # Constraint 2: Inter-wrap air-gap valley barrier
        if not _passes_valley_barrier(
            prof,
            d0,
            step_d,
            anchor_h,
            anchor_p,
            h_cand,
            p_cand,
            min_delta_vox=cfg.valley_min_delta_vox,
            valley_frac=cfg.valley_frac,
        ):
            stats["rejected_valley"] += 1
            continue

        h_raw[a, b] = h_cand
        qv[a, b] = q_cand
        pv[a, b] = p_cand
        st[a, b] = 2
        stats["expanded_cells"] += 1

        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            ny, nx = a + dy, b + dx
            if 0 <= ny < H and 0 <= nx < W and st[ny, nx] != 2 and tries[ny, nx] < cfg.max_tries:
                if q_cand > best_pushed[ny, nx] + 1e-6:
                    best_pushed[ny, nx] = q_cand
                    heapq.heappush(heap, (-q_cand, ny * W + nx, ny, nx, a, b))

    # Constraint 4: Pre-smooth jump segmentation + honest torn-void masking
    seg_ok = _segment_jumps_and_keep_seed_cc(
        h_raw,
        (sy, sx),
        jump_thr_vox=jump_thr,
        step_uv_vox=cfg.step_uv_vox,
        max_raw_slope=cfg.max_raw_slope,
    )
    h_seg = np.where(seg_ok, h_raw, np.nan)

    # Normalized Gaussian smoothing strictly over segmented valid support
    # NEVER bleed mask outward across torn voids!
    f = np.where(seg_ok, h_raw, 0.0)
    wt = gaussian_filter(seg_ok.astype(np.float64), cfg.smooth_sigma)
    hs = gaussian_filter(f, cfg.smooth_sigma) / np.maximum(wt, 1e-6)
    mask = seg_ok & (wt > cfg.min_smooth_weight)
    if np.any(mask):
        gy, gx = np.gradient(hs)
        gy /= cfg.step_uv_vox
        gx /= cfg.step_uv_vox
        mask &= np.hypot(gy, gx) < cfg.max_slope
        # Re-keep connected component containing seed
        lbl, _ = label(mask)
        if lbl[sy, sx] > 0:
            mask = lbl == lbl[sy, sx]
        else:
            mask[:] = False
    else:
        gy = np.zeros((H, W), dtype=np.float64)
        gx = np.zeros((H, W), dtype=np.float64)

    H_out = np.where(mask, hs, np.nan)
    return {
        "H": H_out,
        "H_raw": h_raw,
        "H_seg": h_seg,
        "M": mask,
        "M_raw": np.isfinite(h_raw),
        "M_seg": seg_ok,
        "Q": qv,
        "Gy": np.where(mask, gy, np.nan),
        "Gx": np.where(mask, gx, np.nan),
        "w_sep_vox": w_sep,
        "w_sep_info": w_info,
        "max_step_vox": max_step,
        "corridor_half_vox": corridor_half,
        "jump_thr_vox": jump_thr,
        "stats": stats,
        "cover": float(mask.mean()),
        "conf": float(qv[mask].mean()) if np.any(mask) else 0.0,
    }


def grow_fifo_baseline(
    slab: np.ndarray,
    d_vox: np.ndarray,
    seed_yx: Tuple[int, int],
    seed_h_vox: float = 0.0,
    thr: float = 70.0,
    fit_radius: int = 3,
    tol_vox: float = 1.6,
    step_uv_vox: float = 4.0,
    search_half_vox: float = 16.0,
    max_tries: int = 4,
    smooth_sigma: float = 1.5,
) -> Dict[str, Any]:
    """Plain FIFO BFS follower (no wrap clamp, no corridor, no valley barrier).

    Provided strictly as a matched baseline for falsification tests comparing
    plain FIFO growth against :func:`trace_wrap_clamped`.
    """
    from collections import deque

    slab_f = np.asarray(slab, dtype=np.float64)
    H, W, D = slab_f.shape
    d_arr = np.asarray(d_vox, dtype=np.float64)
    d0 = float(d_arr[0])
    step_d = float(d_arr[1] - d_arr[0]) if D > 1 else 1.0
    sy, sx = int(seed_yx[0]), int(seed_yx[1])

    h = np.full((H, W), np.nan, dtype=np.float64)
    qv = np.zeros((H, W), dtype=np.float64)
    st = np.zeros((H, W), dtype=np.int8)
    tries = np.zeros((H, W), dtype=np.int8)

    h[sy, sx] = float(seed_h_vox)
    qv[sy, sx] = 255.0
    st[sy, sx] = 2

    Q: deque[Tuple[int, int]] = deque()
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        ny, nx = sy + dy, sx + dx
        if 0 <= ny < H and 0 <= nx < W:
            st[ny, nx] = 1
            Q.append((ny, nx))

    while Q:
        a, b = Q.popleft()
        n_used, pr = _fit_local_plane(h, st, a, b, fit_radius, reg=0.8)
        if n_used == 0:
            st[a, b] = 0
            continue
        prof = _local_profile_patch(slab_f, a, b, radius=1)
        # Unclamped FIFO search: if direct window misses at a tear edge, takes strongest peak nearby
        lo_idx = max(0, int(math.floor(_vox_to_idx(pr - search_half_vox, d0, step_d))))
        hi_idx = min(D - 1, int(math.ceil(_vox_to_idx(pr + search_half_vox, d0, step_d))))
        pk_i = lo_idx + int(np.argmax(prof[lo_idx : hi_idx + 1]))
        top = float(prof[pk_i])
        pk_vox = float(d_arr[pk_i])
        if top >= thr:
            h[a, b] = pk_vox
            qv[a, b] = top
            st[a, b] = 2
            for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                ny, nx = a + dy, b + dx
                if 0 <= ny < H and 0 <= nx < W and st[ny, nx] == 0 and tries[ny, nx] < max_tries:
                    st[ny, nx] = 1
                    tries[ny, nx] += 1
                    Q.append((ny, nx))
        else:
            st[a, b] = 0

    ok = np.isfinite(h)
    lbl, _ = label(ok)
    ok = (lbl == lbl[sy, sx]) if ok[sy, sx] else ok
    f = np.where(ok, h, 0.0)
    wt = gaussian_filter(ok.astype(np.float64), smooth_sigma)
    hs = gaussian_filter(f, smooth_sigma) / np.maximum(wt, 1e-6)
    mask = wt > 0.45
    return {
        "H": np.where(mask, hs, np.nan),
        "H_raw": h,
        "M": mask,
        "Q": qv,
        "cover": float(mask.mean()),
    }


def evaluate_against_reference(
    S: np.ndarray,
    M: np.ndarray,
    ref_points_zyx: np.ndarray,
    u_ref: np.ndarray,
    v_ref: np.ndarray,
    P0: np.ndarray,
    um: float,
    step_uv_vox: float = 4.0,
    box_mm: Optional[Sequence[float]] = None,
    dip: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute unmodified upstream ``freshcut.py`` registration metrics.

    Metrics match ``/tmp/r1r5_meta/cuts/freshcut.py`` line 33:
    ``cm2_in_box``, ``over_old_sheet``, ``within_4``, ``within_8``,
    ``other_layer``, ``med_dd``, ``p90_dd``, ``along_layers``, ``angle_to_old``.
    """
    S = np.asarray(S, dtype=np.float64)
    M = np.asarray(M, dtype=bool)
    Q = np.asarray(ref_points_zyx, dtype=np.float64)
    u = np.asarray(u_ref, dtype=np.float64)
    v = np.asarray(v_ref, dtype=np.float64)
    P0 = np.asarray(P0, dtype=np.float64)
    mm_vox = 1000.0 / float(um)

    if box_mm is not None:
        a = (S - P0) @ u * um / 1000.0
        b = (S - P0) @ v * um / 1000.0
        B = list(box_mm)
        inb = (a >= -B[0]) & (a <= B[1]) & (b >= -B[2]) & (b <= B[3])
        box_cm2 = round((B[0] + B[1]) * (B[2] + B[3]) / 100.0, 3)
    else:
        inb = np.ones(M.shape, dtype=bool)
        box_cm2 = None

    q = M & inb
    cm_per_px = (step_uv_vox * um * 1e-4) ** 2
    cm2_in_box = float(q.sum()) * cm_per_px
    papyrus_everywhere_cm2 = float(M.sum()) * cm_per_px

    if not np.any(q) or len(Q) == 0:
        return {
            "valid_px": int(q.sum()),
            "cm2_in_box": round(cm2_in_box, 3),
            "box_cm2": box_cm2,
            "papyrus_everywhere_cm2": round(papyrus_everywhere_cm2, 3),
            "over_old_sheet": 0.0,
            "within_4": 0.0,
            "within_8": 0.0,
            "other_layer": 0.0,
            "med_dd": float("nan"),
            "p90_dd": float("nan"),
            "along_layers": 0.0 if dip is not None else None,
            "angle_to_old": None,
        }

    # Surface normal from finite differences on S
    S_fill = np.where(np.isfinite(S), S, 0.0)
    N = np.cross(np.gradient(S_fill, axis=0), np.gradient(S_fill, axis=1))
    nrm = np.linalg.norm(N, axis=-1, keepdims=True)
    N = N / np.maximum(nrm, 1e-9)

    T = cKDTree(Q)
    pts_q = S[q]
    n_q = N[q]
    dd, ii = T.query(pts_q, distance_upper_bound=200.0)
    fin = np.isfinite(dd)
    h = np.full(len(dd), np.nan, dtype=np.float64)
    h[fin] = ((pts_q[fin] - Q[ii[fin]]) * n_q[fin]).sum(-1)
    lat = np.sqrt(np.maximum(dd ** 2 - h ** 2, 0.0))
    hit = fin & (lat < 9.0)
    ah = np.abs(h[hit])

    # Local 1 mm angle comparison
    r = max(2, int(round(mm_vox / max(step_uv_vox, 1e-6))))
    H, W = M.shape
    angles = []
    for y in range(r, H - r, r):
        for x in range(r, W - r, r):
            sub_m = q[y - r // 2 : y + r // 2, x - r // 2 : x + r // 2]
            k = S[y - r // 2 : y + r // 2, x - r // 2 : x + r // 2][sub_m]
            if len(k) < 0.8 * (r // 2 * 2) ** 2:
                continue
            nb_idx = T.query_ball_point(k.mean(0), 0.6 * mm_vox)
            if len(nb_idx) < 20:
                continue
            m = Q[nb_idx]
            n1 = np.linalg.eigh(np.cov((k - k.mean(0)).T))[1][:, 0]
            n2 = np.linalg.eigh(np.cov((m - m.mean(0)).T))[1][:, 0]
            angles.append(math.degrees(math.acos(min(1.0, abs(float(n1 @ n2))))))

    # Normal distance metrics: upstream `ah` over hit points
    med_dd = float(np.median(ah)) if len(ah) else float("nan")
    p90_dd = float(np.percentile(ah, 90)) if len(ah) else float("nan")
    along = round(float((dip[q] <= 10.0).mean()), 3) if dip is not None else None

    return {
        "valid_px": int(q.sum()),
        "cm2_in_box": round(cm2_in_box, 3),
        "box_cm2": box_cm2,
        "papyrus_everywhere_cm2": round(papyrus_everywhere_cm2, 3),
        "over_old_sheet": round(float(hit.mean()), 3) if len(hit) else 0.0,
        "within_4": round(float((ah <= 4.0).mean()), 3) if len(ah) else 0.0,
        "within_8": round(float((ah <= 8.0).mean()), 3) if len(ah) else 0.0,
        "other_layer": round(float((ah > 8.0).mean()), 3) if len(ah) else 0.0,
        "med_dd": round(med_dd, 3) if math.isfinite(med_dd) else float("nan"),
        "p90_dd": round(p90_dd, 3) if math.isfinite(p90_dd) else float("nan"),
        "along_layers": along,
        "angle_to_old": [round(float(x), 2) for x in np.percentile(angles, [25, 50, 75])]
        if angles
        else None,
    }
