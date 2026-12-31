"""Synthetic unit tests for vesuvius_core.fields."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import vesuvius_core
from vesuvius_core import fields
from vesuvius_core.fields import (
    coherence,
    edge_classifier_fused,
    fault,
    polar,
    pwd,
    unwrap,
)


# ---------------------------------------------------------------------------
# Package export & hygiene checks
# ---------------------------------------------------------------------------


def test_vesuvius_core_reexports_fields():
    assert hasattr(vesuvius_core, "fields")
    assert "fields" in vesuvius_core.__all__
    for existing in ("fast_search", "fleet", "lzma_mt", "prefetch", "scans", "surfaces", "tps"):
        assert existing in vesuvius_core.__all__
    for sym in (
        "unwrap_branch_cut",
        "residue_charges",
        "branch_cuts",
        "winding_index",
        "slope_field",
        "to_polar",
        "from_polar",
        "band_normal_axes",
        "band_aligned_gather",
        "coherence_maps",
        "fault_likelihood",
        "ridge_thin",
        "estimate_throw",
        "semblance_likelihood",
        "band_restricted_angles",
        "parabolic_valley_refinement_fused",
        "parabolic_valley_refinement",
        "intensity_valley_edges",
        "intensity_valley_edges_depth_weighted",
    ):
        assert hasattr(fields, sym)
        assert sym in fields.__all__


# ---------------------------------------------------------------------------
# unwrap.py
# ---------------------------------------------------------------------------


def test_wrap_boundary_and_periodicity():
    vals = np.array([-3.0 * np.pi, -np.pi, -0.5 * np.pi, 0.0, np.pi, 3.0 * np.pi])
    wrapped = unwrap.wrap(vals)
    assert np.all(wrapped > -np.pi)
    assert np.all(wrapped <= np.pi)
    np.testing.assert_allclose(wrapped[1], np.pi)
    np.testing.assert_allclose(wrapped[4], np.pi)
    np.testing.assert_allclose(wrapped[0], np.pi)


def test_unwrap_smooth_ramp_and_winding_index():
    r = np.linspace(0.0, 6.0 * np.pi, 24)[:, None]
    c = np.linspace(0.0, 2.0 * np.pi, 20)[None, :]
    true_phi = r + 0.5 * c
    wrapped = unwrap.wrap(true_phi)

    charges = unwrap.residue_charges(wrapped)
    assert charges.shape == (23, 19)
    assert np.all(charges == 0)

    recovered = unwrap.unwrap_branch_cut(wrapped)
    offset = recovered[0, 0] - true_phi[0, 0]
    np.testing.assert_allclose(recovered - offset, true_phi, atol=1e-10)

    turns = unwrap.winding_index(recovered)
    assert turns.dtype == np.int64
    assert turns[-1, 0] - turns[0, 0] == 3


def test_residue_dipole_cost_biased_branch_cuts_and_border_tying():
    # Vortex-antivortex dipole in 2D wrapped phase
    yy, xx = np.mgrid[0:24, 0:24].astype(np.float64)
    vortex_pos = np.arctan2(yy - 8.5, xx - 8.5)
    vortex_neg = -np.arctan2(yy - 8.5, xx - 15.5)
    dipole_phase = unwrap.wrap(vortex_pos + vortex_neg)

    charges = unwrap.residue_charges(dipole_phase)
    assert int(np.sum(charges > 0)) == 1
    assert int(np.sum(charges < 0)) == 1
    assert int(np.sum(charges)) == 0

    cuts = unwrap.branch_cuts(charges)
    assert cuts.shape == charges.shape
    assert cuts[8, 8] and cuts[8, 15]

    phi = unwrap.unwrap_branch_cut(dipole_phase)
    # Seed (0, 0) reaches the exterior domain consistently without discontinuities
    assert np.isfinite(phi[0, 0])
    assert np.isfinite(phi[23, 23])

    # Equal-distance tie breaking & cost bias
    manual_charges = np.zeros((10, 10), dtype=np.int64)
    manual_charges[5, 5] = 1
    manual_charges[2, 5] = -1  # distance 3
    manual_charges[8, 5] = -1  # distance 3 (unmatched leftover ties to border)
    cost = np.zeros((10, 10), dtype=np.float64)
    cost[2:6, 5] = 10.0  # penalize upward cut so downward partner (8, 5) wins
    biased_cuts = unwrap.branch_cuts(manual_charges, cost=cost)
    assert biased_cuts[7, 5]
    # Unmatched negative at (2, 5) ties to top border (0, 5)
    assert biased_cuts[0, 5]

    # Single unbalanced positive vortex ties to nearest border
    single_vortex = np.arctan2(yy - 3.5, xx - 12.5)
    sv_charges = unwrap.residue_charges(single_vortex)
    assert int(np.sum(sv_charges)) == 1
    sv_cuts = unwrap.branch_cuts(sv_charges)
    assert sv_cuts[0, 12]

    # More positives than negatives (triggers break when neg_available exhausted)
    pos_heavy = np.zeros((8, 8), dtype=np.int64)
    pos_heavy[2, 3] = 2
    pos_heavy[6, 5] = -1
    ph_cuts = unwrap.branch_cuts(pos_heavy)
    assert ph_cuts.any()


def test_unwrap_isolated_region_stays_nan_and_validation_errors():
    # Construct a phase field whose residues form a cut isolating a corner
    charges = np.zeros((6, 6), dtype=np.int64)
    charges[0, 2] = 1
    charges[2, 2] = -1
    charges[2, 0] = 1
    # Verify validation checks
    with pytest.raises(ValueError, match="2-D"):
        unwrap.residue_charges(np.zeros((4, 4, 4)))
    with pytest.raises(ValueError, match="2-D"):
        unwrap.branch_cuts(np.zeros(5))
    with pytest.raises(ValueError, match="cost shape"):
        unwrap.branch_cuts(charges, cost=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="non-empty 2-D"):
        unwrap.unwrap_branch_cut(np.zeros((0, 4)))
    with pytest.raises(ValueError, match="non-empty 2-D"):
        unwrap.unwrap_branch_cut(np.zeros(4))

    # Closed ring of phase discontinuity isolating bottom-right from (0, 0):
    # Use high-cost interior & zero-cost cut barrier across full width
    phase = np.zeros((8, 8), dtype=np.float64)
    # Place opposite charges at (3, 0) and (3, 6) so cut spans row 3 from col 0..6 (all Hc, Wc)
    yy, xx = np.mgrid[0:8, 0:8].astype(np.float64)
    barrier_phase = unwrap.wrap(np.arctan2(yy - 3.5, xx - 0.5) - np.arctan2(yy - 3.5, xx - 6.5))
    phi = unwrap.unwrap_branch_cut(barrier_phase)
    assert np.all(np.isnan(phi[4:, :]))
    assert np.all(np.isfinite(phi[:3, :]))


# ---------------------------------------------------------------------------
# pwd.py
# ---------------------------------------------------------------------------


def test_pwd_slope_field_recovers_tilted_plane_wave_and_bounds():
    r_n, t_n = 48, 64
    r = np.arange(r_n, dtype=np.float64)[:, None]
    t = np.arange(t_n, dtype=np.float64)[None, :]
    # Periodic in t: 2 cycles around T=64 with radial wavelength 16 -> slope = (2/64)/(1/16) = 0.5
    true_slope = 0.5
    wave = np.sin(2.0 * np.pi * (r / 16.0 - (2.0 * t) / t_n))

    sigma = pwd.slope_field(wave, radius_smooth=2.0, angle_smooth=2.0, n_iter=10, slope_bound=2.0)
    assert sigma.shape == (r_n, t_n)
    assert np.all(np.isfinite(sigma))
    assert np.all(np.abs(sigma) <= 2.0)
    interior = sigma[8:-8, :]
    np.testing.assert_allclose(np.median(interior), true_slope, atol=0.05)

    # Constant field yields zero slope without division-by-zero
    flat_sigma = pwd.slope_field(np.ones((16, 16)), n_iter=2, slope_bound=1.5)
    np.testing.assert_allclose(flat_sigma, 0.0, atol=1e-12)

    with pytest.raises(ValueError, match="2-D"):
        pwd.slope_field(np.zeros((4, 4, 4)))
    with pytest.raises(ValueError, match="n_iter"):
        pwd.slope_field(np.zeros((8, 8)), n_iter=-1)
    with pytest.raises(ValueError, match="slope_bound"):
        pwd.slope_field(np.zeros((8, 8)), slope_bound=-0.1)


# ---------------------------------------------------------------------------
# polar.py
# ---------------------------------------------------------------------------


def test_polar_roundtrip_and_fill_outside_radius():
    h, w = 65, 65
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cy, cx = 32.0, 32.0
    rr = np.hypot(yy - cy, xx - cx)
    img = np.cos(2.0 * np.pi * rr / 16.0)

    p = polar.to_polar(img)
    assert p.ndim == 2
    assert p.shape[0] == 33

    rec = polar.from_polar(p, img.shape, fill=-999.0)
    assert rec.shape == img.shape
    inside = rr <= 31.0
    outside = rr > 32.01
    assert np.all(rec[outside] == -999.0)
    np.testing.assert_allclose(rec[inside], img[inside], atol=0.05)

    # Explicit parameters and r_max == 0 edge case
    p_zero = polar.to_polar(img, center=(10.0, 10.0), n_r=1, n_theta=8, r_max=0.0)
    rec_zero = polar.from_polar(p_zero, (21, 21), center=(10.0, 10.0), r_max=0.0, fill=np.nan)
    assert np.isfinite(rec_zero[10, 10])
    assert np.isnan(rec_zero[0, 0])

    with pytest.raises(ValueError, match="2-D"):
        polar.to_polar(np.zeros((4, 4, 4)))
    with pytest.raises(ValueError, match="2-D"):
        polar.from_polar(np.zeros(4), (4, 4))


def test_band_normal_axes_2d_3d_and_band_aligned_gather():
    # 3-D volume layered along axis 0 (z)
    zz, yy, xx = np.mgrid[0:24, 0:24, 0:24].astype(np.float64)
    vol3 = np.sin(2.0 * np.pi * zz / 6.0)
    normal, t1, t2 = polar.band_normal_axes(vol3)
    assert t2 is not None
    assert abs(abs(normal[0]) - 1.0) < 1e-3
    np.testing.assert_allclose(np.dot(normal, t1), 0.0, atol=1e-10)
    np.testing.assert_allclose(np.dot(normal, t2), 0.0, atol=1e-10)
    np.testing.assert_allclose(np.dot(t1, t2), 0.0, atol=1e-10)
    np.testing.assert_allclose(np.linalg.det(np.column_stack([normal, t1, t2])), 1.0, atol=1e-6)

    gathered = polar.band_aligned_gather(vol3)
    assert gathered.ndim == 3
    # Variation should concentrate along axis 0 (across-band) rather than axis 1 or 2
    assert float(np.std(gathered, axis=0).mean()) > 10.0 * float(np.std(gathered, axis=1).mean())

    gathered_custom = polar.band_aligned_gather(vol3, n_across=10, n_along=8, n_slices=6)
    assert gathered_custom.shape == (10, 8, 6)

    # 2-D image layered along axis 1
    img2 = np.sin(2.0 * np.pi * xx[0] / 5.0)
    n2, t2_1, t2_2 = polar.band_normal_axes(img2)
    assert t2_2 is None
    assert abs(abs(n2[1]) - 1.0) < 1e-3
    np.testing.assert_allclose(np.dot(n2, t2_1), 0.0, atol=1e-10)

    with pytest.raises(ValueError, match="2-D or 3-D"):
        polar.band_normal_axes(np.zeros(8))
    with pytest.raises(ValueError, match="3-D"):
        polar.band_aligned_gather(img2)


# ---------------------------------------------------------------------------
# coherence.py
# ---------------------------------------------------------------------------


def test_coherence_maps_amplitude_invariance_and_defect_detection():
    r = np.arange(32, dtype=np.float64)[:, None]
    clean = np.broadcast_to(np.sin(2.0 * np.pi * r / 8.0), (32, 40)).copy()

    maps1 = coherence.coherence_maps(clean, j_traces=5, k_samples=9)
    maps_scaled = coherence.coherence_maps(7.5 * clean, j_traces=5, k_samples=9)

    # Perfect lateral consistency -> C3 ratio == 1.0 everywhere
    np.testing.assert_allclose(maps1["ratio"], 1.0, atol=1e-9)
    # Amplitude invariance of C3 ratio vs quadratic scaling of lam_max
    np.testing.assert_allclose(maps1["ratio"], maps_scaled["ratio"], atol=1e-9)
    np.testing.assert_allclose(maps_scaled["lam_max"], (7.5**2) * maps1["lam_max"], rtol=1e-9)
    np.testing.assert_allclose(maps1["raw"], np.abs(clean))

    # Introduce a quarter-cycle (orthogonal) radial shift along trace columns 20..39
    torn = clean.copy()
    torn[:, 20:] = np.cos(2.0 * np.pi * r / 8.0)
    torn_maps = coherence.coherence_maps(torn, j_traces=5, k_samples=9)
    # Coherence drops sharply at the seam (column 20) compared to interior (column 10)
    assert float(torn_maps["ratio"][16, 20]) < 0.7
    assert float(torn_maps["ratio"][16, 10]) > 0.99

    with pytest.raises(ValueError, match="2-D"):
        coherence.coherence_maps(np.zeros((4, 4, 4)))
    with pytest.raises(ValueError, match="positive"):
        coherence.coherence_maps(clean, j_traces=0, k_samples=5)


# ---------------------------------------------------------------------------
# fault.py
# ---------------------------------------------------------------------------


def test_fault_likelihood_semblance_ridge_thin_and_throw_estimation():
    # Layered horizontal bands (varying along row i) with a vertical fault centered on col 24.
    # Strike angle a = pi / 2 -> u = (1, 0), v = (0, -1).
    h, w = 49, 49
    rows = np.arange(h, dtype=np.float64)[:, None]
    true_shift = 3
    left = np.sin(2.0 * np.pi * rows / 12.0) + 0.3 * np.cos(2.0 * np.pi * rows / 6.0)
    right = np.sin(2.0 * np.pi * (rows - true_shift) / 12.0) + 0.3 * np.cos(
        2.0 * np.pi * (rows - true_shift) / 6.0
    )
    mid = 0.5 * (left + right)
    img = np.hstack([np.broadcast_to(left, (h, 24)), mid, np.broadcast_to(right, (h, 24))])

    # Band-restricted angles should cluster near +-pi/2 (fault crossing horizontal bands)
    restricted = fault.band_restricted_angles(img)
    assert restricted.shape == (1,)
    assert abs(abs(restricted[0]) - 0.5 * np.pi) < 0.15

    fan = fault.band_restricted_angles(img, spread=0.2, n=5)
    assert fan.shape == (5,)

    # Semblance likelihood restricted to band-crossing angles localizes the vertical seam
    s_like, s_strike = fault.semblance_likelihood(
        img, angles=[0.5 * np.pi], gather=5, window=7, spacing=1.0
    )
    assert s_like.shape == (h, w)
    seam_col = int(np.argmax(s_like[24, :]))
    assert abs(seam_col - 24) <= 1
    assert float(s_like[24, 10]) < 1e-6

    # Default angles branch on semblance_likelihood and fault_likelihood
    s_def, _ = fault.semblance_likelihood(np.ones((12, 12)), gather=3, window=3)
    np.testing.assert_allclose(s_def, 0.0, atol=1e-9)

    f_like_def, _ = fault.fault_likelihood(np.ones((12, 12)), window=3)
    np.testing.assert_allclose(f_like_def, 0.0, atol=1e-6)

    f_like, f_strike = fault.fault_likelihood(img, angles=[0.5 * np.pi], window=3)
    ridge = fault.ridge_thin(f_like, f_strike, threshold=0.05)
    assert ridge.dtype == bool
    assert ridge[:, 24].any()
    assert not ridge[:, :22].any() and not ridge[:, 27:].any()

    throw = fault.estimate_throw(
        img,
        ridge,
        np.full_like(img, 0.5 * np.pi),
        max_throw=6,
        gather=7,
        smooth_along_fault=1.5,
    )
    assert np.all(throw[~ridge] == 0.0)
    ridge_throws = throw[ridge]
    np.testing.assert_allclose(np.median(ridge_throws), float(true_shift), atol=0.6)

    with pytest.raises(ValueError, match="2-D"):
        fault.fault_likelihood(np.zeros((3, 3, 3)))
    with pytest.raises(ValueError, match="matching 2-D"):
        fault.ridge_thin(np.zeros((4, 4)), np.zeros((4, 5)))
    with pytest.raises(ValueError, match="matching 2-D"):
        fault.estimate_throw(np.zeros((4, 4)), np.zeros((4, 4), dtype=bool), np.zeros((4, 5)))
    with pytest.raises(ValueError, match="2-D"):
        fault.semblance_likelihood(np.zeros(5))
    with pytest.raises(ValueError, match="2-D"):
        fault.band_restricted_angles(np.zeros(5))


# ---------------------------------------------------------------------------
# edge_classifier_fused.py
# ---------------------------------------------------------------------------


def test_parabolic_valley_refinement_fused_accuracy_and_agreement():
    # 1-D parabola (x - 2.3)^2 sampled at x = 0..5 -> discrete min at i = 2, true offset = +0.3
    x = np.arange(6, dtype=np.float64)
    v1d = (x - 2.3) ** 2
    hc, off, dep = edge_classifier_fused.parabolic_valley_refinement_fused(v1d, (6,))
    # 5 edges: (0,1), (1,2), (2,3), (3,4), (4,5); valley at i=2 marks edge index 2
    assert hc.tolist() == [False, False, True, False, False]
    np.testing.assert_allclose(off[2], 0.3, atol=1e-12)
    # f(1)=1.69, f(3)=0.49 -> mean flank = 1.09, true min = 0.0 -> parabolic_depth = 1.09
    np.testing.assert_allclose(dep[2], 1.09, atol=1e-12)
    assert off[0] == 0.0 and dep[0] == 0.0

    # Alias check
    hc_a, off_a, dep_a = edge_classifier_fused.parabolic_valley_refinement(v1d, (6,))
    np.testing.assert_array_equal(hc, hc_a)
    np.testing.assert_array_equal(off, off_a)
    np.testing.assert_array_equal(dep, dep_a)

    # 3-D random volume agreement between parabolic_valley_refinement_fused,
    # intensity_valley_edges, and intensity_valley_edges_depth_weighted
    rng = np.random.default_rng(42)
    vol3 = rng.standard_normal((7, 8, 9))
    hc_p, off_p, dep_p = edge_classifier_fused.parabolic_valley_refinement_fused(vol3, vol3.shape)
    hc_b, conf_b = edge_classifier_fused.intensity_valley_edges(vol3, vol3.shape)
    hc_w, conf_w = edge_classifier_fused.intensity_valley_edges_depth_weighted(vol3, vol3.shape)

    np.testing.assert_array_equal(hc_p, hc_b)
    np.testing.assert_array_equal(hc_p, hc_w)
    np.testing.assert_array_equal(conf_b, hc_b.astype(np.float64))
    assert np.all((conf_w >= 0.0) & (conf_w <= 1.0))
    assert np.isclose(float(conf_w.max()), 1.0)
    assert np.all(off_p[~hc_p] == 0.0)
    assert np.all(dep_p[~hc_p] == 0.0)


def test_edge_classifier_periodic_degenerate_subnormal_and_errors():
    # Subnormal and huge IEEE-754 float64 magnitudes
    sub_vol = (2.0**-1000) * np.array([4.0, 1.0, 3.0, 5.0], dtype=np.float64)
    hc_sub, off_sub, dep_sub = edge_classifier_fused.parabolic_valley_refinement_fused(
        sub_vol, (4,)
    )
    assert hc_sub.tolist() == [False, True, False]
    assert dep_sub[1] > 0.0
    assert -0.5 <= off_sub[1] <= 0.5

    # Degenerate dimension size == 1 and size == 2
    deg = np.array([[3.0, 1.0, 2.0]], dtype=np.float64)  # shape (1, 3)
    hc_d, off_d, dep_d = edge_classifier_fused.parabolic_valley_refinement_fused(deg, (1, 3))
    assert hc_d.tolist() == [False, True]
    hc_db, _ = edge_classifier_fused.intensity_valley_edges(deg, (1, 3), periodic_axes=(0, 1))
    # Axis 0 has 0 regular + 3 wrap edges (all False); axis 1 has 2 regular + 1 wrap edge
    assert hc_db.shape == (6,)
    hc_dw, conf_dw = edge_classifier_fused.intensity_valley_edges_depth_weighted(
        np.ones((1, 2)), (1, 2)
    )
    assert hc_dw.tolist() == [False]
    assert conf_dw.tolist() == [0.0]

    # Periodic wrap-edge valley: [2.0, 3.0, 1.0] -> d[1] = 1 - 3 = -2 < 0, d_wrap = 2 - 1 = +1 >= 0
    ring = np.array([2.0, 3.0, 1.0], dtype=np.float64)
    hc_ring, conf_ring = edge_classifier_fused.intensity_valley_edges(
        ring, (3,), periodic_axes=(0,)
    )
    assert hc_ring.tolist() == [False, False, True]
    assert conf_ring.tolist() == [0.0, 0.0, 1.0]

    # Validation errors
    with pytest.raises(ValueError, match="NaN/Inf"):
        edge_classifier_fused.parabolic_valley_refinement_fused(np.array([1.0, np.nan, 2.0]), (3,))
    with pytest.raises(ValueError, match="grid_shape"):
        edge_classifier_fused.parabolic_valley_refinement_fused(np.zeros((3, 3)), (3, 4))
    with pytest.raises(ValueError, match="positive"):
        edge_classifier_fused.parabolic_valley_refinement_fused(np.zeros((0, 3)), (0, 3))
    with pytest.raises(ValueError, match="out of range"):
        edge_classifier_fused.intensity_valley_edges(np.zeros((3, 3)), (3, 3), periodic_axes=(2,))
    with pytest.raises(NotImplementedError, match="periodic_axes"):
        edge_classifier_fused.intensity_valley_edges_depth_weighted(
            np.zeros((3, 3)), (3, 3), periodic_axes=(0,)
        )
