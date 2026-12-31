"""Domain-agnostic 2-D/3-D layered-field operators and fused N-D valley-edge refinement.

Submodules
----------
- :mod:`vesuvius_core.fields.unwrap`: 2-D wrapped-phase residue charges, Goldstein branch cuts, flood-fill unwrapping, and integer winding indices.
- :mod:`vesuvius_core.fields.pwd`: Plane-wave destruction (PWD) local slope-field estimation with separable shaping regularization.
- :mod:`vesuvius_core.fields.polar`: 2-D polar ``(r, theta)`` transforms and 3-D gradient-covariance band-aligned subvolume resampling.
- :mod:`vesuvius_core.fields.coherence`: Gersztenkorn-Marfurt C3 eigenstructure lateral trace coherence.
- :mod:`vesuvius_core.fields.fault`: Orientation-scanned fault likelihood, multi-trace semblance, band-crossing angle selection, ridge thinning, and throw estimation.
- :mod:`vesuvius_core.fields.edge_classifier_fused`: Pure-NumPy single-pass IEEE-754 ``float64`` valley-crossing edge classifiers and sub-voxel parabolic refinement.
"""

from __future__ import annotations

from . import coherence, edge_classifier_fused, fault, polar, pwd, unwrap
from .coherence import coherence_maps
from .edge_classifier_fused import (
    intensity_valley_edges,
    intensity_valley_edges_depth_weighted,
    parabolic_valley_refinement,
    parabolic_valley_refinement_fused,
)
from .fault import (
    band_restricted_angles,
    estimate_throw,
    fault_likelihood,
    ridge_thin,
    semblance_likelihood,
)
from .polar import band_aligned_gather, band_normal_axes, from_polar, to_polar
from .pwd import slope_field
from .unwrap import (
    TWO_PI,
    branch_cuts,
    residue_charges,
    unwrap_branch_cut,
    winding_index,
    wrap,
)

__all__ = [
    "coherence",
    "edge_classifier_fused",
    "fault",
    "polar",
    "pwd",
    "unwrap",
    "TWO_PI",
    "wrap",
    "residue_charges",
    "branch_cuts",
    "unwrap_branch_cut",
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
]
