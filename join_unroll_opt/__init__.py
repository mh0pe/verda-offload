"""Oriented raw-scan slab extraction and wrap-clamped single-sheet tracing."""
from __future__ import annotations

from . import slab_extract, wrap_clamped_tracer
from .slab_extract import (
    ArrayBoxReader,
    CoalescedVcd3dBoxReader,
    ScanBoxReader,
    apply_radial_film_mask_fast,
    build_film_radial_cutoff,
    coalesce_byte_spans,
    compute_dip_proxy,
    frame_from_normal,
    rotate_axis_angle,
    sample_oriented_slab,
    structure_tensor_along_layers,
)
from .wrap_clamped_tracer import (
    TraceConfig,
    estimate_wrap_spacing,
    evaluate_against_reference,
    fit_low_order_corridor,
    grow_fifo_baseline,
    trace_wrap_clamped,
)

__all__ = [
    "slab_extract",
    "wrap_clamped_tracer",
    "ArrayBoxReader",
    "CoalescedVcd3dBoxReader",
    "ScanBoxReader",
    "TraceConfig",
    "apply_radial_film_mask_fast",
    "build_film_radial_cutoff",
    "coalesce_byte_spans",
    "compute_dip_proxy",
    "estimate_wrap_spacing",
    "evaluate_against_reference",
    "fit_low_order_corridor",
    "frame_from_normal",
    "grow_fifo_baseline",
    "rotate_axis_angle",
    "sample_oriented_slab",
    "structure_tensor_along_layers",
    "trace_wrap_clamped",
]
