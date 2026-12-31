# Domain-agnostic 3-D field and valley-edge operators (`vesuvius_core.fields`)

`vesuvius_core.fields` provides portable, pure-NumPy/SciPy operators for layered 2-D/3-D scalar fields, interferometric wrapped-phase surfaces, trace gathers, and N-D grid crossing-edge refinement. Every module runs offline on CPU with zero GPU or external solver dependencies.

## Modules

| Module | Exported functions | Description |
|---|---|---|
| [`unwrap.py`](unwrap.py) | `wrap`, `residue_charges`, `branch_cuts`, `unwrap_branch_cut`, `winding_index` | 2-D plaquette-circulation residue detection, greedy nearest-partner Goldstein branch cuts (with optional cost bias and border tying), 4-neighbor BFS phase unwrapping, and integer turn indexing. |
| [`pwd.py`](pwd.py) | `slope_field` | Plane-wave destruction (Fomel 2010) local slope estimation via Gauss-Newton refinement with separable Gaussian shaping regularization. |
| [`polar.py`](polar.py) | `to_polar`, `from_polar`, `band_normal_axes`, `band_aligned_gather` | Forward/inverse 2-D `(r, theta)` polar resampling and gradient-covariance principal-normal 3-D subvolume alignment. |
| [`coherence.py`](coherence.py) | `coherence_maps` | Amplitude-invariant Gersztenkorn-Marfurt (1999) C3 eigenstructure lateral trace coherence (`ratio`, `lam_max`, `raw`). |
| [`fault.py`](fault.py) | `fault_likelihood`, `semblance_likelihood`, `band_restricted_angles`, `ridge_thin`, `estimate_throw` | Hale (2013) orientation-scanned fault likelihood, multi-trace semblance with band-normal angle restriction, across-strike ridge thinning, and signed throw estimation. |
| [`edge_classifier_fused.py`](edge_classifier_fused.py) | `parabolic_valley_refinement_fused`, `parabolic_valley_refinement`, `intensity_valley_edges`, `intensity_valley_edges_depth_weighted` | Single-pass IEEE-754 `float64` N-D scanline intensity-valley crossing-edge classification and 3-point sub-voxel parabolic offset/depth refinement. |

## Quick Start

From the repository root, run the synthetic example below:

```python
import numpy as np
from vesuvius_core import fields

# 1. 2-D wrapped phase unwrapping with Goldstein branch cuts
r = np.linspace(0.0, 4.0 * np.pi, 16)[:, None]
c = np.linspace(0.0, 2.0 * np.pi, 16)[None, :]
wrapped = fields.wrap(r + 0.5 * c)
turns = fields.winding_index(fields.unwrap_branch_cut(wrapped))

# 2. Plane-wave destruction slope & C3 eigenstructure coherence on a polar gather
rr = np.arange(32, dtype=np.float64)[:, None]
tt = np.arange(64, dtype=np.float64)[None, :]
gather = np.sin(2.0 * np.pi * (rr / 16.0 - (2.0 * tt) / 64.0))
sigma = fields.slope_field(gather, radius_smooth=2.0, angle_smooth=2.0, n_iter=8)
flat_c3 = fields.coherence_maps(np.sin(2.0 * np.pi * rr / 8.0) * np.ones((1, 32)))["ratio"]

# 3. Fused IEEE-64 sub-voxel parabolic valley-edge refinement
x = np.arange(6, dtype=np.float64)
has_cross, offset, depth = fields.parabolic_valley_refinement_fused((x - 2.25) ** 2, (6,))

print("turns span:", int(turns.max() - turns.min()), "residues:", int(np.abs(fields.residue_charges(wrapped)).sum()))
print("median slope:", round(float(np.median(sigma[8:-8])), 1), "uniform C3:", round(float(flat_c3.mean()), 2))
print("valley edges:", np.flatnonzero(has_cross).tolist(), "offset:", round(float(offset[2]), 2))
```

Expected output:

```text
turns span: 3 residues: 0
median slope: 0.5 uniform C3: 1.0
valley edges: [2] offset: 0.25
```

## Testing

Run the synthetic test suite and coverage check from the repository root:

```bash
python -m pytest --cov=vesuvius_core.fields --cov-report=term-missing --cov-fail-under=95 tests/test_fields.py
```

See [`../../tests/test_fields.py`](../../tests/test_fields.py) for synthetic vortex-dipole, polar round-trip, fault-throw, and subnormal IEEE-754 test cases.
