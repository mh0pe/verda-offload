# Follow a single papyrus layer near a tear

`wrap_clamped_tracer.py` starts at a seed in a small array sampled along local surface normals. It uses nearby intensity peaks to estimate the spacing between turns. It limits depth changes, rejects steps across strong intensity dips and expands high-confidence regions first. The returned mask identifies where the program retained a connected trace.

This is a CPU library requiring NumPy and SciPy. `trace_wrap_clamped` takes a slab of shape `(rows, columns, depth)`, evenly spaced signed depths in voxels, and a seed in row-column order (with an optional low-order prior corridor). Companion helpers in [`slab_extract.py`](slab_extract.py) (`ArrayBoxReader`, `ScanBoxReader`, `CoalescedVcd3dBoxReader`, and `sample_oriented_slab`) extract oriented trilinear `(H, W, D)` slabs directly from in-memory 3D volumes, `vesuvius_core.scans.Scan`, or sharded Zarr v3 `.vcd3d.zarr` stores, plus dip/structure-tensor layer diagnostics and radial wrapping-film masking.

From the repository root, try a synthetic pre-sampled slab example:

```python
import numpy as np
from join_unroll_opt.wrap_clamped_tracer import trace_wrap_clamped

depth = np.arange(-24., 25.)
peaks = 15 + 120 * np.exp(-0.5 * depth**2) + 150 * np.exp(-0.5 * (depth - 12)**2)
slab = np.broadcast_to(peaks, (32, 32, len(depth)))
trace = trace_wrap_clamped(slab, depth, seed_yx=(16, 16), seed_h_vox=0., w_sep_vox=12.)
valid = trace["M"]
print(int(valid.sum()), round(float(np.median(trace["H"][valid])), 4) + 0.0)
```

Expected output:

```text
1024 0.0
```

## Extract an oriented slab from a 3D volume (`slab_extract.py`)

Use `ArrayBoxReader` (or `ScanBoxReader` / `CoalescedVcd3dBoxReader` for local or remote Zarr stores) with `sample_oriented_slab` to sample an oriented `(H, W, D)` slab around a 3D `(z, y, x)` seed and feed it directly into `trace_wrap_clamped`:

```python
import numpy as np
from join_unroll_opt.slab_extract import ArrayBoxReader, sample_oriented_slab
from join_unroll_opt.wrap_clamped_tracer import trace_wrap_clamped

zz = np.arange(96, dtype=np.float64)[:, None, None]
vol = 15 + 140 * np.exp(-0.5 * ((zz - 48.0) / 1.8) ** 2) + 170 * np.exp(-0.5 * ((zz - 60.0) / 1.8) ** 2)
reader = ArrayBoxReader(np.broadcast_to(vol, (96, 96, 96)))

coords_uv = np.arange(-24.0, 25.0, 4.0)
slab, info = sample_oriented_slab(
    reader,
    seed_zyx=(48.0, 48.0, 48.0),
    normal_zyx=(1.0, 0.0, 0.0),
    u_coords=coords_uv,
    v_coords=coords_uv,
    d_coords=np.arange(-20.0, 21.0, 1.0),
)
trace = trace_wrap_clamped(slab, info["d_coords"], seed_yx=info["seed_yx"], seed_h_vox=0.0)
valid = trace["M"]
print(slab.shape, int(valid.sum()), round(float(np.median(trace["H"][valid])), 4) + 0.0)
```

Expected output:

```text
(13, 13, 41) 169 0.0
```

## Real-scroll evaluations

Recorded results are stored in [`../results/wrap_clamped_tracer.csv`](../results/wrap_clamped_tracer.csv) and plotted in [`../results/tracer-and-screen.png`](../results/tracer-and-screen.png).

| Scroll / Join | Method | Pass rate | Median `w8` | Median `dd` (vox) |
|---|---|---:|---:|---:|
| `PHerc0343 j111` (34 starts) | `wc_corr` | 29/34 (85.3%) | 0.997 | 0.363 |
| `PHerc0343 j111` (34 starts) | `held_v1` | 8/34 (23.5%) | 0.645 | 5.63 |
| `PHerc0343 j111` (34 starts) | `FIFO` | 0/34 (0.0%) | — | — |
| `PHerc1451 j14` | `wc_corr` | — | 0.877 | 0.655 |
| `PHerc1451 j14` | `freshcut` | — | 0.344 | 12.06 |
| `PHerc1451 j13` | `wc_corr` | — | 0.818 | 0.729 |
| `PHerc1451 j13` | `freshcut` | — | 0.527 | 6.44 |
| `PHercMAN5` | `wc_corr` | — | 0.976 | 3.003 |

Keep the mask alongside the heights. An invalid cell indicates a gap. Check the seed, local depth scale and spacing before using a trace downstream. A brighter adjacent turn, a tear or a poor prior can still lead to errors.

Run `python3 -m pytest -q tests/test_wrap_clamped_tracer.py tests/test_slab_extract.py` with pytest installed. The synthetic tests include a torn sheet with a brighter neighboring turn, tilted multi-turn 3D volume extraction, coalesced `.vcd3d.zarr` range reads, and comparison against a simple first-in, first-out baseline.
