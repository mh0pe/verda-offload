# Follow a single papyrus layer near a tear

`wrap_clamped_tracer.py` starts at a seed in a small array sampled along local surface normals. It uses nearby intensity peaks to estimate the spacing between turns. It limits depth changes, rejects steps across strong intensity dips and expands high-confidence regions first. The returned mask identifies where the program retained a connected trace.

This is a CPU library. Install NumPy and SciPy. The function takes a slab of shape `(rows, columns, depth)`, evenly spaced signed depths in voxels and a seed in row-column order. A prior surface can bound the search. The routine does not extract a slab from a raw scan.

From the repository root, try a synthetic example.

```python
import numpy as np
from join_unroll_opt.wrap_clamped_tracer import trace_wrap_clamped

depth = np.arange(-24., 25.)
peaks = 15 + 120 * np.exp(-0.5 * depth**2) + 150 * np.exp(-0.5 * (depth-12)**2)
slab = np.broadcast_to(peaks, (32, 32, len(depth)))
trace = trace_wrap_clamped(slab, depth, seed_yx=(16, 16), seed_h_vox=0., w_sep_vox=12.)
valid = trace["M"]
print(valid.sum(), np.median(trace["H"][valid]))
```

Keep the mask alongside the heights. An invalid cell indicates a gap. Check the seed, local depth scale and spacing before using a trace downstream. A brighter adjacent turn, a tear or a poor prior can still lead to errors.

Run `python3 -m pytest -q tests/test_wrap_clamped_tracer.py` with pytest installed. The synthetic tests include a torn sheet with a brighter neighboring turn. They check how the tracer handles the gap and compare against a simple first-in, first-out baseline. They establish behavior on these fixtures only. They do not measure ink recovery or performance on a new scroll.
