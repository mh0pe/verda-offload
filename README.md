# Verda Offload for Vesuvius

Portable tools extracted from the Verda work for the Vesuvius Challenge. They cover CPU geometry and memory planning around the tracing and drawing pipelines.

| Tool | What it does |
|---|---|
| [Native CPU operations](native/kernels.py) | Follow parent links and turn offsets. Sample CT slices along a sheet's normals with the original FP64 interpolation kernel. |
| [Concurrent segment reads](native/segments.py) | Read byte ranges with a bounded descriptor cache. In-flight readers keep their descriptors when another thread evicts a file. |
| [Memory budgeting](verda_fleet/README.md) | Estimate RAM and VRAM without loading PyTorch. A Linux guard can coordinate jobs through a shared reservation ledger. |
| [Local sheet follower](join_unroll_opt/README.md) | Follow one layer near a seed in a volume sampled along surface normals. |

The neighbor kernels are integrated in the [Cut and Rejoin release branch](https://github.com/mh0pe/cut-and-rejoin/tree/native-neighbor-lookup). The CUDA readers, packed-volume cutter and grouped depth scheduling belong to [Fast Ink Maps](https://github.com/mh0pe/fast-ink-maps).

## Build and test

Use Python 3.10 or newer, a C compiler and OpenMP. To build without OpenMP, use `make OPENMP=`. The admission guard uses Linux process and memory counters. The tests run without a GPU or scroll downloads.

```sh
python3 -m pip install -r requirements-test.txt
make
OMP_NUM_THREADS=2 make test
```

```python
import numpy as np
from native.kernels import roots, sample_layers

sheet, turns = roots([0, 0, 1], [0, 3, -1])
ct = np.full((8, 8, 8), 128, dtype=np.uint8)
layers = sample_layers(ct, [[3, 3, 3]], [[1, 0, 0]], [-1, 0, 1])
```

Sampling coordinates are local to the input tile in z, y, x order. Include enough voxels around the query to interpolate all eight corners. At tile boundaries, the kernel uses the original missing-corner behavior. Set the full scan bounds when sampling at the edges of cropped tiles.

The segment reader covers local files through POSIX calls. It has synthetic concurrency tests. NFS and S3 integration require separate validation.

This release contains source and synthetic tests. Performance claims in Fast Ink Maps refer to the original recorded configurations. See [provenance](PROVENANCE.md) for the production and verification record. MIT licensed.
