# Vesuvius Accelerators

*Part of my [Vesuvius Challenge work log](https://github.com/mh0pe/vesuvius-worklog).*

Shared core package (`vesuvius_core`) and portable tools extracted from the Verda work (formerly `mh0pe/verda-offload`) for the Vesuvius Challenge. They cover CPU geometry, concurrent segment reads, memory planning, tile screening, TPS/LZMA-MT/fast-search kernels, and local sheet following around the tracing and drawing pipelines.

| Tool | What it does |
|---|---|
| [Shared core package](vesuvius_core/) | Installable `vesuvius_core` package (`pip install -e .`): `scans`, `surfaces`, `fleet`, `tps`, `lzma_mt`, `fast_search`, and `prefetch`, plus shared C99 header [`native/vesuvius_spatial_core.h`](native/vesuvius_spatial_core.h). |
| [Native CPU operations](native/kernels.py) | Follow parent links and turn offsets (`roots`), query spatial hash neighbors (`cell_keys`, `nearest_neighbors`), and sample CT slices along a sheet's normals with the original FP64 interpolation kernel (`sample_layers`, with optional `allow_partial_boundary`). Sets `OMP_WAIT_POLICY=PASSIVE` by default. |
| [Concurrent segment reads](native/segments.py) | Read byte ranges with a bounded descriptor cache. In-flight readers keep their descriptors when another thread evicts a file. |
| [Memory budgeting](verda_fleet/README.md) | Estimate RAM and VRAM without loading PyTorch. A Linux guard coordinates co-scheduled workers through a shared reservation ledger. |
| [Stage-2 tile screening](verda_fleet/tile_screen.py) | Plan coarse-to-fine off-depth Reader V5 skips with exact edge-aligned overlap halos and the experimental `direct20` prefix-sum preset. |
| [Local sheet follower](join_unroll_opt/README.md) | Follow one layer near a seed in a volume sampled along surface normals (`wrap_clamped_tracer.py`). |

The neighbor kernels are integrated in [Cut and Rejoin](https://github.com/mh0pe/cut-and-rejoin#optional-native-neighbor-lookup). The CUDA readers, packed-volume cutter and grouped depth scheduling belong to [Fast Ink Maps](https://github.com/mh0pe/fast-ink-maps).

## Build and test

Use Python 3.10 or newer, a C compiler and OpenMP. To build without OpenMP, use `make OPENMP=`. The admission guard uses Linux process and memory counters. The tests run without a GPU or scroll downloads.

```sh
python3 -m pip install -r requirements-test.txt
make
OMP_NUM_THREADS=2 make test
python3 results/charts.py
```

```python
import numpy as np
from native.kernels import cell_keys, nearest_neighbors, roots, sample_layers

sheet, turns = roots([0, 0, 1], [0, 3, -1])
keys = cell_keys(np.array([[1.2, 2.3, 3.4]], dtype=np.float32), cell=4.0)
ct = np.full((8, 8, 8), 128, dtype=np.uint8)
layers = sample_layers(ct, [[3, 3, 3]], [[1, 0, 0]], [-1, 0, 1])
# Edge-cropped tiles can fall back cleanly when allow_partial_boundary=True
edge = sample_layers(ct, [[0, 0, 0]], [[1, 0, 0]], [-1, 0, 1], allow_partial_boundary=True)
```

Sampling coordinates are local to the input tile in z, y, x order. Include enough voxels around the query to interpolate all eight corners. At tile boundaries, the default kernel uses the original missing-corner behavior; pass `allow_partial_boundary=True` to opt into partial-boundary fallback or set the full scan bounds when sampling cropped tiles.

## Recorded benchmarks

![B200 memory budgets and co-scheduling profiles](results/ram-profiles.png)

### Kernel parity and rejected alternatives

Recorded on NVIDIA B200 comparing exact FP64 CPU [`join_native.c`](native/join_native.c) against CUDA `exact3` (`diff=0` on all outputs). Full rows are in [`results/kernel_and_screen_benchmarks.csv`](results/kernel_and_screen_benchmarks.csv).

| Benchmark | Status | Result | Baseline / Parity |
|---|---|---|---|
| CUDA `exact3` coherent | Adopted | 0.2304 ms kernel / 5.866 ms pinned e2e | 50.048 ms CPU (`217.2×` / `8.53×`), `diff=0` |
| CUDA `exact3` random | Adopted | 0.4931 ms kernel / 5.850 ms pinned e2e | 94.825 ms CPU (`192.3×` / `16.21×`), `diff=0` |
| Neighbor lookup (`PHerc0332`) | Adopted | Byte-identical | >1.4M queries vs Numba reference |
| `tex3D<float>` | Rejected | 0.1072 ms | 697,023 uint8 diffs (coh) / 615,158 (rnd) |
| FP8 readers | Rejected | 4.5–12.7× slower | `maxD=34` |
| TensorRT 10.16 | Rejected | 3.8–8.3× slower | Personal recollection; no retained JSON |
| OptiX cold BVH | Rejected | 309 ms | vs 0.41 ms CPU lookup |
| B200 HW DE (Deflate / LZ4) | Rejected | 221.10 / 406.35 GB/s device (`30.46` / `30.27` GB/s e2e) | 0.039 ms raw 2 MiB copy vs 0.087 ms + 0.93 ms CPU repack/decode |

### Verda FIN-03 shared-CT cache

Recorded on Verda FIN-03 NFS4 shared-CT cache (`293.90 MB/s` 4-NIC prefetch write, `2,121.65 MB/s` NFS4 read vs `148 MB/s` live S3; `0` corrupt bytes). Full rows in [`results/shared_cache.csv`](results/shared_cache.csv).

| Scroll | Cache hits | Cache misses | Hit rate | Corrupt bytes |
|---|---:|---:|---:|---:|
| PHerc1203 | 1,686,041 | 1 | 99.9999% | 0 |
| PHerc1545 | 1,334,169 | 1 | 99.9999% | 0 |
| PHercMANB | 1,275,853 | 7 | 99.9995% | 0 |
| PHerc1451 | 905,892 | 1 | 99.9999% | 0 |
| PHerc0332 | 176,123 | 1 | 99.9994% | 0 |

![Wrap-clamped follower and Stage-2 tile screening](results/tracer-and-screen.png)

### Stage-2 tile screening (`verda_fleet/tile_screen.py`)

Evaluated across 148 public replay sheets (`257,912` tile-depths, `49,406,710` Reader V5 pixels `≥ 0.35`):

- `direct20` (experimental, no whole-tile halo, prefix-sum planner): skips `2,396` tile-depths, misses **`0`** V5 pixels `≥ 0.35`, planning in `1.06 s` (`6.17×` faster than `6.55 s` baseline).
- `aggressive` (depth-scoped V3 gate): skips `1,300` tile-depths, misses `594` V5 pixels `≥ 0.35`.
- On the 289-sheet calibration cohort, `safe` and `balanced` missed `0 / 97,577,622` V5 pixels `≥ 0.35`.

Skipped coordinates are **SCREENED-NEGATIVE** (unknown, never dense-evaluated negative evidence).

The segment reader covers local files through POSIX calls and has synthetic concurrency tests. NFS and S3 integration require separate validation. See [provenance](PROVENANCE.md) for the production and verification record. MIT licensed.
