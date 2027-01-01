# Vesuvius Accelerators

*Part of my **Vesuvius Challenge** open-source portfolio: [vesuvius-worklog](https://github.com/mh0pe/vesuvius-worklog) · [fast-ink-maps](https://github.com/mh0pe/fast-ink-maps) · [**vesuvius-accelerators**](https://github.com/mh0pe/vesuvius-accelerators) · [vesuvius-hunt-skill](https://github.com/mh0pe/vesuvius-hunt-skill) · [marks-between-scans](https://github.com/mh0pe/marks-between-scans) · [cut-and-rejoin](https://github.com/mh0pe/cut-and-rejoin) · [faster-herculex](https://github.com/mh0pe/faster-herculex) · [awesome-project-vesuvius](https://github.com/mh0pe/awesome-project-vesuvius) · [Research Preprints](https://github.com/mh0pe/vesuvius-worklog/tree/main/papers)*

[![CI](https://github.com/mh0pe/vesuvius-accelerators/actions/workflows/ci.yml/badge.svg)](https://github.com/mh0pe/vesuvius-accelerators/actions/workflows/ci.yml)
[![Coverage](assets/coverage.svg)](https://github.com/mh0pe/vesuvius-accelerators/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PantheonSim: B200 CUDA CI](https://img.shields.io/badge/PantheonSim-B200%20CUDA%20CI-76B900.svg)](#gpu-simulation-with-pantheonsim)

> **Companion research preprints:**
> - **06** — [Identifying written face from CT fibres and gaps](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/06-identifying-written-face-from-ct-fibres-and-gaps.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/06-identifying-written-face-from-ct-fibres-and-gaps.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/06-identifying-written-face-from-ct-fibres-and-gaps.tex))
> - **13** — [Numerical reproducibility of papyrus ink maps](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/13-numerical-reproducibility-of-papyrus-ink-maps.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/13-numerical-reproducibility-of-papyrus-ink-maps.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/13-numerical-reproducibility-of-papyrus-ink-maps.tex))
> - **20** — [TPU transposed-convolution precision loss](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/20-tpu-transposed-convolution-precision-loss.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/20-tpu-transposed-convolution-precision-loss.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/20-tpu-transposed-convolution-precision-loss.tex))
> - **22** — [Formal equivalence and bit-exact acceleration](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/22-formal-equivalence-and-exact-acceleration-in-virtual-unrolling.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/22-formal-equivalence-and-exact-acceleration-in-virtual-unrolling.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/22-formal-equivalence-and-exact-acceleration-in-virtual-unrolling.tex))
> - **11** — [Physical signs and blank-face controls (ink vs. fibre)](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/11-physical-signs-and-blank-face-controls-ink-vs-fibre.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/11-physical-signs-and-blank-face-controls-ink-vs-fibre.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/11-physical-signs-and-blank-face-controls-ink-vs-fibre.tex))
> - **00** — [Reassessment of 1,109 methods set aside](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/00-reassessment-of-methods-set-aside.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/00-reassessment-of-methods-set-aside.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/00-reassessment-of-methods-set-aside.tex))

Portable CPU kernels, concurrent scan I/O helpers, and fleet memory/tile planners for virtual unwrapping of carbonized Herculaneum papyrus scrolls — extracted into an installable Python + C99 package (`vesuvius_core`) that runs and tests offline without a GPU.

In the Vesuvius Challenge pipeline, 3D X-ray micro-CT scans are stored as chunked **`OME-Zarr`** arrays (or `vc-delta3d`-packed **`.vcd3d.zarr`** Zarr v3 shards), segmented papyrus sheets are stored as **`tifxyz`** GeoTIFF 3D coordinate meshes, and coarse-to-fine neural ink detectors (**`Reader V3`** and **`Reader V5`**) score ink across multiple offsets along each sheet's surface normal. This repository provides:

- **Exact `FP64` trilinear sampling** (double-precision 8-corner 3D voxel interpolation matching GPU reference cuts with zero byte drift) and 8-voxel spatial-hash neighbor lookup in C99/OpenMP.
- **`Stage-2` tile screening** to skip off-depth `Reader V5` 384×384 tiles where full-coverage Stage-1 (`Reader V3` across five depths plus center-depth `Reader V5`) finds no candidate signal.
- **Batch `TPS`** (thin-plate spline non-rigid surface solver), **`LZMA-MT`** (multi-threaded XZ stream compression via `liblzma`), thread-safe POSIX segment caching, offline GPU/host RAM budgeting, oriented raw-scan slab extraction, and a wrap-clamped local sheet follower.

## Table of Contents

- [Module Architecture](#module-architecture)
- [Module & API Overview](#module--api-overview)
- [Prerequisites](#prerequisites)
- [Installation & Quick Start](#installation--quick-start)
  - [Example 1: Native CPU geometry and FP64 layer sampling](#example-1-native-cpu-geometry-and-fp64-layer-sampling)
  - [Example 2: Shared core package and Stage-2 tile screening](#example-2-shared-core-package-and-stage-2-tile-screening)
  - [Example 3: 3D field operators and fused valley-edge refinement](#example-3-3d-field-operators-and-fused-valley-edge-refinement)
- [Docker](#docker)
- [GPU Simulation with PantheonSim](#gpu-simulation-with-pantheonsim)
- [Recorded benchmarks](#recorded-benchmarks)
  - [Kernel parity and rejected alternatives](#kernel-parity-and-rejected-alternatives)
  - [Verda FIN-03 shared-CT cache](#verda-fin-03-shared-ct-cache)
  - [Stage-2 tile screening (`fleet/tile_screen.py`)](#stage-2-tile-screening-fleettile_screenpy)
- [Related Upstream Pull Requests](#related-upstream-pull-requests)
- [Scope, Limitations & Attribution](#scope-limitations--attribution)
  - [Limitations & When Not to Use](#limitations--when-not-to-use)
  - [Prior Work & Data Attribution](#prior-work--data-attribution)
- [Contributing & Support](#contributing--support)
- [License](#license)

## Module Architecture

```mermaid
flowchart LR
    subgraph Inputs["Scroll Inputs & Stage-1 Maps"]
        CT["CT Volumes (OME-Zarr and .vcd3d.zarr)"]
        Mesh["Sheet Meshes (tifxyz)"]
        S1["Stage-1 Maps (Reader V3 + center Reader V5)"]
    end

    subgraph Core["vesuvius_core (Shared Python + C99 Package)"]
        Seg["SegmentReader (POSIX fd cache, atomic writes)"]
        VC["vesuvius_core (scans, surfaces, fields, fleet, tps, lzma_mt, fast_search, prefetch)"]
        Slab["Oriented Slab Extraction & Wrap Follower (join_unroll_opt/)"]
        Guard["BudgetGuard (RAM/VRAM flock reservation ledger)"]
        Screen["Stage-2 Tile Screening (fleet/tile_screen.py)"]
    end

    subgraph Consumers["Portfolio Consumers"]
        FIM["fast-ink-maps (B200/B300/A100 rendering)"]
        CAR["cut-and-rejoin (neighbor lookup & unrolling)"]
        MBS["marks-between-scans (registration & comparison)"]
        VHS["vesuvius-hunt-skill (guided sheet search)"]
    end

    CT --> Seg --> VC
    Mesh --> VC
    VC --> Slab
    S1 --> Screen
    Guard --> FIM
    Screen --> FIM
    Slab --> CAR
    VC --> CAR
    VC --> MBS
    VC --> VHS
```

## Module & API Overview

| Tool | Module / Entry Point | What it does |
|---|---|---|
| [Shared core package](vesuvius_core/) | `vesuvius_core` (`pip install -e .`) | Installable package exporting `scans`, `surfaces`, `fields`, `fleet`, `tps`, `lzma_mt`, `fast_search`, and `prefetch`, plus shared C99 header [`native/vesuvius_spatial_core.h`](native/vesuvius_spatial_core.h). |
| [3D field & edge operators](vesuvius_core/fields/README.md) | `vesuvius_core.fields` | Pure-NumPy/SciPy layered-field operators: Goldstein branch-cut phase unwrapping, plane-wave destruction slope estimation, polar and band-aligned 3-D resampling, C3 eigenstructure coherence, orientation-scanned fault likelihood/throw, and fused IEEE-64 sub-voxel parabolic valley-edge refinement. |
| [Native CPU operations](native/kernels.py) | `native.kernels` (`roots`, `cell_keys`, `nearest_neighbors`, `sample_layers`) | Follow parent links and turn offsets, query 8-voxel spatial-hash neighbors, and sample CT slices along surface normals with the FP64 trilinear kernel (with optional `allow_partial_boundary`). Sets `OMP_WAIT_POLICY=PASSIVE` by default. |
| [Concurrent segment reads](native/segments.py) | `native.segments` (`SegmentReader`, `atomic_write_bytes`) | Read byte ranges with a bounded POSIX descriptor cache and atomic temp-file writes. In-flight readers keep their descriptors when another thread evicts a file. |
| [Memory budgeting](fleet/README.md) | `fleet.ram_budget` (`BudgetGuard`) | Estimate GPU VRAM and host RAM without loading PyTorch. On Linux GPU nodes, `BudgetGuard` coordinates co-scheduled workers through an `flock` reservation ledger. |
| [Stage-2 tile screening](fleet/tile_screen.py) | `fleet.tile_screen` (`plan_tiles`) | Plan coarse-to-fine off-depth `Reader V5` skips with exact quarter-resolution edge-aligned overlap halos and the experimental `direct20` prefix-sum preset. |
| [Oriented slab extractor](join_unroll_opt/slab_extract.py) | `join_unroll_opt.slab_extract` | Extract oriented trilinear `(H, W, D)` slabs from in-memory volumes (`ArrayBoxReader`), `vesuvius_core.scans.Scan` (`ScanBoxReader`), or coalesced Zarr v3 `.vcd3d.zarr` byte spans (`CoalescedVcd3dBoxReader`), plus dip/structure-tensor layer metrics and radial wrapping-film masking. |
| [Local sheet follower](join_unroll_opt/README.md) | `join_unroll_opt.wrap_clamped_tracer` | Follow a single papyrus wrap near a tear in a normal-sampled slab while clamping jumps onto brighter adjacent turns (`trace_wrap_clamped`). |

The neighbor kernels are integrated in [Cut and Rejoin](https://github.com/mh0pe/cut-and-rejoin#optional-native-neighbor-lookup). The Blackwell CUDA readers, packed-volume cutter, and grouped depth scheduling live in [Fast Ink Maps](https://github.com/mh0pe/fast-ink-maps).

## Prerequisites

- **Python `>= 3.10`** with `numpy` and `scipy` (installed automatically by `pip install -e .`; install `.[test,charts]` for `pytest`, `tifffile`, and `Pillow`).
- **C99 compiler** (`gcc` or `clang`) to build `native/libjoin_native.so`, `native/libtps_v3.so`, and `native/libfast_search.so`.
- **Optional OpenMP** (`-fopenmp` is enabled by default; build single-threaded with `make OPENMP=`).
- **Optional `liblzma-dev`** headers and library (auto-detected by `Makefile` to build `native/liblzma_mt.so` for `vesuvius_core.lzma_mt`).
- **Linux `/proc` (and `nvidia-smi` for GPU VRAM)** only if using live `BudgetGuard` admission or `ram_budget.py --live`. All offline estimators, C kernels, and tests run without a GPU or scroll downloads.

## Installation & Quick Start

Clone the repository, install the editable package, compile the native C99 shared libraries, and run the offline test suite:

```bash
git clone https://github.com/mh0pe/vesuvius-accelerators.git && cd vesuvius-accelerators
pip install -e .
pip install -e ".[test,charts]"
make && OMP_NUM_THREADS=2 make test
```

To regenerate the benchmark summary figures in `results/` from the committed CSV records:

```bash
python3 results/charts.py
```

### Example 1: Native CPU geometry and FP64 layer sampling

Resolve sheet parent chains (`roots`), pack non-negative `(z, y, x)` points into fixed 8-voxel spatial-hash cells (`cell_keys`), query nearest neighbors within a Euclidean radius (`nearest_neighbors`), and sample CT layers along surface normals (`sample_layers`):

```python
import numpy as np
from native.kernels import cell_keys, nearest_neighbors, roots, sample_layers

sheet, turns = roots([0, 0, 1], [0, 3, -1])
pts = np.array([[1.2, 2.3, 3.4], [9.0, 2.0, 3.0]], dtype=np.float32)
keys = cell_keys(pts)
queries = np.array([[1.5, 2.0, 3.0], [20.0, 20.0, 20.0]], dtype=np.float32)
nn = nearest_neighbors(queries, pts, reach=5.5)

ct = np.full((8, 8, 8), 128, dtype=np.uint8)
layers = sample_layers(ct, [[3.0, 3.0, 3.0]], [[1.0, 0.0, 0.0]], [-1.0, 0.0, 1.0])
# Samples in [shape-1, shape) zero out by default; allow_partial_boundary=True enables zero-padded corner fallback
edge_default = sample_layers(ct, [[6.5, 3.0, 3.0]], [[1.0, 0.0, 0.0]], [-1.0, 0.0, 1.0])
edge_partial = sample_layers(
    ct, [[6.5, 3.0, 3.0]], [[1.0, 0.0, 0.0]], [-1.0, 0.0, 1.0], allow_partial_boundary=True
)

print("roots:", sheet.tolist(), turns.tolist())
print("cell_keys:", keys.tolist())
print("nearest_neighbors:", nn.tolist())
print("interior layers:", layers[:, 0].tolist())
print("upper-edge default vs partial:", edge_default[:, 0].tolist(), edge_partial[:, 0].tolist())
```

Expected output:

```text
roots: [0, 0, 0] [0, 3, 2]
cell_keys: [0, 1099511627776]
nearest_neighbors: [0, -1]
interior layers: [128, 128, 128]
upper-edge default vs partial: [128, 128, 0] [128, 128, 64]
```

Sampling coordinates are local to the input tile in `(z, y, x)` order. Include enough voxels around interior queries to interpolate all eight corners. At upper tile boundaries, the default kernel zeroes out samples missing an in-bounds corner; pass `allow_partial_boundary=True` to opt into partial-boundary corner fallback or supply explicit global `origin` and `limit` bounds.

### Example 2: Shared core package and Stage-2 tile screening

Inspect the consolidated `vesuvius_core` namespace and plan off-depth `Reader V5` tile skips on a `768 × 768` sheet window (`192 × 192` quarter-resolution Stage-1 maps covered by `3 × 3 = 9` overlapping `384 × 384` stride-192 tiles):

```python
import numpy as np
import vesuvius_core
from fleet.tile_screen import DEFAULT_DEPTHS, plan_tiles

hq, wq = 192, 192  # quarter-resolution maps for a 768 x 768 full-res window
mask = np.ones((hq, wq), dtype=bool)
v3_maps = {d: np.zeros((hq, wq), dtype=np.float32) for d in DEFAULT_DEPTHS}
v5_d0 = np.zeros((hq, wq), dtype=np.float32)
v3_maps[0][20, 20] = 0.45  # single Stage-1 candidate hit in the top-left tile

direct = plan_tiles(v3_maps, v5_d0, mask, target_depth=-4, preset="direct20")
safe = plan_tiles(v3_maps, v5_d0, mask, target_depth=-4, preset="safe")

print(direct["core_active_tiles"], direct["active_tiles"], direct["total_tiles"])
print("safe halo active:", safe["active_tiles"], "skipped:", safe["skipped_nonempty_tiles"])
print("vesuvius_core modules:", ",".join(vesuvius_core.__all__))
```

Expected output:

```text
1 1 9
safe halo active: 4 skipped: 5
vesuvius_core modules: fast_search,fields,fleet,lzma_mt,prefetch,scans,surfaces,tps
```

See [`fleet/README.md`](fleet/README.md) for offline `ram_budget.py` CLI usage and [`join_unroll_opt/README.md`](join_unroll_opt/README.md) for `sample_oriented_slab` + `trace_wrap_clamped` examples.

### Example 3: 3D field operators and fused valley-edge refinement

Unwrap 2-D interferometric phase with Goldstein branch cuts, estimate plane-wave destruction local slopes and C3 eigenstructure coherence, and refine sub-voxel N-D intensity-valley crossing edges via `vesuvius_core.fields` (full API reference in [`vesuvius_core/fields/README.md`](vesuvius_core/fields/README.md)):

```python
import numpy as np
from vesuvius_core import fields

r = np.linspace(0.0, 4.0 * np.pi, 16)[:, None]
c = np.linspace(0.0, 2.0 * np.pi, 16)[None, :]
wrapped = fields.wrap(r + 0.5 * c)
turns = fields.winding_index(fields.unwrap_branch_cut(wrapped))

rr = np.arange(32, dtype=np.float64)[:, None]
tt = np.arange(64, dtype=np.float64)[None, :]
gather = np.sin(2.0 * np.pi * (rr / 16.0 - (2.0 * tt) / 64.0))
sigma = fields.slope_field(gather, radius_smooth=2.0, angle_smooth=2.0, n_iter=8)
flat_c3 = fields.coherence_maps(np.sin(2.0 * np.pi * rr / 8.0) * np.ones((1, 32)))["ratio"]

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

## Docker

Build and run the self-contained C99 + Python test container (`Dockerfile`) without installing local compilers or `liblzma-dev`:

```bash
docker build -t vesuvius-accelerators:ci .
docker run --rm vesuvius-accelerators:ci pytest -q
```

## GPU Simulation with PantheonSim

In addition to CPU unit tests and Docker verification, GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs a `pantheonsim-gpu` job on [`pantheongpu/pantheonsim`](https://github.com/pantheongpu/pantheonsim) simulating an **NVIDIA B200** GPU on standard Ubuntu 24.04 runners:

- **Unmocked B200 telemetry & admission:** Verifies `nvidia-smi` reports `B200`, runs `python3 fleet/ram_budget.py --live`, and acquires/releases a live `BudgetGuard` reservation against simulated B200 VRAM counters.
- **CUDA spatial-core parity:** Compiles (`nvcc -cudart shared -arch=compute_80 -I.`) and runs a device kernel including [`native/vesuvius_spatial_core.h`](native/vesuvius_spatial_core.h) (`py_floordiv8`, `make_cell_key`, `lower_bound_i64`, and 27-cell spatial lookup), checking byte-exact GPU vs CPU output parity.

## Recorded benchmarks

![B200 memory budgets and co-scheduling profiles](results/ram-profiles.png)

### Kernel parity and rejected alternatives

Recorded on NVIDIA B200 comparing exact FP64 CPU [`join_native.c`](native/join_native.c) against CUDA `exact3` (`diff=0` on all outputs). Full rows are in [`results/kernel_and_screen_benchmarks.csv`](results/kernel_and_screen_benchmarks.csv).

| Benchmark | Status | Result | Baseline / Parity |
|---|---|---|---|
| CUDA `exact3` coherent | **Adopted** | 0.2304 ms kernel / 5.866 ms pinned e2e | 50.048 ms CPU (`217.2×` / `8.53×`), `diff=0` |
| CUDA `exact3` random | **Adopted** | 0.4931 ms kernel / 5.850 ms pinned e2e | 94.825 ms CPU (`192.3×` / `16.21×`), `diff=0` |
| Neighbor lookup (`PHerc0332`) | **Adopted** | Byte-identical | >1.4M queries vs Numba reference |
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

### Stage-2 tile screening (`fleet/tile_screen.py`)

Evaluated across 148 public replay sheets (`257,912` tile-depths, `49,406,710` Reader V5 pixels `≥ 0.35`) plus a 289-sheet calibration cohort:

| Preset | Cohort | Skipped tile-depths | Missed V5 px `≥ 0.35` | Notes |
|---|---|---:|---:|---|
| `direct20` (experimental) | 148 public replay sheets | `2,396` | **`0`** / `49,406,710` | No whole-tile halo; prefix-sum planner in `1.06 s` (`6.17×` faster than `6.55 s` baseline) |
| `aggressive` | 148 public replay sheets | `1,300` | `594` / `49,406,710` | Depth-scoped V3 gate |
| `safe` / `balanced` | 289-sheet calibration cohort | — | **`0`** / `97,577,622` | Calibration baseline with edge-aligned overlap halos |

Skipped coordinates are **SCREENED-NEGATIVE** (unknown, never dense-evaluated negative evidence). Additional memory profile and wrap-clamped follower tables live in [`results/ram_profiles.csv`](results/ram_profiles.csv), [`results/wrap_clamped_tracer.csv`](results/wrap_clamped_tracer.csv), and [`PROVENANCE.md`](PROVENANCE.md).

## Related Upstream Pull Requests

Companion upstream pull requests from this Vesuvius Challenge portfolio:

| Upstream PR | Scope |
|---|---|
| [`ScrollPrize/villa#3246`](https://github.com/ScrollPrize/villa/pull/3246) | Chunk-grouped Zarr intensity sampling and exact `uint8` histogram statistics |
| [`ScrollPrize/villa#3249`](https://github.com/ScrollPrize/villa/pull/3249) | Load WSM checkpoints with `weights_only=True` and `mmap=True` (`3.68×` lower peak RAM) |
| [`ScrollPrize/villa#3250`](https://github.com/ScrollPrize/villa/pull/3250) | WSM residue-aware Goldstein phase unwrapping and winding/UV geometry QA |
| [`DomRusso2/reader-v5#4`](https://github.com/DomRusso2/reader-v5/pull/4) | Exact 256-bin `uint8` histogram / `cv2.LUT` normalization for Reader V5 (backed by [Paper 13](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/13-numerical-reproducibility-of-papyrus-ink-maps.md)) |
| [`pytorch/xla#9779`](https://github.com/pytorch/xla/pull/9779) | Propagate `mat_mul_precision()` to transposed and backward convolutions |

## Scope, Limitations & Attribution

### Limitations & When Not to Use

- **When not to use this for GPU ink inference or high-throughput volume cutting:** Blackwell `tcgen05` GPU readers (`ten/`), packed-volume cutting, and grouped depth scheduling live in [`mh0pe/fast-ink-maps`](https://github.com/mh0pe/fast-ink-maps). Use this repository for CPU geometry/reference sampling, shared scan/surface I/O, offline RAM planning, and Stage-2 skip planning.
- **When not to use [`native/segments.py`](native/segments.py) on unvalidated network mounts:** The descriptor cache covers POSIX local file descriptors (`os.open` / `os.pread`) with synthetic concurrency tests. Shared NFS4 and S3 cache deployments need separate filesystem and lock validation in the target environment.
- **When not to use skipped tiles as negative labels or evidence:** Coordinates skipped by [`fleet/tile_screen.py`](fleet/tile_screen.py) are **`SCREENED-NEGATIVE`** (unmeasured off-depth `Reader V5` state), never dense negative evidence, and geometric overlap on calibration scrolls does not guarantee model recall on new scrolls.
- **When not to use B200/B300 memory fits unmodified on smaller-VRAM GPUs:** [`fleet/ram_budget.py`](fleet/ram_budget.py) constants were calibrated on NVIDIA B200 (`179 GiB` VRAM) `PHercMANB` `solo_full` jobs and apply directly to NVIDIA B300 (`≥ 288 GiB` HBM3e, with extra VRAM headroom); smaller-VRAM GPUs require re-calibration. `BudgetGuard` live admission requires Linux `/proc`, `flock`, and a single GPU reported by `nvidia-smi`.

### Prior Work & Data Attribution

- **Upstream readers & scan format:** Built to interoperate with **Reader V5** by **Domenico Russo** ([`DomRusso2/reader-v5`](https://github.com/DomRusso2/reader-v5); weights `CC BY-NC 4.0`, not bundled here), **Reader V3** by the **Vesuvius Challenge** ([`ScrollPrize/villa`](https://github.com/ScrollPrize/villa)), and **`vc-delta3d`** compressed `.vcd3d.zarr` archives. Related public fast-reader and single-fetch tools include [`inkrs`](https://github.com/praveenperera/inkrs) (praveenperera), [`sheetstream`](https://github.com/ricardokraft11/sheetstream) (Ricardo Macêdo), [`reader-v5-fast`](https://github.com/Ammar-S-Malik/reader-v5-fast) (Ammar S. Malik), and [`DomRusso2/reader-v5#3`](https://github.com/DomRusso2/reader-v5/pull/3).
- **Open-data & dataset citations:** No CT scans, ink maps, or model weights are included in this repository. Scroll-derived replay statistics follow the [Vesuvius Challenge Open Data](https://scrollprize.org/data) terms (**`CC BY-NC 4.0`**) and cite **EduceLab-Scrolls**: Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). *EduceLab-Scrolls: Verifiable Volumetric Computed Tomography Data of Unopened Herculaneum Papyri*. [`arXiv:2304.02084`](https://arxiv.org/abs/2304.02084).

## Contributing & Support

Issues and pull requests are welcome for bug fixes, portability improvements, and synthetic regression tests. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the full developer workflow (`>= 95%` coverage gate, Docker build, and PantheonSim GPU checks):

- **Synthetic fixtures only:** Keep all tests and bug reproductions self-contained with synthetic NumPy arrays or temporary byte files.
- **Protect scroll data and licenses:** Never include unpublished readings, coordinates from sealed or reserved scrolls, model checkpoint weights, private credentials/endpoints, or raw `CC BY-NC 4.0` scan slices/images in issues, commits, or pull requests.
- **Pre-submit check:** Run `make && OMP_NUM_THREADS=2 make test` and verify any documentation examples against actual CLI/Python output.

## License

MIT licensed. See [`LICENSE`](LICENSE) for full terms and [`PROVENANCE.md`](PROVENANCE.md) for the production and verification record.
