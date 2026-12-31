# Contributing to Vesuvius Accelerators

Contributions are welcome for portable C99/Python kernel improvements, cross-platform fixes, documentation clarity, and deterministic synthetic regression tests.

## Local Build & Test Suite

Install Python `>= 3.10`, a C99 compiler (`gcc` or `clang`), and optionally `liblzma-dev` and `fonts-dejavu-core`:

```bash
pip install -r requirements-test.txt Pillow tifffile pytest-cov
pip install -e .
make
OMP_NUM_THREADS=2 python -m pytest -q
```

To build without OpenMP, pass `make OPENMP=`.

## Coverage Requirement (`>= 95%`)

Pull requests are checked in CI with `pytest-cov` against [`.coveragerc`](.coveragerc) across `vesuvius_core`, `native`, `verda_fleet`, `join_unroll_opt`, and `results`, enforcing at least **95%** total statement coverage:

```bash
OMP_NUM_THREADS=2 python -m pytest --cov --cov-config=.coveragerc --cov-report=term-missing --cov-fail-under=95
```

Keep tests deterministic and offline:
- Mock external HTTP calls, `/proc`, or `nvidia-smi` counters rather than querying live remote endpoints or requiring physical GPUs in unit tests.
- Write temporary chart/file outputs into `tmp_path` so tracked `results/*.png` files stay clean.

## Docker Verification

You can build and run the full C99 + Python test environment inside Docker without local toolchain setup:

```bash
docker build -t vesuvius-accelerators:ci .
docker run --rm vesuvius-accelerators:ci pytest -q
```

## Simulated NVIDIA B200 Verification (PantheonSim)

GitHub Actions CI runs a dedicated `pantheonsim-gpu` job on [`pantheongpu/pantheonsim`](https://github.com/pantheongpu/pantheonsim) (`nvidia/b200`) to exercise:
1. Unmocked `nvidia-smi` B200 hardware discovery via `python3 verda_fleet/ram_budget.py --live` and `BudgetGuard.acquire(...)` / `release()`.
2. CUDA compilation and device execution (`nvcc -cudart shared -arch=compute_80 -I.`) of [`native/vesuvius_spatial_core.h`](native/vesuvius_spatial_core.h) cell-key and spatial-lookup primitives on the simulated B200 GPU.

## Data Hygiene & Licensing Rules

- **Synthetic fixtures only:** All tests, issues, and pull requests must use synthetic NumPy arrays or temporary byte buffers.
- **Never commit restricted or non-redistributable scroll material:** Do not include unpublished scroll readings, `PHerc. Paris 4` or `PHerc. 1447` coordinates, model checkpoint weights, private credentials/paths, or raw `CC BY-NC 4.0` scan images/volumes.
- By submitting a contribution, you agree that your code is licensed under the repository's [MIT License](LICENSE).
