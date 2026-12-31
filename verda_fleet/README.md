# Estimate memory before drawing ink maps

`ram_budget.py` estimates peak GPU memory and host RAM for a windowed V3/V5 ink-mapping job. Its four profiles vary batch size, concurrent streams and read-ahead. The program estimates memory for the profile you select. It does not run an ink reader.

## Run the estimator

Use Python 3.10 or later on Linux. From the repository root, run the following commands.

```bash
# Repeat the reference calculation offline.
python3 verda_fleet/ram_budget.py

# Try your own geometry and a smaller profile.
printf '%s\n' '{"job_kind":"r1_r5","max_h":2048,"max_w":2048,"n_windows":40,"total_grid_pts":5000000,"only":[5,3],"expandable_segments":false}' > job.json
python3 verda_fleet/ram_budget.py --job job.json --profile tiny --pool-gb 6
```

The CLI uses the standard library. It needs neither PyTorch nor a CUDA device for predictions. The optional `inspect_r1r5_tar` Python helper uses NumPy with local sheet archives. Use `--live` separately to query local counters via `nvidia-smi` and Linux `/proc`.

Give the largest window height and width in pixels, total window count, total sheet grid points and enabled readers. The model assumes both readers by default. Specify whether the PyTorch allocator uses expandable segments. Otherwise the code reads `PYTORCH_CUDA_ALLOC_CONF`. The block pool argument uses decimal GB. Outputs `pred_vram_gib` and `pred_host_gib` use GiB.

## What the numbers mean

The reference calculation uses 3,075 windows up to 4,224 × 4,224 pixels, 94,610,335 grid points, the `solo_full` profile and a 24 GB block pool. It predicts 98.025 GiB on the GPU and 40.483 GiB on the host. The recorded B200 peaks were 96.680 and 39.780 GiB. The same job supplied the calibration and the check. Before relying on these estimates elsewhere, compare them with measured peaks for your own jobs.

## Coordinate workers on one machine

`BudgetGuard` is an optional advisory reservation mechanism. It checks the profiles in descending order and returns the first one that fits. Pass the returned settings to your runner. The guard never launches a process.

```python
from verda_fleet.ram_budget import BudgetGuard

job = dict(max_h=2048, max_w=2048, n_windows=40, total_grid_pts=5_000_000)
guard = BudgetGuard("local-example")
try:
    profile, estimate = guard.acquire(job, timeout_s=30)
    print(profile, estimate["pred_vram_gib"])
    # Run the job here while this worker holds its reservation.
finally:
    guard.release()
```

Use one worker process per job, one GPU reported by `nvidia-smi`, and the same user and state directory for all participating workers. The lock and reservation ledger live in the user's runtime directory or local cache. Workers need a common view of process IDs and a filesystem supporting `flock`. The guard reserves an extra 16 GiB on the GPU and 24 GiB on the host by default. Allow for jobs outside this mechanism, container limits and model uncertainty. These estimates cannot prevent every out-of-memory failure.

For the CPU tests, install pytest and run `python3 -m pytest -q tests/test_ram_budget.py`. The tests cover calibration arithmetic, live-counter simulations and ledger behavior. They do not run a GPU workload.
