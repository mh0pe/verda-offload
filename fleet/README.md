# Memory budgeting and tile screening

## Estimate memory before drawing ink maps

`ram_budget.py` estimates peak GPU memory and host RAM for a windowed V3/V5 ink-mapping job. Its four profiles vary batch size, concurrent streams and read-ahead. The program estimates memory for the profile you select. It does not run an ink reader.

### Run the estimator

Use Python 3.10 or later on Linux. From the repository root, run the following commands.

```bash
# Repeat the reference calculation offline.
python3 fleet/ram_budget.py
```

Expected output:

```json
{
  "profile": {
    "name": "solo_full",
    "nb5": 16,
    "nb3": 32,
    "ns": 2,
    "b10_ahead": 4,
    "md_ahead": 8,
    "gb_pool": 24.0
  },
  "gb_pool": 24.0,
  "vram": {
    "v_base": 3.0,
    "v_pool": 22.352,
    "v_graphs": 21.888,
    "v_warmup": 10.944,
    "v_win": 1.695,
    "n_live_wins": 9.0,
    "v_save_y": 1.595,
    "v_md": 1.87,
    "frag": 1.375,
    "v_default_pool": 32.852,
    "v_twins": 7.45,
    "v_sheets": 4.934,
    "raw_total_gib": 92.476,
    "safety_factor": 1.06,
    "total_gib": 98.025
  },
  "host": {
    "r_base": 10.5,
    "r_pinned": 22.4,
    "r_shm": 0.0,
    "r_sheets": 4.934,
    "r_flatboi": 0.0,
    "raw_total_gib": 37.834,
    "safety_factor": 1.07,
    "total_gib": 40.483
  },
  "pred_vram_gib": 98.025,
  "pred_host_gib": 40.483
}
```

Try your own geometry and a smaller profile:

```bash
printf '%s\n' '{"job_kind":"r1_r5","max_h":2048,"max_w":2048,"n_windows":40,"total_grid_pts":5000000,"only":[5,3],"expandable_segments":false}' > job.json
python3 fleet/ram_budget.py --job job.json --profile tiny --pool-gb 6
```

Expected output:

```json
{
  "profile": {
    "name": "tiny",
    "nb5": 4,
    "nb3": 8,
    "ns": 1,
    "b10_ahead": 2,
    "md_ahead": 2,
    "gb_pool": 6.0
  },
  "gb_pool": 6.0,
  "vram": {
    "v_base": 3.0,
    "v_pool": 5.588,
    "v_graphs": 2.736,
    "v_warmup": 2.736,
    "v_win": 0.398,
    "n_live_wins": 7.0,
    "v_save_y": 0.375,
    "v_md": 0.449,
    "frag": 1.255,
    "v_default_pool": 6.313,
    "v_twins": 0.312,
    "v_sheets": 0.261,
    "raw_total_gib": 18.21,
    "safety_factor": 1.06,
    "total_gib": 19.302
  },
  "host": {
    "r_base": 10.5,
    "r_pinned": 1.316,
    "r_shm": 0.0,
    "r_sheets": 0.261,
    "r_flatboi": 0.0,
    "raw_total_gib": 12.077,
    "safety_factor": 1.07,
    "total_gib": 12.923
  },
  "pred_vram_gib": 19.302,
  "pred_host_gib": 12.923
}
```

The CLI uses the standard library. It needs neither PyTorch nor a CUDA device for predictions. The optional `inspect_r1r5_tar` Python helper uses NumPy with local sheet archives. Use `--live` separately to query local counters via `nvidia-smi` and Linux `/proc`.

### B200 profiles (`PHercMANB`, 3,075 windows, 4,224 × 4,224, 94.6M grid pts)

Effective B200 VRAM cap is `163.06 GiB` (`179.06 GiB` minus `16 GiB` reserve). These B200 (`179 GiB` VRAM) memory and worker co-scheduling fits apply directly to NVIDIA B300 (`≥ 288 GiB` HBM3e, with extra VRAM headroom), while smaller-VRAM GPUs require re-calibration. Full table in [`../results/ram_profiles.csv`](../results/ram_profiles.csv) and [`../results/ram-profiles.png`](../results/ram-profiles.png).

| Profile | Mode | `exp_seg` | Pool (GB) | `scan_mem` | Pred VRAM (GiB) | Actual VRAM (GiB) | Pred Host (GiB) | Actual Host (GiB) | Max workers |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `solo_full` | cal | false | 24 | 0 | 98.025 | 96.680 (+1.39%) | 40.483 | 39.780 (+1.77%) | 1 |
| `solo_full` | prod | true | 16 | 4 | 87.052 | — | 44.469 | — | 1 |
| `cosched_high` | prod | true | 12 | 4 | 62.935 | — | 32.485 | — | 2 |
| `cosched_tight` | prod | true | 12 | 4 | 57.134 | — | 32.485 | — | 2 |
| `tiny` | prod | true | 12 | 4 | 52.142 | — | 26.493 | — | 3 |

The same `solo_full` calibration job supplied the fit and the check. Before relying on these estimates elsewhere, compare them with measured peaks for your own jobs.

### Coordinate workers on one machine

`BudgetGuard` is an optional advisory reservation mechanism. It checks the profiles in descending order and returns the first one that fits. Pass the returned settings to your runner. The guard never launches a process.

```python
from fleet.ram_budget import BudgetGuard

job = dict(max_h=2048, max_w=2048, n_windows=40, total_grid_pts=5_000_000)
guard = BudgetGuard("local-example")
try:
    profile, estimate = guard.acquire(job, timeout_s=30)
    print(profile, estimate["pred_vram_gib"])
    # Run the job here while this worker holds its reservation.
finally:
    guard.release()
```

Use one worker process per job, one GPU reported by `nvidia-smi`, and the same user and state directory for all participating workers. The lock and reservation ledger live in the user's runtime directory or local cache. Workers need a common view of process IDs and a filesystem supporting `flock`. The guard reserves an extra 16 GiB on the GPU and 24 GiB on the host by default.

## Stage-2 tile screening (`tile_screen.py`)

`tile_screen.py` plans coarse-to-fine off-depth Reader V5 tile skips from Stage-1 full-coverage maps (Reader V3 across all five depths plus Reader V5 at depth 0):

- Uses exact quarter-resolution output-footprint overlap for halo dilation so edge-aligned terminal tiles never omit a contributing neighbor.
- Includes `direct20` (`thr=0.20`, `halo_tiles=0`, computed via disjoint-strip prefix sums): on 148 public replay sheets (`257,912` tile-depths, `49,406,710` V5 pixels `≥ 0.35`), it skipped `2,396` tile-depths, missed `0` pixels, and planned in `1.06 s` (`6.17×` faster than `6.55 s`).
- By contrast, `aggressive` (depth-scoped V3 gate) skipped `1,300` tile-depths and missed `594` pixels on the same replay cohort.
- On 289 calibration sheets, `safe` and `balanced` missed `0 / 97,577,622` V5 pixels `≥ 0.35`.

Skipped coordinates are marked **SCREENED-NEGATIVE** (unknown, never dense-evaluated negative evidence).

For the CPU tests, install pytest and run `python3 -m pytest -q tests/test_ram_budget.py tests/test_tile_screen.py`.
