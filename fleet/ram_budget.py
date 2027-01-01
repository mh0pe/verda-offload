#!/usr/bin/env python3
"""Calibrated GPU VRAM & Host RAM predictor + PID-tracked coscheduling admission controller.

Dependency-light (stdlib + optional numpy). Does NOT import torch or create a CUDA context
during prediction or admission checks.

Memory and worker co-scheduling fits were calibrated on NVIDIA B200 (179 GiB VRAM) and apply
directly to NVIDIA B300 (>= 288 GiB HBM3e, with extra VRAM headroom). Smaller-VRAM GPUs
require re-calibration before relying on these estimates.
"""
from __future__ import annotations

import argparse
import atexit
import fcntl
import io
import json
import os
import subprocess
import tarfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

GIB = float(1024 ** 3)
# Share reservations only among cooperating jobs of the same user on this machine.
_STATE = os.path.join(
    os.environ.get("XDG_RUNTIME_DIR") or os.path.expanduser("~/.cache"),
    "ink-map-budget", os.uname().nodename,
)
LOCK_PATH = os.path.join(_STATE, "budget.lock")
LEDGER_PATH = os.path.join(_STATE, "reservations.json")
VRAM_SAFETY_FACTOR = 1.06
HOST_SAFETY_FACTOR = 1.07

PROFILES: Dict[str, Dict[str, Any]] = {
    "solo_full":     {"name": "solo_full",     "nb5": 16, "nb3": 32, "ns": 2, "b10_ahead": 4, "md_ahead": 8},
    "cosched_high":  {"name": "cosched_high",  "nb5": 8,  "nb3": 16, "ns": 2, "b10_ahead": 2, "md_ahead": 4},
    "cosched_tight": {"name": "cosched_tight", "nb5": 8,  "nb3": 16, "ns": 1, "b10_ahead": 2, "md_ahead": 4},
    "tiny":          {"name": "tiny",          "nb5": 4,  "nb3": 8,  "ns": 1, "b10_ahead": 2, "md_ahead": 2},
}

DEFAULT_PROFILE_ORDER = ("solo_full", "cosched_high", "cosched_tight", "tiny")


def recommend_gb_pool(
    job_kind: str,
    max_h: int,
    max_w: int,
    n_windows: int,
    profile_name: str,
    explicit_gb: Optional[float] = None,
) -> float:
    if job_kind == "flatboi_0172":
        return 0.0
    if explicit_gb is not None:
        return float(explicit_gb)
    if max(int(max_h), int(max_w)) <= 2560 or int(n_windows) <= 60:
        return 6.0
    if profile_name in ("cosched_high", "cosched_tight", "tiny"):
        return 12.0
    return 16.0


def _is_expandable_segments(expandable_segments: Optional[bool]) -> bool:
    if expandable_segments is not None:
        return bool(expandable_segments)
    conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    return "expandable_segments:true" in conf.lower()


def predict_vram_gib(
    job_kind: str,
    max_h: int = 4224,
    max_w: int = 4224,
    n_windows: int = 1,
    total_grid_pts: int = 0,
    gb_pool: float = 0.0,
    nb5: int = 16,
    nb3: int = 32,
    ns: int = 2,
    b10_ahead: int = 4,
    md_ahead: int = 8,
    only: Sequence[int] = (5, 3),
    twins: bool = True,
    n_rim_windows: Optional[int] = None,
    expandable_segments: Optional[bool] = None,
) -> Dict[str, float]:
    only_set = set(int(x) for x in only)
    max_h = max(1, int(max_h))
    max_w = max(1, int(max_w))
    n_windows = max(1, int(n_windows))
    total_grid_pts = max(0, int(total_grid_pts))
    gb_pool = max(0.0, float(gb_pool))
    nb5 = max(0, int(nb5))
    nb3 = max(0, int(nb3))
    ns = max(1, int(ns))
    b10_ahead = max(1, int(b10_ahead))
    md_ahead = max(0, int(md_ahead))
    if job_kind == "flatboi_0172":
        gb_pool = 0.0
        md_ahead = 0
        total_grid_pts = 0
        twins = False

    v_base = 3.0 if 5 in only_set else 2.0
    v_pool = 0.93132257 * gb_pool
    v_graph_unit = (0.58 * nb5 if 5 in only_set else 0.0) + (0.052 * nb3 if 3 in only_set else 0.0)
    v_graphs = ns * v_graph_unit
    v_warmup = v_graph_unit

    px = float(max_h) * float(max_w)
    if 5 in only_set and 3 in only_set:
        bytes_per_px = 80 + 22
    elif 5 in only_set:
        bytes_per_px = 48 + 22
    else:
        bytes_per_px = 32 + 22

    v_win = (px * bytes_per_px) / GIB
    n_live_wins = min(n_windows, b10_ahead + 5)
    v_save_y = min(3, n_windows) * (px * 32.0) / GIB
    v_md = (min(2, md_ahead) * px * 37.0) / GIB + 0.08 * md_ahead if md_ahead > 0 else 0.0

    exp_seg = _is_expandable_segments(expandable_segments)
    frag_cap = 1.22 if exp_seg else 1.45
    frag = min(frag_cap, 1.15 + 0.015 * (md_ahead + b10_ahead + 3))

    v_live = v_win * n_live_wins
    v_default_pool = max(v_warmup, v_live + v_save_y + v_md) * frag + (
        0.65 * v_warmup if v_live > v_warmup else 0.0
    )

    if not twins:
        v_twins = 0.0
    else:
        twins_cap = 7.45 if (5 in only_set and 3 in only_set) else 3.73
        eff_win_for_twins = n_windows if n_rim_windows is None else max(1, int(n_rim_windows))
        v_twins = min(twins_cap, 0.008 * max(0, eff_win_for_twins - 1))

    v_sheets = (total_grid_pts * 56.0) / GIB
    raw_total = v_base + v_pool + v_graphs + v_default_pool + v_twins + v_sheets
    total = raw_total * VRAM_SAFETY_FACTOR

    return {
        "v_base": round(v_base, 3),
        "v_pool": round(v_pool, 3),
        "v_graphs": round(v_graphs, 3),
        "v_warmup": round(v_warmup, 3),
        "v_win": round(v_win, 3),
        "n_live_wins": float(n_live_wins),
        "v_save_y": round(v_save_y, 3),
        "v_md": round(v_md, 3),
        "frag": round(frag, 4),
        "v_default_pool": round(v_default_pool, 3),
        "v_twins": round(v_twins, 3),
        "v_sheets": round(v_sheets, 3),
        "raw_total_gib": round(raw_total, 3),
        "safety_factor": VRAM_SAFETY_FACTOR,
        "total_gib": round(total, 3),
    }


def predict_host_gib(
    job_kind: str,
    max_h: int = 4224,
    max_w: int = 4224,
    md_ahead: int = 8,
    total_grid_pts: int = 0,
    scan_memory_gb: float = 0.0,
    flatboi_shape: Tuple[int, int, int] = (0, 0, 0),
    prefetch_next_flatboi: bool = False,
) -> Dict[str, float]:
    r_base = 10.5
    max_h = max(1, int(max_h))
    max_w = max(1, int(max_w))
    md_ahead = max(0, int(md_ahead))
    total_grid_pts = max(0, int(total_grid_pts))
    scan_memory_gb = max(0.0, float(scan_memory_gb))

    if job_kind == "flatboi_0172":
        r_pinned = 0.0
    else:
        peak_blocks_gb = max(0.5, 2.8 * (float(max_h) * float(max_w)) / (4224.0 * 4224.0))
        r_pinned = md_ahead * peak_blocks_gb

    r_shm = 0.93132257 * scan_memory_gb
    r_sheets = (total_grid_pts * 56.0) / GIB
    fh, fw, fd = (int(x) for x in flatboi_shape)
    r_flatboi = (fh * fw * fd) / GIB * (2.0 if prefetch_next_flatboi else 1.0)
    raw_total = r_base + r_pinned + r_shm + r_sheets + r_flatboi
    total = raw_total * HOST_SAFETY_FACTOR

    return {
        "r_base": round(r_base, 3),
        "r_pinned": round(r_pinned, 3),
        "r_shm": round(r_shm, 3),
        "r_sheets": round(r_sheets, 3),
        "r_flatboi": round(r_flatboi, 3),
        "raw_total_gib": round(raw_total, 3),
        "safety_factor": HOST_SAFETY_FACTOR,
        "total_gib": round(total, 3),
    }


def predict_job(job_spec: Dict[str, Any], profile: Dict[str, Any], explicit_gb: Optional[float] = None) -> Dict[str, Any]:
    job_kind = str(job_spec.get("job_kind", "r1_r5"))
    max_h = int(job_spec.get("max_h", 4224))
    max_w = int(job_spec.get("max_w", 4224))
    n_windows = int(job_spec.get("n_windows", 1))
    total_grid_pts = int(job_spec.get("total_grid_pts", 0))
    only = tuple(job_spec.get("only", (5, 3)))
    twins = bool(job_spec.get("twins", job_kind != "flatboi_0172" and n_windows > 1))
    n_rim_windows = job_spec.get("n_rim_windows")
    scan_memory_gb = float(job_spec.get("scan_memory_gb", 0.0))
    flatboi_shape = tuple(job_spec.get("flatboi_shape", (0, 0, 0)))
    prefetch_next_flatboi = bool(job_spec.get("prefetch_next_flatboi", False))
    expandable_segments = job_spec.get("expandable_segments")

    gb_pool = recommend_gb_pool(job_kind, max_h, max_w, n_windows, profile["name"], explicit_gb=explicit_gb)
    vram = predict_vram_gib(
        job_kind=job_kind,
        max_h=max_h,
        max_w=max_w,
        n_windows=n_windows,
        total_grid_pts=total_grid_pts,
        gb_pool=gb_pool,
        nb5=profile["nb5"],
        nb3=profile["nb3"],
        ns=profile["ns"],
        b10_ahead=profile["b10_ahead"],
        md_ahead=0 if job_kind == "flatboi_0172" else profile["md_ahead"],
        only=only,
        twins=twins,
        n_rim_windows=n_rim_windows,
        expandable_segments=expandable_segments,
    )
    host = predict_host_gib(
        job_kind=job_kind,
        max_h=max_h,
        max_w=max_w,
        md_ahead=0 if job_kind == "flatboi_0172" else profile["md_ahead"],
        total_grid_pts=total_grid_pts,
        scan_memory_gb=scan_memory_gb,
        flatboi_shape=flatboi_shape,  # type: ignore[arg-type]
        prefetch_next_flatboi=prefetch_next_flatboi,
    )
    return {
        "profile": dict(profile, gb_pool=gb_pool),
        "gb_pool": gb_pool,
        "vram": vram,
        "host": host,
        "pred_vram_gib": vram["total_gib"],
        "pred_host_gib": host["total_gib"],
    }


def _read_proc_rss_gib(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except OSError:
        pass
    return 0.0


def _query_compute_apps_gib() -> Dict[int, float]:
    out: Dict[int, float] = {}
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode == 0:
            for line in r.stdout.splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2 and parts[0].isdigit():
                    try:
                        out[int(parts[0])] = float(parts[1]) / 1024.0
                    except ValueError:
                        pass
    except Exception:
        pass
    return out


def probe_live() -> Dict[str, Any]:
    gpu_total = gpu_used = gpu_free = 0.0
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode == 0:
            rows = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
            # A process total across cards cannot be charged to one selected GPU.
            first = rows[0] if len(rows) == 1 else ""
            if first:
                vals = [float(x.strip()) / 1024.0 for x in first.split(",")[:3]]
                gpu_total, gpu_used, gpu_free = vals[0], vals[1], vals[2]
    except Exception:
        pass

    mem_total = mem_avail = 0.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    mem_total = int(line.split()[1]) / (1024.0 * 1024.0)
                elif line.startswith("MemAvailable:"):
                    mem_avail = int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass

    return {
        "gpu_total_gib": round(gpu_total, 3),
        "gpu_used_gib": round(gpu_used, 3),
        "gpu_free_gib": round(gpu_free, 3),
        "host_total_gib": round(mem_total, 3),
        "host_avail_gib": round(mem_avail, 3),
        "compute_apps_gib": _query_compute_apps_gib(),
    }


def _load_ledger_unlocked(ledger_path: str = LEDGER_PATH) -> Dict[str, Dict[str, Any]]:
    try:
        with open(ledger_path, "r", encoding="utf-8") as f:
            d = json.load(f)
            if not isinstance(d, dict):
                raise ValueError("Expected an object in the reservations ledger")
            return d
    except FileNotFoundError:
        return {}


def _save_ledger_unlocked(ledger: Dict[str, Dict[str, Any]], ledger_path: str = LEDGER_PATH) -> None:
    tmp = f"{ledger_path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)
    os.replace(tmp, ledger_path)


def _reap_dead_unlocked(ledger: Dict[str, Dict[str, Any]]) -> bool:
    dead = [k for k in list(ledger.keys()) if not k.isdigit() or not os.path.exists(f"/proc/{k}")]
    for k in dead:
        ledger.pop(k, None)
    return bool(dead)


class BudgetGuard:
    """PID-tracked GPU VRAM + Host RAM admission controller using flock."""

    def __init__(self, job_id: str, lock_path: str = LOCK_PATH, ledger_path: str = LEDGER_PATH):
        self.job_id = str(job_id)
        self.lock_path = lock_path
        self.ledger_path = ledger_path
        self.pid_key = str(os.getpid())
        self._held = False
        atexit.register(self.release)

    def _log(self, msg: str) -> None:
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        print(f"[{ts}] [BUDGET:{self.job_id}] {msg}", flush=True)

    def acquire(
        self,
        job_spec: Dict[str, Any],
        preferred_profiles: Sequence[str] = DEFAULT_PROFILE_ORDER,
        explicit_gb: Optional[float] = None,
        vram_reserve_gib: float = 16.0,
        host_reserve_gib: float = 24.0,
        timeout_s: float = 3600.0,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if self._held or self.pid_key != str(os.getpid()):
            raise RuntimeError("Create one guard in each worker and release it before reuse")
        t0 = time.time()
        last_log = 0.0
        prof_names = [p for p in preferred_profiles if p in PROFILES]
        if not prof_names:
            raise ValueError(f"No valid profiles in {preferred_profiles!r}")

        while True:
            os.makedirs(os.path.dirname(self.lock_path) or ".", mode=0o700, exist_ok=True)
            with open(self.lock_path, "a+") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    ledger = _load_ledger_unlocked(self.ledger_path)
                    changed = _reap_dead_unlocked(ledger)
                    if self.pid_key in ledger:
                        raise RuntimeError("This process already holds a reservation")
                    live = probe_live()
                    if live["gpu_total_gib"] <= 0 or live["host_total_gib"] <= 0:
                        raise RuntimeError("Admission requires one GPU reported by nvidia-smi and Linux /proc")

                    apps = live["compute_apps_gib"]

                    pending_vram = 0.0
                    pending_host = 0.0
                    for pk, res in ledger.items():
                        pid = int(pk)
                        if pid == os.getpid():
                            continue
                        pv = float(res.get("pred_vram_gib", 0.0))
                        ph = float(res.get("pred_host_gib", 0.0))
                        pending_vram += max(0.0, pv - apps.get(pid, 0.0))
                        pending_host += max(0.0, ph - _read_proc_rss_gib(pid))

                    eff_free_vram = live["gpu_free_gib"] - pending_vram - float(vram_reserve_gib)
                    eff_free_host = live["host_avail_gib"] - pending_host - float(host_reserve_gib)

                    chosen_pred: Optional[Dict[str, Any]] = None
                    cands = []
                    for pname in prof_names:
                        pred = predict_job(job_spec, PROFILES[pname], explicit_gb=explicit_gb)
                        cands.append((pname, pred["pred_vram_gib"], pred["pred_host_gib"]))
                        if pred["pred_vram_gib"] <= eff_free_vram and pred["pred_host_gib"] <= eff_free_host:
                            chosen_pred = pred
                            break

                    if chosen_pred is not None:
                        ledger[self.pid_key] = {
                            "job_id": self.job_id,
                            "profile": chosen_pred["profile"]["name"],
                            "pred_vram_gib": chosen_pred["pred_vram_gib"],
                            "pred_host_gib": chosen_pred["pred_host_gib"],
                            "ts": time.time(),
                        }
                        _save_ledger_unlocked(ledger, self.ledger_path)
                        self._held = True
                        self._log(
                            f"ADMIT profile={chosen_pred['profile']['name']} "
                            f"pred_vram={chosen_pred['pred_vram_gib']:.2f}GiB pred_host={chosen_pred['pred_host_gib']:.2f}GiB "
                            f"gb={chosen_pred['gb_pool']} "
                            f"(live_free_vram={live['gpu_free_gib']:.2f} pend_vram={pending_vram:.2f} eff_vram={eff_free_vram:.2f}; "
                            f"live_avail_host={live['host_avail_gib']:.2f} pend_host={pending_host:.2f} eff_host={eff_free_host:.2f})"
                        )
                        return chosen_pred["profile"], chosen_pred

                    if changed:
                        _save_ledger_unlocked(ledger, self.ledger_path)
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

            now = time.time()
            if now - t0 >= float(timeout_s):
                raise TimeoutError(
                    f"BudgetGuard timeout ({timeout_s}s) waiting for {self.job_id}: "
                    f"eff_vram={eff_free_vram:.2f}GiB eff_host={eff_free_host:.2f}GiB cands={cands}"
                )
            if now - last_log >= 30.0:
                last_log = now
                self._log(
                    f"WAIT eff_vram={eff_free_vram:.2f}GiB eff_host={eff_free_host:.2f}GiB "
                    f"(live_free={live['gpu_free_gib']:.2f}, pend_vram={pending_vram:.2f}, reserve={vram_reserve_gib:.1f}) "
                    f"need_min={cands[-1][1]:.2f}GiB/{cands[-1][2]:.2f}GiB"
                )
            time.sleep(5.0)

    def release(self) -> None:
        if not self._held or self.pid_key != str(os.getpid()):
            return
        try:
            with open(self.lock_path, "a+") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    ledger = _load_ledger_unlocked(self.ledger_path)
                    removed = ledger.pop(self.pid_key, None) is not None
                    reaped = _reap_dead_unlocked(ledger)
                    if removed or reaped:
                        _save_ledger_unlocked(ledger, self.ledger_path)
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        self._held = False


def inspect_r1r5_tar(tar_path: str) -> Dict[str, Any]:
    import numpy as np

    with tarfile.open(tar_path) as tf:
        ms = [m for m in tf.getmembers() if m.name.endswith("manifest.json")]
        if not ms:
            raise ValueError(f"no manifest.json in {tar_path}")
        manifest = json.load(tf.extractfile(ms[0]))
        npzs = [m for m in tf.getmembers() if m.name.endswith(".npz")]
        depths = [int(x) for x in manifest.get("depths", [0, -4, 4, -8, 8])]
        n_depths = max(1, len(depths))
        max_h = 0
        max_w = 0
        total_grid_pts = 0
        n_win_total = 0
        for mm in npzs:
            raw = tf.extractfile(mm).read()
            z = np.load(io.BytesIO(raw))
            sh = z["z"].shape
            sv = float(z["step_vox"]) if "step_vox" in z.files else 8.0
            stride = max(1, int(round(8.0 / sv))) if sv < 6.0 else 1
            gh = max(1, (sh[0] + stride - 1) // stride)
            gw = max(1, (sh[1] + stride - 1) // stride)
            total_grid_pts += gh * gw
            px_h = min(4224, gh * 8)
            px_w = min(4224, gw * 8)
            max_h = max(max_h, px_h)
            max_w = max(max_w, px_w)
            ny = max(1, (gh * 8 + 3839) // 3840)
            nx = max(1, (gw * 8 + 3839) // 3840)
            n_win_total += ny * nx * n_depths
    vol_rel = manifest.get("zarr_url", "").replace(
        "https://vesuvius-challenge-open-data.s3.amazonaws.com/", ""
    ).rstrip("/")
    return {
        "job_id": manifest.get("job_id", os.path.basename(tar_path)[:-4]),
        "tar": os.path.basename(tar_path),
        "scroll": manifest.get("scroll", ""),
        "vol_rel": vol_rel,
        "job_kind": "r1_r5",
        "max_h": max_h or 512,
        "max_w": max_w or 512,
        "n_windows": max(1, n_win_total),
        "total_grid_pts": total_grid_pts,
        "n_surfs": len(npzs),
        "n_depths": n_depths,
        "only": (5, 3),
        "twins": n_win_total > n_depths,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Estimate host and GPU memory for one ink-map job.")
    parser.add_argument("--job", help="JSON job specification. Omit to reproduce the calibration calculation.")
    parser.add_argument("--profile", choices=DEFAULT_PROFILE_ORDER, default="solo_full")
    parser.add_argument("--pool-gb", type=float, help="Override the decimal GB reserved for the scan pool.")
    parser.add_argument("--live", action="store_true", help="Show local memory counters instead of an estimate.")
    args = parser.parse_args()
    if args.live:
        print(json.dumps(probe_live(), indent=2))
        return 0
    if args.job:
        with open(args.job, encoding="utf-8") as stream:
            job = json.load(stream)
        if not isinstance(job, dict):
            parser.error("the job must be a JSON object")
    else:
        job = dict(job_kind="closegaps", max_h=4224, max_w=4224, n_windows=3075,
                   total_grid_pts=94_610_335, only=(5, 3), twins=True,
                   scan_memory_gb=0.0, expandable_segments=False)
        if args.pool_gb is None:
            args.pool_gb = 24.0
    print(json.dumps(predict_job(job, PROFILES[args.profile], explicit_gb=args.pool_gb), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
