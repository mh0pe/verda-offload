"""CPU tests for memory estimates and single-GPU admission."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

OFFLOAD_ROOT = Path(__file__).resolve().parents[1]
VERDA_FLEET = OFFLOAD_ROOT / "verda_fleet"
if str(VERDA_FLEET) not in sys.path:
    sys.path.insert(0, str(VERDA_FLEET))

import ram_budget as rb  # noqa: E402


def test_predict_vram_gib_modes_and_expandable_segments() -> None:
    both = rb.predict_vram_gib(
        job_kind="r1_r5",
        max_h=4224,
        max_w=4224,
        n_windows=64,
        total_grid_pts=10_000_000,
        gb_pool=16.0,
        nb5=16,
        nb3=32,
        ns=2,
        b10_ahead=4,
        md_ahead=8,
        only=(5, 3),
        twins=True,
        expandable_segments=False,
    )
    both_exp = rb.predict_vram_gib(
        job_kind="r1_r5",
        max_h=4224,
        max_w=4224,
        n_windows=64,
        total_grid_pts=10_000_000,
        gb_pool=16.0,
        nb5=16,
        nb3=32,
        ns=2,
        b10_ahead=4,
        md_ahead=8,
        only=(5, 3),
        twins=True,
        expandable_segments=True,
    )
    v3_only = rb.predict_vram_gib(
        job_kind="r1_r5",
        max_h=4224,
        max_w=4224,
        n_windows=64,
        total_grid_pts=10_000_000,
        gb_pool=16.0,
        nb5=16,
        nb3=32,
        ns=2,
        b10_ahead=4,
        md_ahead=8,
        only=(3,),
        twins=True,
        expandable_segments=True,
    )
    flat = rb.predict_vram_gib(
        job_kind="flatboi_0172",
        max_h=3840,
        max_w=3840,
        n_windows=48,
        gb_pool=24.0,
        md_ahead=8,
        total_grid_pts=999_999,
        twins=True,
        expandable_segments=True,
    )

    assert both["total_gib"] > both_exp["total_gib"]
    assert both_exp["frag"] <= 1.22
    assert both_exp["total_gib"] > v3_only["total_gib"]
    assert flat["v_pool"] == 0.0
    assert flat["v_md"] == 0.0
    assert flat["v_twins"] == 0.0
    assert flat["v_sheets"] == 0.0
    assert flat["total_gib"] > 0.0


def test_predict_host_gib_modes() -> None:
    normal = rb.predict_host_gib(
        job_kind="r1_r5",
        max_h=4224,
        max_w=4224,
        md_ahead=8,
        total_grid_pts=20_000_000,
        scan_memory_gb=4.0,
    )
    assert normal["r_base"] == 10.5
    assert normal["r_pinned"] > 0.0
    assert normal["r_shm"] > 0.0
    assert normal["r_sheets"] > 0.0
    assert normal["total_gib"] == pytest.approx(
        normal["raw_total_gib"] * rb.HOST_SAFETY_FACTOR, rel=1e-3
    )

    flat1 = rb.predict_host_gib(
        job_kind="flatboi_0172",
        max_h=3840,
        max_w=3840,
        md_ahead=8,
        flatboi_shape=(32, 1024, 1024),
        prefetch_next_flatboi=False,
    )
    flat2 = rb.predict_host_gib(
        job_kind="flatboi_0172",
        max_h=3840,
        max_w=3840,
        md_ahead=8,
        flatboi_shape=(32, 1024, 1024),
        prefetch_next_flatboi=True,
    )
    assert flat1["r_pinned"] == 0.0
    assert flat2["r_flatboi"] == pytest.approx(flat1["r_flatboi"] * 2.0, abs=1e-3)


def test_b200_calibration_conservative_within_5pct() -> None:
    manb_spec = {
        "job_kind": "closegaps",
        "max_h": 4224,
        "max_w": 4224,
        "n_windows": 3075,
        "total_grid_pts": 94_610_335,
        "only": (5, 3),
        "twins": True,
        "scan_memory_gb": 0.0,
        "expandable_segments": False,
    }
    pred = rb.predict_job(manb_spec, rb.PROFILES["solo_full"], explicit_gb=24.0)
    actual_vram = 96.68
    actual_host = 39.78

    err_vram = (pred["pred_vram_gib"] - actual_vram) / actual_vram
    err_host = (pred["pred_host_gib"] - actual_host) / actual_host

    assert 0.0 <= err_vram <= 0.05, f"VRAM error {err_vram:+.2%} outside [0%, +5%]"
    assert 0.0 <= err_host <= 0.05, f"Host error {err_host:+.2%} outside [0%, +5%]"
    assert pred["pred_vram_gib"] == pytest.approx(98.025, abs=0.05)
    assert pred["pred_host_gib"] == pytest.approx(40.483, abs=0.05)


def test_recommend_gb_pool() -> None:
    assert rb.recommend_gb_pool("flatboi_0172", 4224, 4224, 100, "solo_full") == 0.0
    assert rb.recommend_gb_pool("r1_r5", 4224, 4224, 100, "solo_full", explicit_gb=20.0) == 20.0
    assert rb.recommend_gb_pool("r1_r5", 2048, 2048, 200, "solo_full") == 6.0
    assert rb.recommend_gb_pool("r1_r5", 4224, 4224, 40, "solo_full") == 6.0
    assert rb.recommend_gb_pool("r1_r5", 4224, 4224, 200, "cosched_tight") == 12.0
    assert rb.recommend_gb_pool("r1_r5", 4224, 4224, 200, "solo_full") == 16.0


def test_budget_guard_admission_fallback_reap_and_release(tmp_path: Path) -> None:
    lock_path = str(tmp_path / "budget.lock")
    ledger_path = str(tmp_path / "ledger.json")

    job_spec = {
        "job_kind": "r1_r5",
        "max_h": 4224,
        "max_w": 4224,
        "n_windows": 200,
        "total_grid_pts": 10_000_000,
        "only": (5, 3),
        "twins": True,
        "scan_memory_gb": 2.0,
        "expandable_segments": True,
    }
    solo_pred = rb.predict_job(job_spec, rb.PROFILES["solo_full"])
    tiny_pred = rb.predict_job(job_spec, rb.PROFILES["tiny"])

    # Use a live peer PID distinct from os.getpid() (spawning a helper process when
    # pytest itself is PID 1 inside a container) plus a guaranteed dead PID.
    peer_proc = None
    live_peer_pid = os.getppid()
    if live_peer_pid <= 0 or live_peer_pid == os.getpid() or not os.path.exists(f"/proc/{live_peer_pid}"):
        peer_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        live_peer_pid = peer_proc.pid
    dead_pid = 9999999
    while os.path.exists(f"/proc/{dead_pid}"):
        dead_pid += 1

    try:
        # Peer reserves enough pending VRAM so solo_full does NOT fit, while tiny DOES fit.
        total_free_vram = 120.0
        vram_reserve = 16.0
        target_eff_vram = tiny_pred["pred_vram_gib"] + 2.0
        assert target_eff_vram < solo_pred["pred_vram_gib"]
        peer_pending_vram = total_free_vram - vram_reserve - target_eff_vram

        seed_ledger = {
            str(live_peer_pid): {
                "job_id": "peer-active",
                "profile": "solo_full",
                "pred_vram_gib": peer_pending_vram,
                "pred_host_gib": 5.0,
                "ts": 1.0,
            },
            str(dead_pid): {
                "job_id": "peer-dead",
                "profile": "solo_full",
                "pred_vram_gib": 999.0,
                "pred_host_gib": 999.0,
                "ts": 0.0,
            },
        }
        with open(ledger_path, "w", encoding="utf-8") as f:
            json.dump(seed_ledger, f)

        fake_live = {
            "gpu_total_gib": 180.0,
            "gpu_used_gib": 60.0,
            "gpu_free_gib": total_free_vram,
            "host_total_gib": 256.0,
            "host_avail_gib": 200.0,
            "compute_apps_gib": {},
        }

        guard = rb.BudgetGuard("test-job", lock_path=lock_path, ledger_path=ledger_path)
        with mock.patch.object(rb, "probe_live", return_value=fake_live), mock.patch.object(
            rb, "_read_proc_rss_gib", return_value=0.0
        ):
            prof, pred = guard.acquire(
                job_spec,
                vram_reserve_gib=vram_reserve,
                host_reserve_gib=24.0,
                timeout_s=5.0,
            )

        assert prof["name"] == "tiny"
        assert pred["pred_vram_gib"] <= target_eff_vram

        after_acquire = json.loads(Path(ledger_path).read_text(encoding="utf-8"))
        assert str(dead_pid) not in after_acquire
        assert str(live_peer_pid) in after_acquire
        assert str(os.getpid()) in after_acquire
        assert after_acquire[str(os.getpid())]["job_id"] == "test-job"

        guard.release()
        after_release = json.loads(Path(ledger_path).read_text(encoding="utf-8"))
        assert str(os.getpid()) not in after_release
        assert str(live_peer_pid) in after_release
    finally:
        if peer_proc is not None:
            peer_proc.terminate()
            peer_proc.wait(timeout=5)



def test_default_cli_uses_no_local_job_files_or_gpu(capsys):
    with mock.patch.object(sys, "argv", ["ram_budget.py"]), mock.patch.object(
        rb, "probe_live", side_effect=AssertionError("unexpected GPU probe")
    ):
        assert rb.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["pred_vram_gib"] == 98.025
    assert result["pred_host_gib"] == 40.483


def test_multiple_visible_gpus_are_ambiguous():
    report = mock.Mock(returncode=0, stdout="40960,0,40960\n40960,0,40960\n")
    with mock.patch.object(rb.subprocess, "run", return_value=report):
        assert rb.probe_live()["gpu_total_gib"] == 0


def test_malformed_ledger_does_not_admit_jobs(tmp_path):
    ledger = tmp_path / "reservations.json"
    ledger.write_text("{")
    guard = rb.BudgetGuard("test", str(tmp_path / "lock"), str(ledger))
    with pytest.raises(ValueError):
        guard.acquire({}, timeout_s=0)
    assert ledger.read_text() == "{"


def test_job_cli(tmp_path, capsys):
    job = dict(max_w=900, max_h=800, n_windows=5, total_grid_pts=200)
    path = tmp_path / "job.json"
    path.write_text(json.dumps(job))
    with mock.patch.object(sys, "argv", ["ram_budget.py", "--job", str(path), "--profile", "tiny"]):
        assert rb.main() == 0
    assert json.loads(capsys.readouterr().out) == rb.predict_job(job, rb.PROFILES["tiny"])
