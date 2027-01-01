"""Offline regression tests for descriptor ownership in the shared CT reader."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import random
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vesuvius_core import prefetch as ct


class TestSharedCTFiles(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.cache = ct._FdCache(max_fds=2)
        self.addCleanup(self.cache.close)

    def segment(self, i):
        path = self.root / f"{i}.seg"
        path.write_bytes(bytes([i]) * 4096)
        return str(path)

    def test_eviction_between_partial_reads(self):
        # Hold the first reader after three bytes. Churn enough descriptors to
        # reuse its number on the old implementation, without relying on timing.
        paths = [self.segment(i) for i in range(10)]
        started, resume = threading.Event(), threading.Event()

        def split(fd, size, pos):
            if pos == 0 and size == 32:
                prefix = os.pread(fd, 3, pos)
                started.set()
                self.assertTrue(resume.wait(15))
                return prefix
            return os.pread(fd, size, pos)

        with mock.patch.object(ct, "os", wraps=os) as io, ThreadPoolExecutor(1) as pool:
            io.O_RDONLY = os.O_RDONLY
            io.pread = split
            result = pool.submit(self.cache.pread, paths[0], 32, 0)
            try:
                self.assertTrue(started.wait(15))
                for i, path in enumerate(paths[1:], 1):
                    self.assertEqual(self.cache.pread(path, 4, 1), bytes([i]) * 4)
            finally:
                resume.set()
            self.assertEqual(result.result(), bytes(32))
        self.assertEqual(len(self.cache._fds), 2)

    def test_drop_and_close_wait_for_last_reader(self):
        path = self.segment(4)
        ready = threading.Barrier(3, timeout=15)
        resume = [threading.Event(), threading.Event()]
        held = []

        def pause(fd, size, pos):
            held.append(fd)
            ready.wait()
            self.assertTrue(resume[pos].wait(15))
            return os.pread(fd, size, pos)

        with mock.patch.object(ct, "os", wraps=os) as io, ThreadPoolExecutor(2) as pool:
            io.O_RDONLY = os.O_RDONLY
            io.pread = pause
            jobs = [pool.submit(self.cache.pread, path, 8, i) for i in range(2)]
            try:
                ready.wait()
                self.assertEqual(held[0], held[1])
                self.cache.drop(path)
                self.cache.close()
                resume[0].set()
                self.assertEqual(jobs[0].result(timeout=15), bytes([4]) * 8)
                os.fstat(held[0])  # still pinned by the second reader
            finally:
                for event in resume:
                    event.set()
            self.assertEqual(jobs[1].result(), bytes([4]) * 8)
        with self.assertRaises(OSError):
            os.fstat(held[0])
        self.cache.close()

    def test_failure_does_not_evict_replacement(self):
        path = self.segment(9)
        started, resume = threading.Event(), threading.Event()

        def fail_first(fd, size, pos):
            if pos == 0:
                started.set()
                self.assertTrue(resume.wait(15))
                raise OSError("simulated read failure")
            return os.pread(fd, size, pos)

        with mock.patch.object(ct, "os", wraps=os) as io, ThreadPoolExecutor(1) as pool:
            io.O_RDONLY = os.O_RDONLY
            io.pread = fail_first
            result = pool.submit(self.cache.pread, path, 4, 0)
            try:
                self.assertTrue(started.wait(15))
                self.cache.drop(path)
                os.replace(self.segment(10), path)
                self.assertEqual(self.cache.pread(path, 4, 1), bytes([10]) * 4)
                replacement = self.cache._fds[path]
            finally:
                resume.set()
            with self.assertRaisesRegex(OSError, "simulated"):
                result.result()
        self.assertEqual(self.cache._fds[path], replacement)

    def test_close_during_open_and_short_read(self):
        path = self.segment(7)
        self.assertEqual(self.cache.pread(path, 8, 4094), bytes([7]) * 2)
        os.replace(self.segment(8), path)
        self.assertEqual(self.cache.pread(path, 4, 0), bytes([8]) * 4)
        self.cache.drop(path)
        held = []

        def opening(name, flags):
            held.append(os.open(name, flags))
            self.cache.close()
            return held[0]

        with mock.patch.object(ct, "os", wraps=os) as io:
            io.open, io.O_RDONLY = opening, os.O_RDONLY
            self.assertEqual(self.cache.pread(path, 4, 0), bytes([8]) * 4)
        self.assertFalse(self.cache._fds)
        with self.assertRaises(OSError):
            os.fstat(held[0])
        with self.assertRaises(ValueError):
            self.cache.pread(path, 4, 0)

    def test_threaded_eviction_and_ranges(self):
        paths = [self.segment(i) for i in range(32)]

        def read(seed):
            rng = random.Random(seed)
            for _ in range(250):
                i = rng.randrange(len(paths))
                size = rng.randint(1, 1024)
                offset = rng.randint(0, 4096 - size)
                self.assertEqual(self.cache.pread(paths[i], size, offset), bytes([i]) * size)

        with ThreadPoolExecutor(12) as pool:
            list(pool.map(read, range(12)))
        self.assertEqual(len(self.cache._fds), 2)
        self.assertFalse(self.cache._readers)

    def test_writer_never_retries_failed_close(self):
        target = self.root / "index.bin"
        calls = []
        real_close = os.close

        def close_with_error(fd):
            calls.append(fd)
            real_close(fd)
            raise OSError("simulated close error")

        with mock.patch.object(ct.os, "close", close_with_error):
            with self.assertRaisesRegex(OSError, "simulated"):
                ct.atomic_write_bytes(str(target), b"payload")
        self.assertEqual(len(calls), 1)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_vesuvius_core_exports_prefetch(self):
        import vesuvius_core

        assert hasattr(vesuvius_core, "prefetch") and "prefetch" in vesuvius_core.__all__


def test_so_default_env_overrides(monkeypatch):
    import importlib

    try:
        monkeypatch.setenv("FEED_SO_DEFAULT", "/custom/libfeed.so")
        monkeypatch.setenv("VCD_SO_DEFAULT", "/custom/libvcd.so")
        monkeypatch.setenv("TMPDIR", "/custom/tmp")
        reloaded = importlib.reload(ct)
        assert reloaded.DEFAULT_FEED_SO_CANDIDATES == (
            "/custom/libfeed.so",
            "/work/vesuvius/libfeed_fast.so",
            "/work/kit_opt_stage/feed.so",
            "/tmp/kit_kit15b200_opt/feed.so",
            "/custom/tmp/feed.so",
        )
        assert reloaded.DEFAULT_VCD_SO_CANDIDATES == (
            "/custom/libvcd.so",
            "/work/vesuvius/libvcd.so",
            "/work/kit_opt_stage/feed.so",
            "/tmp/kit_kit15b200_opt/feed.so",
            "/custom/tmp/libvcd.so",
        )

        # Deduplication when override matches a fallback entry, empty omitted
        monkeypatch.setenv("FEED_SO_DEFAULT", "/work/kit_opt_stage/feed.so")
        monkeypatch.setenv("VCD_SO_DEFAULT", "")
        monkeypatch.delenv("TMPDIR", raising=False)
        reloaded = importlib.reload(ct)
        assert reloaded.DEFAULT_FEED_SO_CANDIDATES[0] == "/work/kit_opt_stage/feed.so"
        assert reloaded.DEFAULT_FEED_SO_CANDIDATES.count("/work/kit_opt_stage/feed.so") == 1
        assert reloaded.DEFAULT_FEED_SO_CANDIDATES[-1] == "/tmp/feed.so"
        assert "" not in reloaded.DEFAULT_VCD_SO_CANDIDATES
        assert reloaded.DEFAULT_VCD_SO_CANDIDATES[0] == "/work/vesuvius/libvcd.so"
        assert reloaded.DEFAULT_VCD_SO_CANDIDATES[-1] == "/tmp/libvcd.so"
    finally:
        monkeypatch.undo()
        importlib.reload(ct)


if __name__ == "__main__":
    unittest.main()
