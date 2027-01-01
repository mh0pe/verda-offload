"""POSIX segment reads and atomic writes for shared CT block caches."""
import collections
import os
import socket
import threading
from typing import Optional

TMP_PREFIX = ".ct-segment-"


_TMP_SEQ = 0
_TMP_LOCK = threading.Lock()
_HOSTNAME = socket.gethostname()


def atomic_write_bytes(target_path: str, data: bytes | memoryview, fsync: bool = False) -> None:
    """Write data atomically via temp file in the same directory + os.replace()."""
    global _TMP_SEQ
    parent = os.path.dirname(target_path) or "."
    os.makedirs(parent, exist_ok=True)
    with _TMP_LOCK:
        _TMP_SEQ += 1
        seq = _TMP_SEQ
    tmp = os.path.join(parent, f"{TMP_PREFIX}{_HOSTNAME}.{os.getpid()}.{threading.get_ident()}.{seq}")
    fd = -1
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        mv = memoryview(data)
        total = len(mv)
        written = 0
        while written < total:
            n = os.write(fd, mv[written:])
            if n <= 0:
                raise OSError(f"Short write to {tmp}: {written}/{total}")
            written += n
        if fsync:
            os.fsync(fd)
        # Never retry close after an error: the OS may already have reused the number.
        finished, fd = fd, -1
        os.close(finished)
        os.replace(tmp, target_path)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class SegmentReader:
    """Keep at most max_fds reusable descriptors plus any retired readers.

    A read holds its descriptor across all pread calls, including short reads.
    Eviction, drop and close remove it from the LRU immediately. Only the last
    reader may close a retired descriptor. No filesystem I/O holds the lock.
    """

    def __init__(self, max_fds: int = 256):
        self.max_fds = max(1, int(max_fds))
        self._lock = threading.Lock()
        self._fds: "collections.OrderedDict[str, int]" = collections.OrderedDict()
        self._readers: "collections.Counter[int]" = collections.Counter()
        self._closed = False

    def pread(self, path: str, nbytes: int, offset: int) -> bytes:
        fd = self._acquire(path)
        complete = False
        try:
            chunks = []
            rem = nbytes
            pos = offset
            while rem > 0:
                b = os.pread(fd, rem, pos)
                if not b:
                    break
                chunks.append(b)
                rem -= len(b)
                pos += len(b)
            complete = rem == 0
            return b"".join(chunks) if len(chunks) != 1 else chunks[0]
        finally:
            self._release(path, fd, complete)

    @staticmethod
    def _close_fd(fd: int) -> None:
        try:
            os.close(fd)
        except OSError:
            pass

    def _acquire(self, path: str) -> int:
        with self._lock:
            if self._closed:
                raise ValueError("read from closed descriptor cache")
            fd = self._fds.get(path)
            if fd is not None:
                self._fds.move_to_end(path)
                self._readers[fd] += 1
                return fd

        # Open outside the lock so NFS requests can proceed concurrently.
        new_fd = os.open(path, os.O_RDONLY)
        discard = None
        with self._lock:
            fd = self._fds.get(path)
            if fd is not None:
                self._fds.move_to_end(path)
                discard = new_fd
            else:
                fd = new_fd
                # A read already in progress can finish after close(), but
                # must not repopulate the cache.
                if not self._closed:
                    self._fds[path] = fd
                    if len(self._fds) > self.max_fds:
                        _, old = self._fds.popitem(last=False)
                        if not self._readers[old]:
                            discard = old
            self._readers[fd] += 1
        if discard is not None:
            self._close_fd(discard)
        return fd

    def _release(self, path: str, fd: int, complete: bool) -> None:
        with self._lock:
            # A failed or truncated read must not evict a newer file at path.
            if not complete and self._fds.get(path) == fd:
                del self._fds[path]
            self._readers[fd] -= 1
            if self._readers[fd]:
                return
            del self._readers[fd]
            if self._fds.get(path) == fd:
                return
        self._close_fd(fd)

    def drop(self, path: str) -> None:
        with self._lock:
            fd = self._fds.pop(path, None)
            if fd is None or self._readers[fd]:
                return
        self._close_fd(fd)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            idle = [fd for fd in self._fds.values() if not self._readers[fd]]
            self._fds.clear()
        for fd in idle:
            self._close_fd(fd)
