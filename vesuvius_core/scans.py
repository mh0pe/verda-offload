"""Read small boxes out of the public scans, straight from the store or from a local copy.

Two layouts are supported: plain OME-Zarr (Zarr v2, uint8) and the packed copies whose names end
in `.vcd3d.zarr` (Zarr v3, shards of 1024 voxels, chunks of 64, packed with vc-delta3d).
A path that starts with / or . is a local copy. Anything else is looked up in the public store.
"""
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

STORE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
_pools = {}


def _pool():
    """One thread pool per process, so that forked workers get their own."""
    return _pools.setdefault(os.getpid(), ThreadPoolExecutor(32))


def read(path, span=None, tries=5):
    """Bytes of a file, or of one part of it. (start, end) or (-n, 0) for the last n. None: no file."""
    if path[0] in "/." or (not path.startswith(("http://", "https://")) and os.path.exists(path)):
        if not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            if span:
                f.seek(span[0], 2 if span[0] < 0 else 0)
                return f.read(-span[0] if span[0] < 0 else span[1] - span[0] + 1)
            return f.read()
    url = path if path.startswith("http") else STORE + path
    head = {}
    if span:
        head["Range"] = f"bytes={span[0]}" if span[0] < 0 else f"bytes={span[0]}-{span[1]}"
    for i in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=20).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
        except Exception:
            pass
        time.sleep(.5 * 2 ** i)
    raise IOError(f"could not read {url}")


def _unpacker():
    """The vc-delta3d decoder: the Python package, or a shared library named in VC_DELTA3D_LIB."""
    lib = os.environ.get("VC_DELTA3D_LIB")
    if not lib:
        from vc_delta3d import Delta3D
        codec = Delta3D()
        return lambda b, c: np.frombuffer(bytes(codec.decode(b)), "u1").reshape(c, c, c)
    import ctypes
    f = ctypes.CDLL(lib).vc_decompress
    f.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    f.restype = ctypes.c_int

    def unpack(b, c):
        a = np.empty((c, c, c), "u1")
        if f(b, len(b), a.ctypes.data, a.nbytes) != 1:
            raise ValueError("vc-delta3d could not unpack a chunk")
        return a
    return unpack


class Scan:
    """One resolution level of a scan. `box` gives voxels in z, y, x order; outside is 0."""

    def __init__(self, path, level=0):
        if os.path.isdir(path):
            path = os.path.abspath(path)
        path = path.rstrip("/")
        self.root = f"{path}/{level}"
        self.packed = path.endswith(".vcd3d.zarr")
        self.cache, self._index, self._lock = {}, {}, threading.Lock()
        name = "zarr.json" if self.packed else ".zarray"
        meta = read(f"{self.root}/{name}")
        if meta is None:
            raise FileNotFoundError(f"{self.root}/{name}")
        meta = json.loads(meta)
        self.shape = meta["shape"]
        if self.packed:
            shard = meta["chunk_grid"]["configuration"]["chunk_shape"][0]
            self.c = meta["codecs"][0]["configuration"]["chunk_shape"][0]
            self.per_shard = shard // self.c
            self.unpack = _unpacker()
        else:
            assert meta["dtype"] == "|u1", "only 8-bit scans"
            self.c = meta["chunks"][0]
            self.sep = meta.get("dimension_separator", ".")
            self.codec = None
            if meta["compressor"]:
                import numcodecs
                self.codec = numcodecs.get_codec(meta["compressor"])

    def _shard(self, key):
        with self._lock:
            entry = self._index.setdefault(key, [threading.Lock(), 0])
        with entry[0]:
            if isinstance(entry[1], int):
                n = self.per_shard
                b = read(f"{self.root}/c/" + "/".join(map(str, key)), (-(n ** 3 * 16 + 4), 0))
                entry[1] = None if b is None else np.frombuffer(b[:-4], "<u8").reshape(n, n, n, 2)
            return entry[1]

    def chunk(self, k):
        """The chunk with this number, or None where the scan has nothing."""
        if k in self.cache:
            return self.cache[k]
        c, a = self.c, None
        if all(0 <= k[i] * c < self.shape[i] for i in range(3)):
            if self.packed:
                key = tuple(q // self.per_shard for q in k)
                index = self._shard(key)
                if index is not None:
                    start, size = (int(v) for v in index[tuple(q % self.per_shard for q in k)])
                    if start != 2 ** 64 - 1:
                        b = read(f"{self.root}/c/" + "/".join(map(str, key)), (start, start + size - 1))
                        a = self.unpack(b, c)
            else:
                b = read(self.root + "/" + self.sep.join(map(str, k)))
                if b is not None and self.codec:
                    b = bytes(self.codec.decode(b))
                if b is not None and len(b) == c ** 3:
                    a = np.frombuffer(b, "u1").reshape(c, c, c)
        self.cache[k] = a
        return a

    def _keys(self, o, n):
        r = [range(o[i] // self.c, (o[i] + n[i] - 1) // self.c + 1) for i in range(3)]
        return [(z, y, x) for z in r[0] for y in r[1] for x in r[2]]

    def fetch(self, keys):
        list(_pool().map(self.chunk, [k for k in dict.fromkeys(keys) if k not in self.cache]))

    def box(self, corner, size):
        o = [int(v) for v in corner]
        n = [size] * 3 if np.isscalar(size) else [int(v) for v in size]
        c, out = self.c, np.zeros(n, "u1")
        keys = self._keys(o, n)
        self.fetch(keys)
        for k in keys:
            a = self.cache[k]
            if a is None:
                continue
            lo = [max(o[i], k[i] * c) for i in range(3)]
            hi = [min(o[i] + n[i], (k[i] + 1) * c) for i in range(3)]
            out[tuple(slice(lo[i] - o[i], hi[i] - o[i]) for i in range(3))] = \
                a[tuple(slice(lo[i] - k[i] * c, hi[i] - k[i] * c) for i in range(3))]
        return out

    def forget(self):
        self.cache.clear()
