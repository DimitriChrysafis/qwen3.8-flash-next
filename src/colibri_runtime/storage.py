from __future__ import annotations

import contextlib
import fcntl
import json
import math
import operator
import os
import struct
import threading
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

try:
    _rowio = import_module("._rowio", __package__)
except ModuleNotFoundError as error:
    if error.name != f"{__package__}._rowio":
        raise
    _rowio = None


NUMPY_DTYPES = {
    "BOOL": np.bool_,
    "U8": np.uint8,
    "I8": np.int8,
    "U16": np.uint16,
    "I16": np.int16,
    "U32": np.uint32,
    "I32": np.int32,
    "U64": np.uint64,
    "I64": np.int64,
    "F16": np.float16,
    "BF16": np.uint16,
    "F32": np.float32,
    "F64": np.float64,
}


MLX_DTYPES = {
    "BOOL": mx.bool_,
    "U8": mx.uint8,
    "I8": mx.int8,
    "U16": mx.uint16,
    "I16": mx.int16,
    "U32": mx.uint32,
    "I32": mx.int32,
    "U64": mx.uint64,
    "I64": mx.int64,
    "F16": mx.float16,
    "BF16": mx.bfloat16,
    "F32": mx.float32,
}

Segment = tuple[int, int, int, int, int, int, int]


@dataclass(frozen=True)
class TensorInfo:
    name: str
    path: Path
    dtype: str
    shape: tuple[int, ...]
    offset: int
    nbytes: int

    @property
    def row_bytes(self) -> int:
        if not self.shape or self.shape[0] == 0:
            return self.nbytes
        return self.nbytes // self.shape[0]


@dataclass
class IOStats:
    pread_calls: int = 0
    bytes_read: int = 0
    requested_bytes: int = 0
    read_seconds: float = 0.0
    tensors_read: int = 0
    rows_read: int = 0


class RowPool:
    def __init__(
        self, workers: int, buffers: Sequence[Any], groups: Sequence[Sequence[Segment]]
    ) -> None:
        self._views = [np.frombuffer(buffer, dtype=np.uint8) for buffer in buffers]
        self._groups = groups
        self._lock = threading.Lock()
        self._calls = 0
        self._bytes = 0
        self._seconds = 0.0
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="colibri-rows")

    def load(
        self, group: int, rows: Sequence[int], slots: Sequence[int], speculative: bool = False
    ) -> Future:
        if not 0 <= group < len(self._groups):
            raise IndexError("group out of range")
        placements = sorted(zip(rows, slots, strict=True))
        buffers = self._views
        if not buffers:
            raise RuntimeError("pool is closed")
        if not placements:
            raise ValueError("rows and slots must be nonempty")
        jobs = []
        for fd, base, row_bytes, total, buffer, dest, stride in self._groups[group]:
            previous = None
            for row, slot in placements:
                start = dest + slot * stride
                view = buffers[buffer][start : start + row_bytes]
                if not 0 <= row < total or slot < 0 or len(view) != row_bytes:
                    raise IndexError("row or slot out of range")
                if previous is None or row != previous + 1 or len(jobs[-1][2]) >= 64:
                    jobs.append((fd, base + row * row_bytes, []))
                jobs[-1][2].append(view)
                previous = row
        return self._executor.submit(self._read, jobs)

    def _read(self, jobs: list[tuple[int, int, list[np.ndarray]]]) -> None:
        for fd, offset, views in jobs:
            remaining = len(views) * len(views[0])
            while remaining:
                started = time.perf_counter()
                size = os.preadv(fd, views, offset)
                if not size:
                    raise OSError(f"short pread at offset {offset}")
                with self._lock:
                    self._calls += 1
                    self._bytes += size
                    self._seconds += time.perf_counter() - started
                remaining -= size
                if remaining:
                    offset += size
                    while size >= len(views[0]):
                        size -= len(views.pop(0))
                    views[0] = views[0][size:]

    def stats(self) -> tuple[int, int, float]:
        with self._lock:
            return self._calls, self._bytes, self._seconds

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._views = []


def _disable_file_cache(fd: int) -> None:
    with contextlib.suppress(AttributeError, OSError):
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)


def _open(path: Path, direct: bool) -> int:
    fd = os.open(path, os.O_RDONLY)
    with contextlib.suppress(AttributeError, OSError):
        fcntl.fcntl(fd, fcntl.F_RDAHEAD, 0)
    if direct:
        _disable_file_cache(fd)
    return fd


def _read_at(fd: int, length: int, offset: int) -> tuple[bytes, int]:
    data = os.pread(fd, length, offset)
    if len(data) == length:
        return data, 1
    chunks = [data]
    received = len(data)
    while chunks[-1] and received < length:
        chunk = os.pread(fd, length - received, offset + received)
        chunks.append(chunk)
        received += len(chunk)
    return b"".join(chunks), len(chunks)


class SafeTensorIndex:
    def __init__(self, model_dir: str | Path, workers: int = 4, direct: bool = False) -> None:
        self.model_dir = Path(model_dir)
        self.direct = direct
        if not self.model_dir.is_dir():
            raise NotADirectoryError(self.model_dir)
        self.tensors: dict[str, TensorInfo] = {}
        self.stats = IOStats()
        self._lock = threading.Lock()
        self._fds: dict[Path, int] = {}
        self._pools: list[Any] = []
        self._closed = False
        self.workers = max(1, workers)
        files = sorted(self.model_dir.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no safetensors in {self.model_dir}")
        self.executor = ThreadPoolExecutor(
            max_workers=self.workers, thread_name_prefix="colibri-io"
        )
        try:
            for path in files:
                self._parse(path)
        except BaseException:
            self.close()
            raise

    def _parse(self, path: Path) -> None:
        fd = _open(path, self.direct)
        try:
            raw, _ = _read_at(fd, 8, 0)
            if len(raw) != 8:
                raise ValueError(f"truncated safetensors header: {path}")
            header_len = struct.unpack("<Q", raw)[0]
            file_size = os.fstat(fd).st_size
            if header_len > file_size - 8:
                raise ValueError(f"truncated safetensors JSON: {path}")
            header_raw, _ = _read_at(fd, header_len, 8)
            if len(header_raw) != header_len:
                raise ValueError(f"truncated safetensors JSON: {path}")
            header = json.loads(header_raw)
            if not isinstance(header, dict):
                raise ValueError(f"safetensors header must be an object: {path}")
            base = 8 + header_len
            ranges: list[tuple[int, int, str]] = []
            for stored_name, meta in header.items():
                if stored_name == "__metadata__":
                    continue
                if not isinstance(stored_name, str) or not isinstance(meta, dict):
                    raise ValueError(f"invalid safetensors entry in {path}")
                name = stored_name.removeprefix("language_model.")
                dtype = meta.get("dtype")
                if not isinstance(dtype, str) or dtype not in NUMPY_DTYPES:
                    raise ValueError(f"unsupported safetensors dtype {dtype} for {name}")
                offsets = meta.get("data_offsets")
                shape_values = meta.get("shape")
                if (
                    not isinstance(offsets, list)
                    or len(offsets) != 2
                    or not isinstance(shape_values, list)
                ):
                    raise ValueError(f"invalid safetensors metadata for {name}")
                if any(not isinstance(value, int) or isinstance(value, bool) for value in offsets):
                    raise ValueError(f"invalid data offsets for {name}")
                if any(
                    not isinstance(value, int) or isinstance(value, bool) or value < 0
                    for value in shape_values
                ):
                    raise ValueError(f"invalid tensor shape for {name}")
                lo, hi = offsets
                shape = tuple(shape_values)
                expected = math.prod(shape) * np.dtype(NUMPY_DTYPES[dtype]).itemsize
                if lo < 0 or hi < lo or hi - lo != expected or hi > file_size - base:
                    raise ValueError(f"invalid safetensors range for {name}")
                if name in self.tensors:
                    raise ValueError(f"duplicate tensor {name}")
                self.tensors[name] = TensorInfo(name, path, dtype, shape, base + lo, hi - lo)
                ranges.append((lo, hi, name))
            previous_end = 0
            for lo, hi, name in sorted(ranges):
                if lo < previous_end:
                    raise ValueError(f"overlapping safetensors ranges for {name}")
                previous_end = hi
        except BaseException:
            os.close(fd)
            raise
        with self._lock:
            self._fds[path] = fd

    def _fd(self, path: Path) -> int:
        with self._lock:
            if self._closed:
                raise RuntimeError("safetensor index is closed")
            fd = self._fds.get(path)
            if fd is None:
                fd = _open(path, self.direct)
                self._fds[path] = fd
            return fd

    def _pread(self, info: TensorInfo, offset: int, nbytes: int) -> bytes:
        t0 = time.perf_counter()
        data, calls = _read_at(self._fd(info.path), nbytes, info.offset + offset)
        dt = time.perf_counter() - t0
        if len(data) != nbytes:
            raise OSError(f"short pread for {info.name}: {len(data)} != {nbytes}")
        with self._lock:
            self.stats.pread_calls += calls
            self.stats.bytes_read += len(data)
            self.stats.requested_bytes += nbytes
            self.stats.read_seconds += dt
        return data

    @staticmethod
    def _numpy(data: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
        return np.frombuffer(data, dtype=NUMPY_DTYPES[dtype]).reshape(shape)

    @classmethod
    def _array(cls, data: bytes, dtype: str, shape: tuple[int, ...]) -> mx.array:
        out = mx.array(cls._numpy(data, dtype, shape))
        return out.view(mx.bfloat16) if dtype == "BF16" else out

    def read_tensor(self, name: str) -> mx.array:
        self._ensure_open()
        info = self.tensors[name]
        data = self._pread(info, 0, info.nbytes)
        with self._lock:
            self.stats.tensors_read += 1
        return self._array(data, info.dtype, info.shape)

    def read_row(self, name: str, row: int) -> mx.array:
        return self.read_rows(name, [row])[0]

    def read_row_numpy(self, name: str, row: int) -> np.ndarray:
        return self.read_rows_numpy(name, [row])[0]

    def read_rows_numpy(self, name: str, rows: Iterable[int]) -> np.ndarray:
        self._ensure_open()
        info = self.tensors[name]
        if not info.shape:
            raise ValueError(f"scalar tensor {name} has no rows")
        requested = [self._row_index(row) for row in rows]
        if not requested:
            return np.empty((0, *info.shape[1:]), dtype=NUMPY_DTYPES[info.dtype])
        if min(requested) < 0 or max(requested) >= info.shape[0]:
            raise IndexError(f"row outside {name} shape {info.shape}")
        if _rowio is not None:
            started = time.perf_counter()
            data, pread_calls, bytes_read = _rowio.read_rows(
                self._fd(info.path), info.offset, info.row_bytes, requested, info.shape[0]
            )
            elapsed = time.perf_counter() - started
            with self._lock:
                self.stats.pread_calls += pread_calls
                self.stats.bytes_read += bytes_read
                self.stats.requested_bytes += bytes_read
                self.stats.read_seconds += elapsed
                self.stats.rows_read += len(requested)
            return self._numpy(data, info.dtype, (len(requested), *info.shape[1:]))
        rb = info.row_bytes
        if requested == list(range(requested[0], requested[0] + len(requested))):
            data = self._pread(info, requested[0] * rb, len(requested) * rb)
        else:
            unique = sorted(set(requested))
            raw: dict[int, memoryview] = {}
            start = 0
            for end in range(1, len(unique) + 1):
                if end < len(unique) and unique[end] == unique[end - 1] + 1:
                    continue
                first = unique[start]
                block = memoryview(self._pread(info, first * rb, (end - start) * rb))
                for i in range(end - start):
                    raw[first + i] = block[i * rb : (i + 1) * rb]
                start = end
            data = b"".join(raw[row] for row in requested)
        with self._lock:
            self.stats.rows_read += len(requested)
        return self._numpy(data, info.dtype, (len(requested), *info.shape[1:]))

    @staticmethod
    def _row_index(value: int) -> int:
        if isinstance(value, bool):
            raise TypeError("row indices must be integers")
        try:
            return operator.index(value)
        except TypeError as error:
            raise TypeError("row indices must be integers") from error

    def read_rows(self, name: str, rows: Iterable[int]) -> mx.array:
        self._ensure_open()
        info = self.tensors[name]
        array = self.read_rows_numpy(name, rows)
        out = mx.array(array)
        return out.view(mx.bfloat16) if info.dtype == "BF16" else out

    def read_rows_async(self, name: str, rows: Iterable[int]) -> Future:
        self._ensure_open()
        rows = tuple(rows)
        return self.executor.submit(self.read_rows_numpy, name, rows)

    def segment(self, name: str, buffer: int, dest: int = 0, stride: int | None = None) -> Segment:
        info = self.tensors[name]
        row_bytes = info.row_bytes
        return (
            self._fd(info.path),
            info.offset,
            row_bytes,
            info.shape[0],
            buffer,
            dest,
            row_bytes if stride is None else stride,
        )

    def open_pool(
        self,
        buffers: Sequence[Any],
        groups: Sequence[Sequence[Segment]],
        workers: int | None = None,
    ) -> Any:
        self._ensure_open()
        pool = getattr(_rowio, "Pool", RowPool)(workers or self.workers, buffers, groups)
        self._pools.append(pool)
        return pool

    def _ensure_open(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("safetensor index is closed")

    def snapshot(self) -> dict[str, int | float]:
        with self._lock:
            out = asdict(self.stats)
        for pool in self._pools:
            calls, nbytes, seconds = pool.stats()
            out["pread_calls"] += calls
            out["bytes_read"] += nbytes
            out["requested_bytes"] += nbytes
            out["read_seconds"] += seconds
        return out

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        for pool in self._pools:
            pool.close()
        try:
            self.executor.shutdown(wait=True, cancel_futures=True)
        finally:
            with self._lock:
                for fd in self._fds.values():
                    os.close(fd)
                self._fds.clear()

    def __enter__(self) -> SafeTensorIndex:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
