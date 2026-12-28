"""Expert-major MLX storage. Each aligned layer contains gate, up and down per expert."""

from __future__ import annotations

import hashlib
import os
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np

from .storage import (
    NUMPY_DTYPES,
    SafeTensorIndex,
    Segment,
    TensorInfo,
    _disable_file_cache,
    _read_at,
)

_PROJECTIONS = ("gate", "up", "down")
_SUFFIXES = ("weight", "scales", "biases")
_ALIGNMENT = 16_384
_HEADER = struct.Struct("<4sIIIQ32s8x")
_LAYER = struct.Struct("<4Q")
Part = tuple[str, str]


def _align(n: int) -> int:
    return (n + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT


class ExpertLayout:
    def __init__(self, index: SafeTensorIndex, num_layers: int, num_experts: int):
        if num_layers < 1 or num_experts < 1:
            raise ValueError("num_layers and num_experts must be positive")
        self.index = index
        self.num_experts = num_experts
        self.layers: list[dict[Part, TensorInfo]] = []
        for layer in range(num_layers):
            parts = {}
            for proj in _PROJECTIONS:
                for suffix in _SUFFIXES:
                    name = f"model.layers.{layer}.mlp.switch_mlp.{proj}_proj.{suffix}"
                    info = index.tensors.get(name)
                    if info is None:
                        if suffix == "weight":
                            raise KeyError(f"streamed expert tensor missing: {name}")
                        continue
                    count = info.shape[0] if info.shape else 0
                    if count != num_experts:
                        raise ValueError(f"expert count {count} != config {num_experts} for {name}")
                    if info.row_bytes < 1:
                        raise ValueError("expert tensors must contain at least one byte per expert")
                    parts[proj, suffix] = info
                if (proj, "biases") in parts and (proj, "scales") not in parts:
                    raise ValueError(f"expert biases require scales for layer {layer}, {proj}")
            layout = {key: (v.dtype, v.shape) for key, v in parts.items()}
            if any(layout.get(("gate", s)) != layout.get(("up", s)) for s in _SUFFIXES):
                raise ValueError(f"gate and up experts differ in layout for layer {layer}")
            if layer == 0:
                first = layout
            elif layout != first:
                raise ValueError(f"expert layout of layer {layer} differs from layer 0")
            self.layers.append(parts)

        self.sizes = tuple(
            sum(t.row_bytes for (p, _), t in self.layers[0].items() if p == proj)
            for proj in _PROJECTIONS
        )
        self.row_bytes = sum(self.sizes)
        start = _align(_HEADER.size + num_layers * _LAYER.size)
        stride = _align(num_experts * self.row_bytes)
        self.offsets = [start + i * stride for i in range(num_layers)]
        self.file_size = start + num_layers * stride

    def _header(self) -> bytes:
        offset = 0
        for info in self.layers[0].values():
            width = np.dtype(NUMPY_DTYPES[info.dtype]).itemsize
            if offset % width or self.row_bytes % width:
                raise ValueError(f"unaligned packed tensor: {info.name}")
            offset += info.row_bytes
        digest = hashlib.sha256()
        files = {}
        for layer in self.layers:
            for info in layer.values():
                if info.path not in files:
                    st = os.fstat(self.index._fd(info.path))
                    files[info.path] = st.st_size
                    stamp = st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
                    digest.update(repr(stamp).encode())
                row = info.path.name, info.name, info.dtype, info.shape, info.offset
                digest.update(repr(row).encode())
        header = _HEADER.pack(
            b"MLXE", 1, len(self.layers), self.num_experts, sum(files.values()), digest.digest()
        )
        return header + b"".join(_LAYER.pack(offset, *self.sizes) for offset in self.offsets)

    def _rows(self, layer: int, start: int, count: int) -> memoryview:
        rows = np.empty((count, self.row_bytes), dtype=np.uint8)
        col = 0
        for part in self.layers[layer].values():
            size = part.row_bytes
            data = self.index._pread(part, start * size, count * size)
            rows[:, col : col + size] = np.frombuffer(data, np.uint8).reshape(count, size)
            col += size
        return memoryview(rows).cast("B")

    def write(self, path: Path, verify: bool = False) -> int:
        if path.suffix.lower() == ".safetensors":
            raise ValueError("expert packs must use a different extension from .safetensors")
        if path.exists():
            raise FileExistsError(f"expert pack already exists: {path}")
        if shutil.disk_usage(path.parent).free < self.file_size:
            raise OSError(f"expert pack needs {self.file_size} bytes of free space")
        header = self._header()
        batch = max(1, (32 << 20) // self.row_bytes)
        with tempfile.NamedTemporaryFile(dir=path.parent) as out:
            _disable_file_cache(out.fileno())
            out.write(header)
            for layer, offset in enumerate(self.offsets):
                out.seek(offset)
                for start in range(0, self.num_experts, batch):
                    count = min(batch, self.num_experts - start)
                    rows = self._rows(layer, start, count)
                    out.write(rows)
                    if verify:
                        out.seek(-len(rows), os.SEEK_CUR)
                        if out.read(len(rows)) != rows:
                            raise OSError(
                                f"expert pack verification failed at layer {layer}, row {start}"
                            )
            out.truncate(self.file_size)
            out.flush()
            os.fsync(out.fileno())
            if self._header() != header:
                raise OSError("expert tensors changed during packing")
            os.link(out.name, path)
        return self.file_size

    def packed_groups(self, path: Path) -> list[list[Segment]]:
        fd = self.index._fd(path)
        header = self._header()
        if os.fstat(fd).st_size != self.file_size or _read_at(fd, len(header), 0)[0] != header:
            raise ValueError(f"invalid or stale expert pack: {path}")
        for layer, row in ((0, 0), (len(self.layers) - 1, self.num_experts - 1)):
            offset = self.offsets[layer] + row * self.row_bytes
            if _read_at(fd, self.row_bytes, offset)[0] != self._rows(layer, row, 1):
                raise ValueError(f"expert pack data mismatch: {path}")
        return [
            [(fd, offset, self.row_bytes, self.num_experts, 0, 0, self.row_bytes)]
            for offset in self.offsets
        ]
