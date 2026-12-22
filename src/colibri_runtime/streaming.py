from __future__ import annotations

import math
import threading
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import Future
from dataclasses import asdict, dataclass
from operator import index as to_index
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .expert_cache import ExpertCache
from .storage import MLX_DTYPES, SafeTensorIndex, Segment

ExpertKey = tuple[int, int]
RowKey = tuple[int, int]

HOT_ROUTES = 4
LOOKAHEAD_RATE = 0.1
DECAY_BITS = -math.log2(0.95)
LOAD_CHUNK = 32


def _to_mlx(value: Any, dtype_name: str, stream: Any = None) -> Any:
    if value is None or isinstance(value, mx.array):
        return value
    if stream is not None:
        with mx.stream(stream):
            out = mx.array(value)
            return out.view(mx.bfloat16) if dtype_name == "BF16" else out
    out = mx.array(value)
    return out.view(mx.bfloat16) if dtype_name == "BF16" else out


@dataclass(slots=True)
class StreamStats:
    loads: int = 0
    load_seconds: float = 0.0
    wait_seconds: float = 0.0
    loaded_bytes: int = 0
    prefetch_submitted: int = 0
    prefetch_hits: int = 0
    prefetch_wasted: int = 0
    prefetch_canceled: int = 0
    routes: int = 0
    rows_requested: int = 0
    unique_rows: int = 0


def mix_experts(outputs: mx.array, weights: mx.array, shared: mx.array) -> mx.array:
    routed = outputs.reshape(-1, weights.shape[-1], shared.shape[-1])
    routed = (routed * weights.reshape(-1, weights.shape[-1])[..., None]).sum(1)
    return routed.astype(shared.dtype).reshape(shared.shape) + shared


class ExpertSlab:
    def __init__(
        self,
        index: SafeTensorIndex,
        num_layers: int,
        slots: int,
        group_size: int,
        bits: int,
    ) -> None:
        self.index = index
        self.slots = slots
        self.group_size = group_size
        self.bits = bits
        self._inner: dict[str, mx.array] = {}
        self._outer: dict[str, mx.array] = {}
        buffers: list[mx.array] = []
        groups: list[list[Segment]] = [[] for _ in range(num_layers)]
        for suffix in ("weight", "scales", "biases"):
            for projections, tensors in ((("gate", "up"), self._inner), (("down",), self._outer)):
                info = index.tensors.get(expert_tensor(0, projections[0], suffix))
                if info is None:
                    continue
                shape = (slots * len(projections), *info.shape[1:])
                tensors[suffix] = mx.zeros(shape, dtype=MLX_DTYPES[info.dtype])
                for layer, group in enumerate(groups):
                    group.extend(
                        index.segment(
                            expert_tensor(layer, projection, suffix),
                            len(buffers),
                            position * info.row_bytes,
                            len(projections) * info.row_bytes,
                        )
                        for position, projection in enumerate(projections)
                    )
                buffers.append(tensors[suffix])
        mx.eval(buffers)
        self.pool = index.open_pool(buffers, groups)
        self.mix = mx.compile(self._mix)

    def _linear(self, x: mx.array, tensors: dict[str, mx.array], ids: mx.array) -> mx.array:
        if "scales" not in tensors:
            return mx.gather_mm(x, tensors["weight"].swapaxes(-1, -2), rhs_indices=ids)
        return mx.gather_qmm(
            x,
            tensors["weight"],
            tensors["scales"],
            tensors.get("biases"),
            rhs_indices=ids,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )

    def __call__(self, x: mx.array, slots: Sequence[int]) -> mx.array:
        return self._apply(x, mx.array(slots, dtype=mx.uint32))

    def _mix(self, x: mx.array, ids: mx.array, weights: mx.array, shared: mx.array) -> mx.array:
        return mix_experts(self._apply(x.reshape(1, 1, -1), ids), weights, shared)

    def _apply(self, x: mx.array, ids: mx.array) -> mx.array:
        gate, up = self._linear(x[None], self._inner, mx.stack([ids * 2, ids * 2 + 1]))
        return self._linear(nn.silu(gate) * up, self._outer, ids).astype(x.dtype)


@dataclass(slots=True)
class ExpertSlice:
    slab: ExpertSlab
    slot: int
    nbytes: int

    def __call__(self, x: mx.array) -> mx.array:
        return self.slab(x[None], [self.slot])[0]


@dataclass(slots=True)
class ExpertLoad:
    ticket: Any
    slots: dict[ExpertKey, int]
    prefetch: bool

    def done(self) -> bool:
        return self.ticket.done()

    def result(self) -> None:
        self.ticket.result()


class RouteLookahead:
    def __init__(self, num_layers: int, num_experts: int) -> None:
        self._bias = np.zeros((num_layers, num_experts), dtype=np.float32)
        self._seen = [0] * num_layers
        self._raw: dict[int, np.ndarray] = {}
        self._pending: tuple[int, mx.array] | None = None

    def propose(self, layer: int, logits: mx.array) -> None:
        self._pending = (layer, logits)

    def start(self, *others: mx.array) -> None:
        pending = () if self._pending is None else (self._pending[1],)
        mx.async_eval(*pending, *others)

    def take(self, layer: int, count: int) -> list[int]:
        pending, self._pending = self._pending, None
        if pending is None or pending[0] != layer:
            return []
        raw = np.array(pending[1], dtype=np.float32).reshape(-1)
        raw -= raw.mean()
        self._raw[layer] = raw
        scores = raw + self._bias[layer]
        count = min(count, scores.size)
        best = np.argpartition(-scores, count - 1)[:count]
        return best[np.argsort(-scores[best])].tolist()

    def observe(self, layer: int, logits: mx.array) -> None:
        raw = self._raw.pop(layer, None)
        if raw is None:
            return
        actual = np.array(logits, dtype=np.float32).reshape(-1)
        actual -= actual.mean()
        self._seen[layer] += 1
        rate = max(LOOKAHEAD_RATE, 1 / self._seen[layer])
        self._bias[layer] += rate * (actual - raw - self._bias[layer])


def expert_tensor(layer: int, projection: str, suffix: str) -> str:
    return f"model.layers.{layer}.mlp.switch_mlp.{projection}_proj.{suffix}"


class ExpertStore:
    def __init__(
        self,
        index: SafeTensorIndex,
        budget_bytes: int,
        num_layers: int,
        num_experts: int,
        group_size: int = 64,
        bits: int = 4,
        policy: str = "decay",
        prefetch: int = 6,
        pinned: Iterable[tuple[int, int]] = (),
    ) -> None:
        if budget_bytes < 1:
            raise ValueError("budget_bytes must be positive")
        if num_layers < 1 or num_experts < 1:
            raise ValueError("num_layers and num_experts must be positive")
        if group_size < 1 or bits < 1:
            raise ValueError("group_size and bits must be positive")
        self.index = index
        self.cache = ExpertCache(max_bytes=budget_bytes, policy=policy, partitions=num_layers)
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.prefetch_count = max(0, prefetch)
        self.stats = StreamStats()
        self.lookahead = RouteLookahead(num_layers, num_experts)
        self._futures: dict[ExpertKey, ExpertLoad] = {}
        self._draining: list[ExpertLoad] = []
        self._future_prefetch: set[ExpertKey] = set()
        self._prefetched_ready: set[ExpertKey] = set()
        self._routes = np.zeros((num_layers, num_experts), dtype=np.int64)
        self._heat = np.full((num_layers, num_experts), -np.inf)
        self._clock = [0] * num_layers
        self._pinned = {self._validate_key(layer, expert) for layer, expert in pinned}
        self._closed = False
        self._expert_bytes = self._detect_layout()
        slots = min(budget_bytes // self._expert_bytes, num_layers * num_experts)
        if slots < 1:
            raise ValueError("budget_bytes must hold at least one expert")
        self.slab = ExpertSlab(index, num_layers, slots, group_size, bits)
        self._free = list(range(slots - 1, -1, -1))
        self._fresh: set[ExpertKey] = set()
        self._needed: set[ExpertKey] = set()
        self._busy: set[ExpertKey] = set()
        self._pending: list[mx.array] = []
        self._max_speculative = min(slots, max(index.workers * 2, self.prefetch_count * num_layers))

    def _detect_layout(self) -> int:
        def row(name: str) -> tuple[str, tuple[int, ...]] | None:
            info = self.index.tensors.get(name)
            if info is None:
                return None
            if not info.shape or info.shape[0] != self.num_experts:
                count = info.shape[0] if info.shape else 0
                raise ValueError(f"expert count {count} != config {self.num_experts} for {name}")
            return info.dtype, info.shape[1:]

        first = None
        for layer in range(self.num_layers):
            layout = {
                (projection, suffix): row(expert_tensor(layer, projection, suffix))
                for projection in ("gate", "up", "down")
                for suffix in ("weight", "scales", "biases")
            }
            for projection in ("gate", "up", "down"):
                if layout[projection, "weight"] is None:
                    raise KeyError(
                        f"streamed expert tensor missing: "
                        f"{expert_tensor(layer, projection, 'weight')}"
                    )
                if layout[projection, "biases"] and not layout[projection, "scales"]:
                    raise ValueError(
                        f"expert biases require scales for layer {layer}, {projection}"
                    )
            if any(layout["gate", s] != layout["up", s] for s in ("weight", "scales", "biases")):
                raise ValueError(f"gate and up experts differ in layout for layer {layer}")
            first = first or layout
            if layout != first:
                raise ValueError(f"expert layout of layer {layer} differs from layer 0")
        nbytes = sum(
            self.index.tensors[expert_tensor(0, *key)].row_bytes
            for key, value in first.items()
            if value is not None
        )
        if nbytes < 1:
            raise ValueError("expert tensors must contain at least one byte per expert")
        return nbytes

    def _validate_key(self, layer: int, expert: int) -> ExpertKey:
        if isinstance(layer, bool) or isinstance(expert, bool):
            raise TypeError("layer and expert must be integers")
        try:
            layer, expert = to_index(layer), to_index(expert)
        except TypeError as error:
            raise TypeError("layer and expert must be integers") from error
        if not 0 <= layer < self.num_layers:
            raise IndexError(f"layer outside [0, {self.num_layers}): {layer}")
        if not 0 <= expert < self.num_experts:
            raise IndexError(f"expert outside [0, {self.num_experts}): {expert}")
        return layer, expert

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("expert store is closed")

    def _take_slot(self, prefetch: bool) -> int | None:
        if not self._free and self._draining:
            self._drain()
        if self._free:
            return self._free.pop()
        victim = self.cache.evict(self._needed | self._busy)
        if victim is None and self._busy and not prefetch:
            self.fence()
            victim = self.cache.evict(self._needed)
        if victim is None:
            return None
        key, value = victim
        if key in self._prefetched_ready:
            self._prefetched_ready.discard(key)
            self.stats.prefetch_wasted += 1
        return value.slot

    def _drain(self) -> None:
        busy = []
        for load in self._draining:
            if load.done():
                self._free.extend(load.slots.values())
            else:
                busy.append(load)
        self._draining = busy

    def _cancel_stale(self, layer: int) -> None:
        stale = [
            key for key in self._future_prefetch if key[0] == layer and key not in self._needed
        ]
        for key in stale:
            load = self._futures.get(key)
            if load is None or any(other in self._needed for other in load.slots):
                continue
            if load.ticket.cancel():
                for other in load.slots:
                    self._futures.pop(other, None)
                    self._future_prefetch.discard(other)
                self._draining.append(load)
                self.stats.prefetch_canceled += len(load.slots)

    def fence(self) -> None:
        if self._pending:
            mx.eval(self._pending)
            self._pending.clear()
        self._busy.clear()

    def hold(self, layer: int, experts: Iterable[int], results: Iterable[mx.array]) -> None:
        keys = [(layer, expert) for expert in experts]
        self._busy.update(keys)
        self._needed.difference_update(keys)
        self._pending.extend(results)

    def request_many(
        self, layer: int, experts: Iterable[int], prefetch: bool = False
    ) -> dict[ExpertKey, ExpertLoad]:
        self._ensure_open()
        keys = dict.fromkeys(self._validate_key(layer, expert) for expert in experts)
        limit = self._max_speculative - len(self._future_prefetch) if prefetch else len(keys)
        slots: dict[ExpertKey, int] = {}
        for key in keys:
            if key in self._futures or self.cache.peek(key) is not None:
                continue
            slot = self._take_slot(prefetch) if len(slots) < limit else None
            if slot is None:
                break
            slots[key] = slot
        if not slots:
            return {}
        rows = [expert for _, expert in slots]
        ticket = self.slab.pool.load(layer, rows, list(slots.values()), prefetch)
        load = ExpertLoad(ticket, slots, prefetch)
        for key in slots:
            self._futures[key] = load
        if prefetch:
            self._future_prefetch.update(slots)
            self.stats.prefetch_submitted += len(slots)
        return dict.fromkeys(slots, load)

    def request(self, layer: int, expert: int, prefetch: bool = False) -> ExpertLoad | None:
        self._ensure_open()
        key = self._validate_key(layer, expert)
        return self._futures.get(key) or self.request_many(layer, [expert], prefetch).get(key)

    def prepare(self, layer: int, experts: Iterable[int]) -> None:
        self._ensure_open()
        experts = list(dict.fromkeys(experts))
        self._needed = {self._validate_key(layer, expert) for expert in experts}
        self._cancel_stale(layer)
        self._harvest_prefetches()
        missing = sorted(e for e in experts if self.cache.peek((layer, e)) is None)
        for start in range(0, len(missing), LOAD_CHUNK):
            self.request_many(layer, missing[start : start + LOAD_CHUNK])

    def _finish(self, load: ExpertLoad) -> None:
        started = time.perf_counter()
        try:
            load.result()
        except Exception:
            for key, slot in load.slots.items():
                if self._futures.pop(key, None) is not None:
                    self._free.append(slot)
                self._future_prefetch.discard(key)
            raise
        self.stats.wait_seconds += time.perf_counter() - started
        self.stats.loads += len(load.slots)
        self.stats.loaded_bytes += len(load.slots) * self._expert_bytes
        for key, slot in load.slots.items():
            if self._futures.pop(key, None) is None:
                continue
            value = ExpertSlice(self.slab, slot, self._expert_bytes)
            self.cache.put(key, value, value.nbytes, pin=key in self._pinned)
            self._rank(key, float(self._heat[key]))
            if load.prefetch:
                self._future_prefetch.discard(key)
                self._prefetched_ready.add(key)
            else:
                self._fresh.add(key)

    def _harvest_prefetches(self) -> None:
        loads = {id(self._futures[key]): self._futures[key] for key in self._future_prefetch}
        for load in loads.values():
            if load.done():
                try:
                    self._finish(load)
                except OSError:
                    self.stats.prefetch_wasted += len(load.slots)

    def get(self, layer: int, expert: int) -> ExpertSlice:
        self._ensure_open()
        key = self._validate_key(layer, expert)
        if self.cache.peek(key) is None:
            load = self.request(*key)
            if load is None:
                raise RuntimeError(f"no free slot for layer={layer}, expert={expert}")
            self._finish(load)
        if key in self._prefetched_ready:
            self._prefetched_ready.discard(key)
            self.stats.prefetch_hits += 1
        if key in self._fresh:
            self._fresh.discard(key)
            self.cache.stats.misses += 1
            return self.cache.peek(key)
        return self.cache.get(key)

    def on_block_enter(self, layer: int, x: mx.array) -> None:
        return None

    def iter_ready(
        self, layer: int, experts: Sequence[int], merge: bool = False
    ) -> Iterator[tuple[list[int], list[int]]]:
        self._ensure_open()
        remaining = list(experts)
        while remaining:
            batches: dict[int, list[int]] = {}
            for expert in remaining:
                key = (layer, expert)
                load = self._futures.get(key)
                if load is not None or self.cache.peek(key) is not None:
                    batches.setdefault(0 if merge or load is None else id(load), []).append(expert)
            if not batches and not self.request_many(layer, remaining):
                raise RuntimeError(f"no free expert slots for layer {layer}")
            for _, batch in sorted(batches.items(), key=lambda item: item[0] != 0):
                yield batch, [self.get(layer, expert).slot for expert in batch]
            served = {expert for batch in batches.values() for expert in batch}
            remaining = [expert for expert in remaining if expert not in served]

    def record_route(self, layer: int, experts: Any) -> None:
        self._ensure_open()
        layer = self._validate_key(layer, 0)[0]
        routes = np.atleast_2d(np.asarray(experts, dtype=np.int64))
        self.stats.routes += routes.size
        if not routes.size:
            return
        if routes.min() < 0 or routes.max() >= self.num_experts:
            raise IndexError(f"expert outside [0, {self.num_experts})")
        tokens, width = routes.shape
        self._routes[layer] += np.bincount(routes.reshape(-1), minlength=self.num_experts)
        age = np.repeat(np.arange(tokens - 1, -1, -1), width)
        weights = np.bincount(
            routes.reshape(-1), np.exp2(-DECAY_BITS * age), minlength=self.num_experts
        )
        selected = np.flatnonzero(weights)
        self._clock[layer] += tokens
        now = self._clock[layer] * DECAY_BITS
        heat = np.logaddexp2(self._heat[layer, selected], np.log2(weights[selected]) + now)
        self._heat[layer, selected] = heat
        for expert, score in zip(selected.tolist(), heat.tolist(), strict=True):
            self._rank((layer, expert), score)

    def _rank(self, key: ExpertKey, score: float) -> None:
        if self.cache.policy == "decay":
            self.cache.rescore(key, score)
        elif self.cache.policy == "adaptive":
            self.cache.mark_hot(key, self._routes[key] >= HOT_ROUTES)

    def prefetch_predictions(self, layer: int, selected: Iterable[int]) -> None:
        self._ensure_open()
        layer = self._validate_key(layer, 0)[0]
        if self.prefetch_count and layer + 1 < self.num_layers:
            for expert in self.lookahead.take(layer + 1, self.prefetch_count):
                self.request(layer + 1, expert, prefetch=True)

    def snapshot(self) -> dict[str, Any]:
        out = asdict(self.stats)
        out["inflight"] = len(self._futures)
        out["completed_prefetch"] = sum(self._futures[key].done() for key in self._future_prefetch)
        out["ready_prefetch"] = len(self._prefetched_ready)
        out["prefetch_limit"] = self._max_speculative
        out["frequent_experts"] = [
            {
                "layer": flat // self.num_experts,
                "expert": flat % self.num_experts,
                "count": int(self._routes.flat[flat]),
            }
            for flat in np.argsort(-self._routes, axis=None, kind="stable")[:20].tolist()
            if self._routes.flat[flat]
        ]
        out["cache"] = self.cache.snapshot()
        return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.fence()
        self.slab.pool.close()
        self.stats.prefetch_wasted += len(self._future_prefetch) + len(self._prefetched_ready)
        self._futures.clear()
        self._draining.clear()
        self._future_prefetch.clear()
        self._prefetched_ready.clear()

    def __enter__(self) -> ExpertStore:
        self._ensure_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


@dataclass(slots=True)
class PLERow:
    weight: mx.array
    scales: mx.array | None
    biases: mx.array | None
    nbytes: int


class PLEStore:
    def __init__(
        self,
        index: SafeTensorIndex,
        budget_bytes: int,
        layer: int,
        n_shards: int,
        rows_per_shard: int,
        group_size: int = 32,
        bits: int = 4,
        policy: str = "adaptive",
        prefetch: int = 8,
    ) -> None:
        if budget_bytes < 1:
            raise ValueError("budget_bytes must be positive")
        if layer < 0:
            raise ValueError("layer must be nonnegative")
        if n_shards < 1 or rows_per_shard < 1:
            raise ValueError("n_shards and rows_per_shard must be positive")
        if group_size < 1 or bits < 1:
            raise ValueError("group_size and bits must be positive")
        self.index = index
        self.cache = ExpertCache(max_bytes=budget_bytes, policy=policy)
        self.layer = layer
        self.n_shards = n_shards
        self.rows_per_shard = rows_per_shard
        self.group_size = group_size
        self.bits = bits
        self.prefetch_count = max(0, prefetch)
        self.stats = StreamStats()
        self._futures: dict[RowKey, Future] = {}
        self._lock = threading.RLock()
        self._closed = False
        self._mlx_stream = mx.default_stream(mx.default_device())
        if self._name(0, "weight") not in index.tensors:
            raise KeyError(f"streamed PLE tensor missing: {self._name(0, 'weight')}")
        for shard in range(n_shards):
            weight = index.tensors.get(self._name(shard, "weight"))
            if weight is None:
                raise KeyError(f"streamed PLE tensor missing: {self._name(shard, 'weight')}")
            if not weight.shape or weight.shape[0] != rows_per_shard:
                raise ValueError(f"PLE shard row count mismatch: {self._name(shard, 'weight')}")
            for suffix in ("scales", "biases"):
                tensor = index.tensors.get(self._name(shard, suffix))
                if tensor is not None and (not tensor.shape or tensor.shape[0] != rows_per_shard):
                    raise ValueError(f"PLE shard row count mismatch: {self._name(shard, suffix)}")
            scales = index.tensors.get(self._name(shard, "scales"))
            biases = index.tensors.get(self._name(shard, "biases"))
            if biases is not None and scales is None:
                raise ValueError(f"PLE biases require scales for shard {shard}")
        self._row_bytes = sum(
            index.tensors[self._name(0, suffix)].row_bytes
            for suffix in ("weight", "scales", "biases")
            if self._name(0, suffix) in index.tensors
        )
        if self._row_bytes < 1:
            raise ValueError("PLE tensors must contain at least one byte per row")
        if budget_bytes < self._row_bytes:
            raise ValueError("budget_bytes must hold at least one PLE row")
        for shard in range(1, n_shards):
            shard_bytes = sum(
                index.tensors[self._name(shard, suffix)].row_bytes
                for suffix in ("weight", "scales", "biases")
                if self._name(shard, suffix) in index.tensors
            )
            if shard_bytes != self._row_bytes:
                raise ValueError("PLE shards must have equal row sizes")
        self._max_speculative = max(1, budget_bytes // max(1, self._row_bytes))

    def _name(self, shard: int, suffix: str) -> str:
        return f"model.layers.{self.layer}.ple.ple_embedding.ngram_embedding.shard_{shard}.{suffix}"

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("PLE store is closed")

    @staticmethod
    def _as_ids(gids: mx.array | np.ndarray) -> np.ndarray:
        if isinstance(gids, mx.array):
            mx.eval(gids)
        ids = np.asarray(gids)
        if not np.issubdtype(ids.dtype, np.integer):
            raise TypeError("PLE row ids must be integers")
        return ids.astype(np.int64, copy=False)

    def _keys(self, ids: np.ndarray) -> list[RowKey]:
        flat = ids.reshape(-1)
        if flat.size:
            minimum = int(flat.min())
            maximum = int(flat.max())
            total_rows = self.n_shards * self.rows_per_shard
            if minimum < 0 or maximum >= total_rows:
                raise IndexError("PLE global row outside sharded table")
        return [divmod(int(gid), self.rows_per_shard) for gid in flat]

    def _materialize(self, shard: int, value: PLERow) -> PLERow:
        value.weight = _to_mlx(value.weight, self.index.tensors[self._name(shard, "weight")].dtype)
        if value.scales is not None:
            value.scales = _to_mlx(
                value.scales, self.index.tensors[self._name(shard, "scales")].dtype
            )
        if value.biases is not None:
            value.biases = _to_mlx(
                value.biases, self.index.tensors[self._name(shard, "biases")].dtype
            )
        return value

    def _load_rows(self, shard: int, rows: tuple[int, ...]) -> dict[RowKey, PLERow]:
        t0 = time.perf_counter()
        wn = self._name(shard, "weight")
        sn = self._name(shard, "scales")
        bn = self._name(shard, "biases")
        wd = self.index.tensors[wn].dtype
        weights = self.index.read_rows_numpy(wn, rows)
        has_scales = sn in self.index.tensors
        has_biases = bn in self.index.tensors
        scales = self.index.read_rows_numpy(sn, rows) if has_scales else None
        biases = self.index.read_rows_numpy(bn, rows) if has_biases else None
        sd = self.index.tensors[sn].dtype if has_scales else ""
        bd = self.index.tensors[bn].dtype if has_biases else ""
        row_bytes = self.index.tensors[wn].row_bytes
        if scales is not None:
            row_bytes += self.index.tensors[sn].row_bytes
        if biases is not None:
            row_bytes += self.index.tensors[bn].row_bytes
        out = {}
        for i, row in enumerate(rows):
            out[(shard, row)] = PLERow(
                _to_mlx(weights[i], wd, self._mlx_stream),
                None if scales is None else _to_mlx(scales[i], sd, self._mlx_stream),
                None if biases is None else _to_mlx(biases[i], bd, self._mlx_stream),
                row_bytes,
            )
        with self._lock:
            self.stats.loads += len(rows)
            self.stats.loaded_bytes += len(rows) * row_bytes
            self.stats.load_seconds += time.perf_counter() - t0
        return out

    def _submit_group(self, shard: int, rows: Iterable[int], prefetch: bool) -> None:
        missing = tuple(
            sorted(
                set(
                    int(r)
                    for r in rows
                    if self.cache.peek((shard, int(r))) is None
                    and (shard, int(r)) not in self._futures
                )
            )
        )
        if prefetch:
            slots = self._max_speculative - len(self._futures)
            missing = missing[: max(0, slots)]
        if not missing:
            return
        group_future = self.index.executor.submit(self._load_rows, shard, missing)
        for row in missing:
            child: Future = Future()
            self._futures[(shard, row)] = child
        if prefetch:
            self.stats.prefetch_submitted += len(missing)

        def finish(future):
            try:
                values = future.result()
                for key, value in values.items():
                    with self._lock:
                        child = self._futures.get(key)
                        if child is not None and not child.done():
                            child.set_result((value, prefetch))
            except Exception as error:
                with self._lock:
                    for row in missing:
                        child = self._futures.get((shard, row))
                        if child is not None and not child.done():
                            child.set_exception(error)

        group_future.add_done_callback(finish)

    def prefetch_rows(self, gids: mx.array | np.ndarray) -> None:
        self._ensure_open()
        if not self.prefetch_count:
            return
        ids = self._as_ids(gids)
        groups: defaultdict[int, list[int]] = defaultdict(list)
        for shard, row in dict.fromkeys(self._keys(ids)):
            groups[shard].append(row)
        with self._lock:
            for shard, rows in groups.items():
                self._submit_group(shard, rows, True)

    def get_rows(self, gids: mx.array | np.ndarray) -> mx.array:
        self._ensure_open()
        ids = self._as_ids(gids)
        keys = self._keys(ids)
        unique_keys = tuple(dict.fromkeys(keys))
        with self._lock:
            self.stats.rows_requested += len(keys)
            self.stats.unique_rows += len(unique_keys)
        values: dict[RowKey, PLERow] = {}
        groups: defaultdict[int, list[int]] = defaultdict(list)
        for shard, row in unique_keys:
            cached = self.cache.get((shard, row))
            if cached is None:
                groups[shard].append(row)
            else:
                values[(shard, row)] = cached
        with self._lock:
            for shard, rows in groups.items():
                self._submit_group(shard, rows, False)
        for key in unique_keys:
            if key in values:
                continue
            value = self.cache.get(key, count_miss=False)
            if value is None:
                with self._lock:
                    future = self._futures.get(key)
                if future is None:
                    shard, row = key
                    value = self._materialize(shard, self._load_rows(shard, (row,))[key])
                    self.cache.put(key, value, value.nbytes)
                    values[key] = value
                    continue
                wait_started = time.perf_counter()
                try:
                    value, prefetched = future.result()
                except Exception:
                    with self._lock:
                        if self._futures.get(key) is future:
                            self._futures.pop(key, None)
                    raise
                waited = time.perf_counter() - wait_started
                with self._lock:
                    self.stats.wait_seconds += waited
                shard, _ = key
                try:
                    value = self._materialize(shard, value)
                except Exception:
                    with self._lock:
                        if self._futures.get(key) is future:
                            self._futures.pop(key, None)
                    raise
                with self._lock:
                    if self._futures.get(key) is not future:
                        cached = self.cache.get(key)
                        values[key] = value if cached is None else cached
                        continue
                    self._futures.pop(key, None)
                    if prefetched:
                        self.stats.prefetch_hits += 1
                self.cache.put(key, value, value.nbytes)
            values[key] = value
        if not keys:
            width = self._embedding_width()
            return mx.zeros((*ids.shape, width), dtype=mx.float32)
        unique = list(values)
        rows = [values[key] for key in unique]
        weights = mx.stack([row.weight for row in rows])
        if rows[0].scales is not None:
            scales = mx.stack([row.scales for row in rows])
            biases = None if rows[0].biases is None else mx.stack([row.biases for row in rows])
            weights = mx.dequantize(
                weights, scales, biases, group_size=self.group_size, bits=self.bits
            )
        lookup = {key: i for i, key in enumerate(unique)}
        positions = mx.array([lookup[key] for key in keys])
        return mx.take(weights, positions, axis=0).reshape(*ids.shape, -1)

    def _embedding_width(self) -> int:
        scales_name = self._name(0, "scales")
        return (
            self.index.tensors[scales_name].shape[-1] * self.group_size
            if scales_name in self.index.tensors
            else self.index.tensors[self._name(0, "weight")].shape[-1]
        )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            out = asdict(self.stats)
            out["inflight"] = len(self._futures)
        out["cache"] = self.cache.snapshot()
        return out

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self.stats.prefetch_wasted += len(self._futures)
            futures = list(self._futures.values())
            self._futures.clear()
        for future in futures:
            future.cancel()

    def __enter__(self) -> PLEStore:
        self._ensure_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
