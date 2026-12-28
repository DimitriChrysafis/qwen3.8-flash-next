from __future__ import annotations

import contextlib
import math
import time
from collections import OrderedDict, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from operator import index as to_index
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .expert_cache import ExpertCache
from .storage import MLX_DTYPES, NUMPY_DTYPES, SafeTensorIndex, Segment

ExpertKey = tuple[int, int]

HOT_ROUTES = 4
LOOKAHEAD_RATE = 0.1
MAX_RANK_CREDIT = 4
DECAY_BITS = -math.log2(0.95)
LOAD_CHUNK = 32
PLE_WORKERS = 64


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
    return routed.reshape(shared.shape).astype(shared.dtype) + shared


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
        self._compiled_mix = mx.compile(self._mix)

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

    def __call__(self, x: mx.array, slots: Sequence[int] | np.ndarray) -> mx.array:
        return self._apply(x, mx.array(slots, dtype=mx.uint32))

    def mix(self, x: mx.array, slots: list[int], weights: mx.array, shared: mx.array) -> mx.array:
        return self._compiled_mix(x, mx.array(slots, dtype=mx.uint32), weights, shared)

    def _mix(self, x: mx.array, slots: mx.array, weights: mx.array, shared: mx.array) -> mx.array:
        return mix_experts(self._apply(x.reshape(1, 1, -1), slots), weights, shared)

    def _apply(self, x: mx.array, outer: mx.array) -> mx.array:
        inner = mx.stack([outer * 2, outer * 2 + 1])
        gate, up = self._linear(x[None], self._inner, inner)
        return self._linear(nn.silu(gate) * up, self._outer, outer).astype(x.dtype)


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
        self._forecasts: dict[int, tuple[np.ndarray, list[int]]] = {}
        self._credit: list[list[int]] = [[] for _ in range(num_layers)]
        self._pending: tuple[int, mx.array] | None = None

    def propose(self, layer: int, logits: mx.array) -> None:
        self._pending = (layer, logits)

    def start(self, *others: mx.array) -> None:
        pending = () if self._pending is None else (self._pending[1],)
        mx.async_eval(*pending, *others)

    def take(self, layer: int, count: int, *, io_bound: bool = False) -> list[int]:
        pending, self._pending = self._pending, None
        if pending is None or pending[0] != layer:
            return []
        raw = self._centered(pending[1])
        scores = raw + self._bias[layer]
        count = min(count, scores.shape[1])
        best = np.argpartition(-scores, count - 1, axis=-1)[:, :count]
        if len(best) == 1:
            chosen = best[0]
            ranked = chosen[np.lexsort((chosen, -scores[0, chosen]))].tolist()
            self._forecasts[layer] = raw, ranked
            if len(self._credit[layer]) != count:
                self._credit[layer] = [MAX_RANK_CREDIT // 2] * count
            if io_bound:
                return ranked
            credit = self._credit[layer]
            return [expert for rank, expert in enumerate(ranked) if credit[rank] >= 0]
        self._forecasts[layer] = raw, []
        votes = np.bincount(best.reshape(-1))
        chosen = np.flatnonzero(votes)
        order = np.lexsort((-scores[:, chosen].max(0), -votes[chosen]))
        return chosen[order].tolist()

    def observe(self, layer: int, logits: mx.array, selected: Sequence[int] = ()) -> None:
        forecast = self._forecasts.pop(layer, None)
        if forecast is None:
            return
        raw, ranked = forecast
        if ranked and len(selected):
            credit = self._credit[layer]
            for rank, expert in enumerate(ranked):
                change = 1 if expert in selected else -1
                credit[rank] = min(MAX_RANK_CREDIT, max(-MAX_RANK_CREDIT, credit[rank] + change))
        tokens = len(raw)
        self._seen[layer] += tokens
        rate = max(1 - (1 - LOOKAHEAD_RATE) ** tokens, tokens / self._seen[layer])
        drift = (self._centered(logits) - raw).mean(0)
        self._bias[layer] += rate * (drift - self._bias[layer])

    def _centered(self, logits: mx.array) -> np.ndarray:
        out = np.array(logits, dtype=np.float32).reshape(-1, self._bias.shape[1])
        return out - out.mean(-1, keepdims=True)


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
        self._last_step = time.perf_counter()
        self._last_wait = 0.0
        self._io_bound = False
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
        self.build_early = False
        self._unread: list[tuple[int, list[int]]] = []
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

    def _take_slots(self, count: int, prefetch: bool) -> list[int]:
        if not count:
            return []
        if len(self._free) < count and self._draining:
            self._drain()
        slots = [self._free.pop() for _ in range(min(count, len(self._free)))]
        if len(slots) < count:
            slots += self._evict(count - len(slots), self._needed | self._busy)
        if len(slots) < count and self._busy and not prefetch:
            self.fence()
            slots += self._evict(count - len(slots), self._needed)
        return slots

    def _evict(self, count: int, keep: set[ExpertKey]) -> list[int]:
        slots = []
        for key, value in self.cache.evict(count, keep):
            self._fresh.discard(key)
            if key in self._prefetched_ready:
                self._prefetched_ready.discard(key)
                self.stats.prefetch_wasted += 1
            slots.append(value.slot)
        return slots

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
        self.settle()
        if self._pending:
            mx.eval(self._pending)
            self._pending.clear()
        self._busy.clear()

    def slots_before_read(self, layer: int, experts: list[int]) -> list[int] | None:
        slots = []
        for expert in experts:
            key = (layer, expert)
            load = self._futures.get(key)
            value = self.cache.peek(key) if load is None else None
            if load is None and value is None:
                return None
            slots.append(value.slot if load is None else load.slots[key])
        self._unread.append((layer, experts))
        return slots

    def settle(self) -> None:
        unread, self._unread = self._unread, []
        for layer, experts in unread:
            for expert in experts:
                self.get(layer, expert)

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
        return self._request_keys(layer, keys, prefetch)

    def _request_keys(
        self, layer: int, keys: Iterable[ExpertKey], prefetch: bool
    ) -> dict[ExpertKey, ExpertLoad]:
        missing = [k for k in keys if k not in self._futures and self.cache.peek(k) is None]
        if prefetch:
            missing = missing[: max(0, self._max_speculative - len(self._future_prefetch))]
        if not missing:
            return {}
        slots = self._take_slots(len(missing), prefetch)
        started: dict[ExpertKey, ExpertLoad] = {}
        size = 1 if prefetch else LOAD_CHUNK
        try:
            for start in range(0, len(slots), size):
                batch = slots[start : start + size]
                chunk = dict(zip(missing[start : start + len(batch)], batch, strict=True))
                rows = [expert for _, expert in chunk]
                ticket = self.slab.pool.load(layer, rows, batch, prefetch)
                started.update(dict.fromkeys(chunk, ExpertLoad(ticket, chunk, prefetch)))
        except BaseException:
            for load in {id(load): load for load in started.values()}.values():
                with contextlib.suppress(Exception):
                    load.result()
            self._free.extend(slots)
            raise
        self._futures.update(started)
        if prefetch:
            self._future_prefetch.update(started)
            self.stats.prefetch_submitted += len(started)
        return started

    def request(self, layer: int, expert: int, prefetch: bool = False) -> ExpertLoad | None:
        self._ensure_open()
        key = self._validate_key(layer, expert)
        return self._futures.get(key) or self._request_keys(layer, [key], prefetch).get(key)

    def prepare(self, layer: int, experts: Iterable[int]) -> None:
        self._ensure_open()
        self._needed = {self._validate_key(layer, expert) for expert in experts}
        self._cancel_stale(layer)
        self._harvest_prefetches()
        self._request_keys(layer, sorted(self._needed), False)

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
            self.cache.put(
                key,
                value,
                value.nbytes,
                pin=key in self._pinned,
                hot=self.cache.policy == "adaptive" and bool(self._routes[key] >= HOT_ROUTES),
                score=float(self._heat[key]) if self.cache.policy == "decay" else 0.0,
            )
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
        self, layer: int, experts: Sequence[int]
    ) -> Iterator[tuple[list[int], list[int]]]:
        self._ensure_open()
        remaining = list(experts)
        while remaining:
            loads = {expert: self._futures.get((layer, expert)) for expert in remaining}
            started = [
                expert
                for expert, load in loads.items()
                if load is not None or self.cache.peek((layer, expert)) is not None
            ]
            if not started and not self.request_many(layer, remaining):
                raise RuntimeError(f"no free expert slots for layer {layer}")
            done = {id(load): load is None or load.done() for load in loads.values()}
            batch = [expert for expert in started if done[id(loads[expert])]]
            batch = batch or [e for e in started if loads[e] is loads[started[0]]]
            if batch:
                yield batch, [self.get(layer, expert).slot for expert in batch]
                served = set(batch)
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
        flat = routes.reshape(-1)
        counts = np.bincount(flat, minlength=self.num_experts)
        self._routes[layer] += counts
        if self.cache.policy == "adaptive":
            for expert in np.flatnonzero(counts).tolist():
                self.cache.mark_hot((layer, expert), self._routes[layer, expert] >= HOT_ROUTES)
        if self.cache.policy != "decay":
            return
        self._clock[layer] += tokens
        if tokens == 1:
            weights = counts
        else:
            age = np.repeat(np.arange(tokens - 1, -1, -1), width)
            weights = np.bincount(flat, np.exp2(-DECAY_BITS * age))
        selected = np.flatnonzero(weights)
        now = self._clock[layer] * DECAY_BITS + np.log2(weights[selected])
        heat = np.logaddexp2(self._heat[layer, selected], now)
        self._heat[layer, selected] = heat
        for expert, score in zip(selected.tolist(), heat.tolist(), strict=True):
            self.cache.rescore((layer, expert), score)

    def prefetch_predictions(self, layer: int, selected: Iterable[int]) -> None:
        self._ensure_open()
        layer = self._validate_key(layer, 0)[0]
        if self.prefetch_count and layer + 1 < self.num_layers:
            if layer == 0:
                now, waited = time.perf_counter(), self.stats.wait_seconds
                self._io_bound = 2 * (waited - self._last_wait) > now - self._last_step
                self._last_step, self._last_wait = now, waited
            guesses = self.lookahead.take(layer + 1, self.prefetch_count, io_bound=self._io_bound)
            self.request_many(layer + 1, guesses, prefetch=True)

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
        self._unread.clear()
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
class _PLERows:
    shape: tuple[int, ...]
    rows: list[int]
    inverse: np.ndarray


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
        self.budget_bytes = budget_bytes
        self.layer = layer
        self.n_shards = n_shards
        self.rows_per_shard = rows_per_shard
        self.group_size = group_size
        self.bits = bits
        self.prefetch_count = max(0, prefetch)
        self.stats = StreamStats()
        self._closed = False
        if self._name(0, "weight") not in index.tensors:
            raise KeyError(f"streamed PLE tensor missing: {self._name(0, 'weight')}")
        suffixes = [
            suffix
            for suffix in ("weight", "scales", "biases")
            if self._name(0, suffix) in index.tensors
        ]
        if suffixes == ["weight", "biases"]:
            raise ValueError("PLE biases require scales for shard 0")
        first = [index.tensors[self._name(0, suffix)] for suffix in suffixes]
        for shard in range(n_shards):
            for suffix, expected in zip(suffixes, first, strict=True):
                info = index.tensors.get(self._name(shard, suffix))
                if info is None:
                    raise KeyError(f"streamed PLE tensor missing: {self._name(shard, suffix)}")
                if not info.shape or info.shape[0] != rows_per_shard:
                    raise ValueError(f"PLE shard row count mismatch: {info.name}")
                if info.row_bytes != expected.row_bytes or info.dtype != expected.dtype:
                    raise ValueError("PLE shards must have equal row sizes")
        self._row_bytes = sum(info.row_bytes for info in first)
        if self._row_bytes < 1:
            raise ValueError("PLE tensors must contain at least one byte per row")
        if budget_bytes < self._row_bytes:
            raise ValueError("budget_bytes must hold at least one PLE row")
        self.capacity = min(budget_bytes // self._row_bytes, n_shards * rows_per_shard)
        self._dtypes = [info.dtype for info in first]
        self._buffers = [
            np.empty((self.capacity, *info.shape[1:]), dtype=NUMPY_DTYPES[info.dtype])
            for info in first
        ]
        self._pool = index.open_pool(
            self._buffers,
            [
                [index.segment(self._name(shard, suffix), i) for i, suffix in enumerate(suffixes)]
                for shard in range(n_shards)
            ],
            min(PLE_WORKERS, self.capacity * len(suffixes)),
        )
        self._slots: OrderedDict[int, int] = OrderedDict()
        self._free: list[int] = []
        self._used = 0
        self._loading: dict[int, tuple[Any, bool]] = {}
        self._hits = self._misses = self._evictions = 0

    def _name(self, shard: int, suffix: str) -> str:
        return f"model.layers.{self.layer}.ple.ple_embedding.ngram_embedding.shard_{shard}.{suffix}"

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("PLE store is closed")

    def _plan(self, gids: mx.array | np.ndarray) -> _PLERows:
        ids = np.asarray(gids)
        if not np.issubdtype(ids.dtype, np.integer):
            raise TypeError("PLE row ids must be integers")
        if ids.size and (ids.min() < 0 or ids.max() >= self.n_shards * self.rows_per_shard):
            raise IndexError("PLE global row outside sharded table")
        unique, inverse = np.unique(ids, return_inverse=True)
        return _PLERows(ids.shape, unique.tolist(), inverse.reshape(-1))

    def _take_slot(self) -> int:
        if self._free:
            return self._free.pop()
        if self._used < self.capacity:
            self._used += 1
            return self._used - 1
        victim = next((row for row in self._slots if row not in self._loading), None)
        if victim is None:
            victim = next(iter(self._slots))
            with contextlib.suppress(OSError):
                self._loading.pop(victim)[0].result()
            self.stats.prefetch_wasted += 1
        self._evictions += 1
        return self._slots.pop(victim)

    def _load(self, rows: list[int], prefetch: bool) -> None:
        shards: defaultdict[int, list[int]] = defaultdict(list)
        for row in rows:
            shards[row // self.rows_per_shard].append(row)
        for shard, members in shards.items():
            slots = [self._take_slot() for _ in members]
            base = shard * self.rows_per_shard
            try:
                ticket = self._pool.load(shard, [row - base for row in members], slots)
            except BaseException:
                self._free.extend(slots)
                raise
            self.stats.loads += len(members)
            self.stats.loaded_bytes += len(members) * self._row_bytes
            if prefetch:
                self._misses += len(members)
                self.stats.prefetch_submitted += len(members)
            for row, slot in zip(members, slots, strict=True):
                self._slots[row] = slot
                self._loading[row] = ticket, prefetch

    def _finish(self, rows: list[int]) -> list[int]:
        started = time.perf_counter()
        previous = None
        for row in rows:
            ticket, prefetched = self._loading.get(row, (None, False))
            if ticket is None:
                continue
            if ticket is not previous:
                try:
                    ticket.result()
                except Exception:
                    failed = [r for r, (t, _) in self._loading.items() if t is ticket]
                    for sibling in failed:
                        del self._loading[sibling]
                        self._free.append(self._slots.pop(sibling))
                    raise
                previous = ticket
            del self._loading[row]
            self.stats.prefetch_hits += prefetched
        self.stats.wait_seconds += time.perf_counter() - started
        for row in rows:
            self._slots.move_to_end(row)
        return [self._slots[row] for row in rows]

    def prefetch_rows(self, gids: mx.array | np.ndarray) -> _PLERows:
        self._ensure_open()
        plan = self._plan(gids)
        if self.prefetch_count:
            available = self.capacity - len(self._loading)
            missing = []
            for row in plan.rows:
                if row in self._slots:
                    self._slots.move_to_end(row)
                    if row not in self._loading:
                        available -= 1
                elif len(missing) < available:
                    missing.append(row)
            self._load(missing[:available], True)
        return plan

    def get_rows(self, gids: mx.array | np.ndarray | _PLERows) -> mx.array:
        self._ensure_open()
        plan = gids if isinstance(gids, _PLERows) else self._plan(gids)
        rows, inverse = plan.rows, plan.inverse
        self.stats.rows_requested += inverse.size
        self.stats.unique_rows += len(rows)
        present = [i for i, row in enumerate(rows) if row in self._slots]
        absent = [i for i, row in enumerate(rows) if row not in self._slots]
        self._hits += sum(rows[i] not in self._loading for i in present)
        self._misses += len(absent)
        if not absent or (not present and len(rows) <= self.capacity):
            if absent:
                self._load(rows, False)
            slots = self._finish(rows)
            positions = np.asarray(slots, dtype=np.intp)[inverse]
            parts = (buffer[positions] for buffer in self._buffers)
        else:
            staged = [np.empty((len(rows), *b.shape[1:]), dtype=b.dtype) for b in self._buffers]
            self._copy(rows, present, staged)
            for start in range(0, len(absent), self.capacity):
                batch = absent[start : start + self.capacity]
                self._load([rows[i] for i in batch], False)
                self._copy(rows, batch, staged)
            parts = (part[inverse] for part in staged)
        weights, *quantized = (
            mx.array(part).view(MLX_DTYPES[dtype])
            for part, dtype in zip(parts, self._dtypes, strict=True)
        )
        if quantized:
            weights = mx.dequantize(weights, *quantized, group_size=self.group_size, bits=self.bits)
        return weights.reshape(*plan.shape, weights.shape[-1])

    def _copy(self, rows: list[int], positions: list[int], parts: list[np.ndarray]) -> None:
        if not positions:
            return
        members = [rows[i] for i in positions]
        slots = self._finish(members)
        for part, buffer in zip(parts, self._buffers, strict=True):
            part[positions] = buffer[slots]

    def snapshot(self) -> dict[str, Any]:
        out = asdict(self.stats)
        out["inflight"] = len(self._loading)
        out["cache"] = {
            "size": len(self._slots),
            "bytes": len(self._slots) * self._row_bytes,
            "max_bytes": self.budget_bytes,
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
        }
        return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._pool.close()
        self.stats.prefetch_wasted += len(self._loading)
        self._loading.clear()

    def __enter__(self) -> PLEStore:
        self._ensure_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
