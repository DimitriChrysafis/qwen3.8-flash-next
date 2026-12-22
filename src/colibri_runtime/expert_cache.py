from __future__ import annotations

import heapq
import threading
from collections.abc import Container, Hashable
from dataclasses import asdict, dataclass
from time import monotonic
from typing import Any

_HeapItem = tuple[float, float, int, Hashable, int]
_HeapPair = tuple[list[_HeapItem], list[_HeapItem]]


@dataclass(slots=True)
class CacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    pinned: int = 0
    bytes: int = 0
    peak_bytes: int = 0
    rejected: int = 0


@dataclass(slots=True)
class _Entry:
    value: Any
    nbytes: int
    pinned: bool
    hot: bool
    frequency: int
    touched: float
    seq: int = 0
    version: int = 0
    score: float = 0.0


class ExpertCache:
    def __init__(
        self,
        max_items: int | None = None,
        max_bytes: int | None = None,
        policy: str = "adaptive",
        partitions: int | None = None,
    ) -> None:
        if max_items is None and max_bytes is None:
            raise ValueError("max_items or max_bytes is required")
        if max_items is not None and max_items < 1:
            raise ValueError("max_items must be positive")
        if max_bytes is not None and max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        if policy not in {"lru", "lfu", "adaptive", "decay"}:
            raise ValueError("policy must be lru, lfu, adaptive, or decay")
        if partitions is not None and partitions < 1:
            raise ValueError("partitions must be positive")
        self.max_items = max_items
        self.max_bytes = max_bytes
        self.policy = policy
        self.partitions = partitions
        self._fair_bytes = (
            max_bytes / partitions
            if partitions is not None and max_bytes is not None and policy != "decay"
            else None
        )
        self._items: dict[Hashable, _Entry] = {}
        self._partition_usage: dict[Hashable, int] = {}
        self._over_fair: set[Hashable] = set()
        self._global_heaps: _HeapPair = ([], [])
        self._part_heaps: dict[Hashable, _HeapPair] = {}
        self._seq = 0
        self._pinned_count = 0
        self._hot_count = 0
        self._unpinned_bytes = 0
        self.stats = CacheStats()
        self._lock = threading.RLock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def _score(self, entry: _Entry) -> float:
        if self.policy == "decay":
            return entry.score
        if self.policy == "lru":
            return 0.0
        if self.policy == "lfu":
            return float(entry.frequency)
        return (entry.frequency + (4 if entry.hot else 0)) / (
            entry.nbytes if entry.nbytes > 0 else 1
        )

    def _push_heaps(self, key: Hashable, entry: _Entry) -> None:
        if entry.pinned:
            return
        hot_idx = 1 if entry.hot else 0
        item = (self._score(entry), entry.touched, entry.seq, key, entry.version)
        gheap = self._global_heaps[hot_idx]
        heapq.heappush(gheap, item)
        if self._fair_bytes is not None:
            part = self._partition(key)
            pheaps = self._part_heaps.get(part)
            if pheaps is None:
                pheaps = ([], [])
                self._part_heaps[part] = pheaps
            heapq.heappush(pheaps[hot_idx], item)

    def _compact_if_bloated(self) -> None:
        live = len(self._items) - self._pinned_count
        limit = max(256, live * 4)
        if len(self._global_heaps[0]) + len(self._global_heaps[1]) <= limit:
            return
        g0: list[tuple[float, float, int, Hashable, int]] = []
        g1: list[tuple[float, float, int, Hashable, int]] = []
        if self._fair_bytes is not None:
            self._part_heaps.clear()
        for key, entry in self._items.items():
            if entry.pinned:
                continue
            item = (self._score(entry), entry.touched, entry.seq, key, entry.version)
            if entry.hot:
                g1.append(item)
            else:
                g0.append(item)
            if self._fair_bytes is not None:
                part = self._partition(key)
                pheaps = self._part_heaps.get(part)
                if pheaps is None:
                    pheaps = ([], [])
                    self._part_heaps[part] = pheaps
                pheaps[1 if entry.hot else 0].append(item)
        heapq.heapify(g0)
        heapq.heapify(g1)
        self._global_heaps = (g0, g1)
        if self._fair_bytes is not None:
            for p0, p1 in self._part_heaps.values():
                heapq.heapify(p0)
                heapq.heapify(p1)

    def _peek_valid(
        self, heap: list[tuple[float, float, int, Hashable, int]], want_hot: bool
    ) -> tuple[float, float, int, Hashable, int] | None:
        items = self._items
        while heap:
            top = heap[0]
            entry = items.get(top[3])
            if (
                entry is not None
                and not entry.pinned
                and entry.hot is want_hot
                and entry.version == top[4]
            ):
                return top
            heapq.heappop(heap)
        return None

    def get(self, key: Hashable, count_miss: bool = True) -> Any | None:
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                if count_miss:
                    self.stats.misses += 1
                return None
            if self.policy == "decay":
                entry.frequency += 1
                self.stats.hits += 1
                return entry.value
            self._seq += 1
            entry.frequency += 1
            entry.touched = monotonic()
            entry.seq = self._seq
            entry.version = self._seq
            self.stats.hits += 1
            if not entry.pinned:
                self._push_heaps(key, entry)
                self._compact_if_bloated()
            return entry.value

    def rescore(self, key: Hashable, score: float) -> bool:
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                return False
            self._seq += 1
            entry.score = score
            entry.version = self._seq
            if not entry.pinned:
                self._push_heaps(key, entry)
                self._compact_if_bloated()
            return True

    def peek(self, key: Hashable) -> Any | None:
        with self._lock:
            entry = self._items.get(key)
            return None if entry is None else entry.value

    def put(
        self,
        key: Hashable,
        value: Any,
        nbytes: int | None = None,
        pin: bool = False,
        hot: bool = False,
    ) -> bool:
        size = int(nbytes if nbytes is not None else getattr(value, "nbytes", 1))
        if size < 0:
            raise ValueError("nbytes must be nonnegative")
        if self.max_bytes is not None and size > self.max_bytes:
            with self._lock:
                self.stats.rejected += 1
            return False
        with self._lock:
            old = self._items.get(key)
            pinned_bytes_other = (self.stats.bytes - self._unpinned_bytes) - (
                old.nbytes if (old is not None and old.pinned) else 0
            )
            pinned_count_other = self._pinned_count - (1 if (old is not None and old.pinned) else 0)
            if (self.max_bytes is not None and pinned_bytes_other + size > self.max_bytes) or (
                self.max_items is not None and pinned_count_other + 1 > self.max_items
            ):
                self.stats.rejected += 1
                return False

            if old is not None:
                self._items.pop(key)
                self._remove_entry_accounting(key, old)
                pin = pin or old.pinned
                hot = hot or old.hot

            evictions = 0
            while (self.max_items is not None and len(self._items) + 1 > self.max_items) or (
                self.max_bytes is not None and self.stats.bytes + size > self.max_bytes
            ):
                victim = self._victim()
                if victim is None:
                    self.stats.rejected += 1
                    return False
                entry = self._items.pop(victim)
                self._remove_entry_accounting(victim, entry)
                evictions += 1

            self._seq += 1
            new_entry = _Entry(value, size, pin, hot, 1, monotonic(), self._seq, self._seq)
            self._items[key] = new_entry
            self.stats.bytes += size
            if pin:
                self._pinned_count += 1
            else:
                self._unpinned_bytes += size
            if hot:
                self._hot_count += 1
            self.stats.pinned = self._pinned_count
            self._adjust_partition(key, size)
            self.stats.evictions += evictions
            if self.stats.bytes > self.stats.peak_bytes:
                self.stats.peak_bytes = self.stats.bytes
            if not pin:
                self._push_heaps(key, new_entry)
                self._compact_if_bloated()
            return True

    def pin(self, key: Hashable) -> bool:
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                return False
            if not entry.pinned:
                self._seq += 1
                entry.pinned = True
                entry.version = self._seq
                self._pinned_count += 1
                self._unpinned_bytes -= entry.nbytes
                self.stats.pinned = self._pinned_count
            return True

    def unpin(self, key: Hashable) -> bool:
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                return False
            if entry.pinned:
                self._seq += 1
                entry.pinned = False
                entry.version = self._seq
                self._pinned_count -= 1
                self._unpinned_bytes += entry.nbytes
                self.stats.pinned = self._pinned_count
                self._push_heaps(key, entry)
                self._evict_if_needed()
                self._compact_if_bloated()
            return True

    def mark_hot(self, key: Hashable, hot: bool = True) -> bool:
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                return False
            hot = bool(hot)
            if entry.hot != hot:
                self._seq += 1
                entry.hot = hot
                entry.version = self._seq
                self._hot_count += 1 if hot else -1
                if not entry.pinned:
                    self._push_heaps(key, entry)
                    self._compact_if_bloated()
            return True

    def _remove_entry_accounting(self, key: Hashable, entry: _Entry) -> None:
        self.stats.bytes -= entry.nbytes
        if entry.pinned:
            self._pinned_count -= 1
            self.stats.pinned = self._pinned_count
        else:
            self._unpinned_bytes -= entry.nbytes
        if entry.hot:
            self._hot_count -= 1
        self._adjust_partition(key, -entry.nbytes)

    def _over(self) -> bool:
        return (self.max_items is not None and len(self._items) > self.max_items) or (
            self.max_bytes is not None and self.stats.bytes > self.max_bytes
        )

    @staticmethod
    def _partition(key: Hashable) -> Hashable | None:
        return key[0] if isinstance(key, tuple) and key else None

    def _adjust_partition(self, key: Hashable, delta: int) -> None:
        partition = self._partition(key)
        value = self._partition_usage.get(partition, 0) + delta
        if value:
            self._partition_usage[partition] = value
        else:
            self._partition_usage.pop(partition, None)
        fair = self._fair_bytes
        if fair is not None:
            if value > fair:
                self._over_fair.add(partition)
            else:
                self._over_fair.discard(partition)

    def _partition_bytes(self) -> dict[Hashable | None, int]:
        return dict(self._partition_usage)

    def _victim(self) -> Hashable | None:
        if self._pinned_count >= len(self._items):
            return None
        if self._fair_bytes is not None and self._over_fair:
            for hot_idx, want_hot in ((0, False), (1, True)):
                best: tuple[float, float, int, Hashable, int] | None = None
                for part in self._over_fair:
                    pheaps = self._part_heaps.get(part)
                    if pheaps is None:
                        continue
                    top = self._peek_valid(pheaps[hot_idx], want_hot)
                    if top is None:
                        continue
                    if best is None or top[:3] < best[:3]:
                        best = top
                if best is not None:
                    return best[3]
        for hot_idx, want_hot in ((0, False), (1, True)):
            top = self._peek_valid(self._global_heaps[hot_idx], want_hot)
            if top is not None:
                return top[3]
        return None

    def evict(self, count: int, keep: Container[Hashable] = ()) -> list[tuple[Hashable, Any]]:
        with self._lock:
            held = []
            evicted = []
            while len(evicted) < count and (victim := self._victim()) is not None:
                if victim in keep:
                    self.pin(victim)
                    held.append(victim)
                    continue
                entry = self._items.pop(victim)
                self._remove_entry_accounting(victim, entry)
                self.stats.evictions += 1
                evicted.append((victim, entry.value))
            for key in held:
                self.unpin(key)
            return evicted

    def _evict_if_needed(self) -> None:
        while self._over():
            victim = self._victim()
            if victim is None:
                break
            entry = self._items.pop(victim)
            self._remove_entry_accounting(victim, entry)
            self.stats.evictions += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            out = asdict(self.stats)
            out.update(
                size=len(self._items),
                hot=self._hot_count,
                max_items=self.max_items,
                max_bytes=self.max_bytes,
                policy=self.policy,
                partitions=self.partitions,
            )
            if self.partitions is not None:
                out["partition_bytes"] = {
                    str(key): value for key, value in self._partition_bytes().items()
                }
            return out
