import pytest

from colibri_runtime import ExpertCache, NgramDiskCache


def test_expert_cache_eviction_and_pinning() -> None:
    c = ExpertCache(max_items=2)
    c.put("a", 1)
    c.put("b", 2, pin=True)
    c.put("c", 3)
    assert c.get("a") is None
    assert c.get("b") == 2
    assert c.get("c") == 3
    snap = c.snapshot()
    assert snap["evictions"] >= 1
    assert snap["pinned"] == 1


def test_layer_partition_evicts_overrepresented_layer() -> None:
    c = ExpertCache(max_bytes=4, partitions=2)
    c.put((0, "a"), 1, 1)
    c.put((0, "b"), 2, 1)
    c.put((0, "c"), 3, 1)
    c.put((1, "a"), 4, 1)
    c.put((1, "b"), 5, 1)
    assert c.peek((0, "a")) is None
    assert c.peek((1, "a")) == 4
    assert c.peek((1, "b")) == 5
    assert c.snapshot()["partition_bytes"] == {"0": 2, "1": 2}


def test_rejected_replacement_preserves_existing_value() -> None:
    cache = ExpertCache(max_bytes=2)
    assert cache.put("key", "old", nbytes=2)
    assert not cache.put("key", "new", nbytes=3)
    assert cache.get("key") == "old"
    snapshot = cache.snapshot()
    assert snapshot["rejected"] == 1
    assert snapshot["evictions"] == 0
    assert snapshot["bytes"] == 2


def test_reinsert_after_eviction_uses_fresh_version() -> None:
    cache = ExpertCache(max_bytes=4, policy="lru")
    assert cache.put("a", 1, nbytes=2)
    assert cache.put("b", 2, nbytes=2)
    assert cache.put("c", 3, nbytes=2)
    assert cache.peek("a") is None
    assert cache.put("a", 4, nbytes=2)
    assert cache.peek("b") is None
    assert cache.put("d", 5, nbytes=2)
    assert cache.peek("c") is None
    assert cache.peek("a") == 4
    assert cache.peek("d") == 5


def test_pinned_rejection_preserves_unpinned_entries() -> None:
    cache = ExpertCache(max_bytes=4, policy="adaptive", partitions=2)
    assert cache.put((0, 0), "p", nbytes=3, pin=True)
    assert cache.put((0, 1), "u", nbytes=1)
    assert not cache.put((1, 0), "too_big", nbytes=2)
    assert cache.peek((0, 0)) == "p"
    assert cache.peek((0, 1)) == "u"
    assert cache.snapshot()["evictions"] == 0
    assert cache.snapshot()["rejected"] == 1


def test_cache_requires_positive_limits() -> None:
    with pytest.raises(ValueError, match="max_items"):
        ExpertCache(max_items=0)
    with pytest.raises(ValueError, match="max_bytes"):
        ExpertCache(max_bytes=0)


def test_ngram_disk_cache(tmp_path) -> None:
    with NgramDiskCache(tmp_path / "ngrams.sqlite") as db:
        assert db.get("x") is None
        db.put("x", b"abc")
        assert db.get("x") == b"abc"
        assert db.count() == 1
    with pytest.raises(RuntimeError, match="closed"):
        db.count()


def test_balanced_churn_bounds_stale_partition_heaps():
    cache = ExpertCache(max_bytes=4, policy="lru", partitions=2)
    for i in range(600):
        assert cache.put((i % 2, i), i)
    total = sum(len(h) for pair in cache._part_heaps.values() for h in pair)
    assert cache._part_heap_len == total <= 256
    assert [value for _, value in cache.evict(4)] == list(range(596, 600))


@pytest.mark.parametrize("policy", ["lru", "lfu", "adaptive", "decay"])
def test_repeated_hits_keep_one_heap_record_per_expert(policy):
    cache = ExpertCache(max_bytes=4, policy=policy, partitions=2)
    for key in range(4):
        cache.put((0, key), key)
    for score in range(1, 1001):
        assert cache.get((0, 0)) == 0
        cache.rescore((0, 0), score)
    assert len(cache._global_heaps[0]) == 4
    assert cache.evict(1) == [((0, 1), 1)]
    cache.pin((0, 0))
    cache.unpin((0, 0))
    cache.rescore((0, 0), -1)
    expected = 0 if policy == "decay" else 2
    assert cache.evict(1) == [((0, expected), expected)]


def test_evict_returns_coldest_entries_and_skips_kept():
    cache = ExpertCache(max_bytes=5, policy="decay")
    for key, score in zip("abcde", (3, 1, 4, 2, 5), strict=True):
        cache.put(key, key.upper(), 1)
        cache.rescore(key, score)
    assert cache.evict(2, {"b"}) == [("d", "D"), ("a", "A")]
    assert cache.evict(9, {"b"}) == [("c", "C"), ("e", "E")]
    assert cache.evict(1) == [("b", "B")]
