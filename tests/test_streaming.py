from __future__ import annotations

import json
import os
import struct
from concurrent.futures import CancelledError, Future
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from safetensors.numpy import save_file

import colibri_runtime.storage as storage
from colibri_runtime.storage import SafeTensorIndex
from colibri_runtime.streaming import ExpertStore, PLEStore, RouteLookahead


def qstack(array, group_size=32, bits=4):
    shape = array.shape
    q, s, b = mx.quantize(mx.array(array.reshape(-1, shape[-1])), group_size=group_size, bits=bits)
    return (
        np.array(q).reshape(*shape[:-1], q.shape[-1]),
        np.array(s).reshape(*shape[:-1], s.shape[-1]),
        np.array(b).reshape(*shape[:-1], b.shape[-1]),
    )


def tiny_file(path):
    rng = np.random.default_rng(4)
    tensors = {}
    experts = {}
    for proj, shape in {"gate": (4, 32, 32), "up": (4, 32, 32), "down": (4, 32, 32)}.items():
        dense = rng.normal(size=shape).astype(np.float32) / 8
        experts[proj] = dense
        q, s, b = qstack(dense)
        base = f"language_model.model.layers.0.mlp.switch_mlp.{proj}_proj"
        tensors[f"{base}.weight"] = q
        tensors[f"{base}.scales"] = s
        tensors[f"{base}.biases"] = b
    ple = rng.normal(size=(16, 32)).astype(np.float32)
    for shard in range(2):
        q, s, b = qstack(ple[shard * 8 : (shard + 1) * 8])
        base = f"language_model.model.layers.0.ple.ple_embedding.ngram_embedding.shard_{shard}"
        tensors[f"{base}.weight"] = q
        tensors[f"{base}.scales"] = s
        tensors[f"{base}.biases"] = b
    save_file(tensors, path / "model.safetensors")
    return experts, ple


def test_header_and_exact_row_ranges(tmp_path):
    _, ple = tiny_file(tmp_path)
    index = SafeTensorIndex(tmp_path)
    name = "model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight"
    info = index.tensors[name]
    assert len(index._fds) == 1
    rows = index.read_rows(name, [1, 2, 5])
    assert rows.shape == (3, info.shape[1])
    stats = index.snapshot()
    assert stats["bytes_read"] == 3 * info.row_bytes
    assert stats["pread_calls"] == 2
    with open(info.path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        assert info.offset >= 8 + header_len
    index.close()


def test_index_rejects_invalid_rows_and_is_idempotently_closed(tmp_path):
    tiny_file(tmp_path)
    index = SafeTensorIndex(tmp_path)
    name = "model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight"
    with pytest.raises(TypeError):
        index.read_rows_numpy(name, [1.5])
    with pytest.raises(IndexError):
        index.read_rows_numpy(name, [8])
    index.close()
    index.close()
    with pytest.raises(RuntimeError):
        index.read_tensor(name)


def test_empty_row_request_does_not_read_from_disk(tmp_path):
    tiny_file(tmp_path)
    with SafeTensorIndex(tmp_path) as index:
        name = "model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight"
        rows = index.read_rows_numpy(name, [])
        assert rows.shape == (0, *index.tensors[name].shape[1:])
        assert index.snapshot()["pread_calls"] == 0


def test_python_row_reader_matches_native_path(tmp_path, monkeypatch):
    experts, _ = tiny_file(tmp_path)
    monkeypatch.setattr(storage, "_rowio", None)
    with SafeTensorIndex(tmp_path) as index:
        name = "model.layers.0.mlp.switch_mlp.gate_proj.weight"
        rows = index.read_rows_numpy(name, [3, 1, 3, 2])
        expected = qstack(experts["gate"])[0][[3, 1, 3, 2]]
        np.testing.assert_array_equal(rows, expected)
        assert index.snapshot()["pread_calls"] == 1


@pytest.mark.parametrize("rows", [[0, 1, 2, 3], [3, 1, 3, 0]])
def test_partial_reads_of_headers_and_rows(tmp_path, monkeypatch, rows):
    data = np.arange(128, dtype=np.float32).reshape(4, 32)
    path = tmp_path / "model.safetensors"
    save_file({"weight": data}, path)
    pread = os.pread
    calls = []

    def partial(fd, length, offset):
        calls.append(offset)
        return pread(fd, min(length, 7), offset)

    monkeypatch.setattr(storage, "_rowio", None)
    monkeypatch.setattr(os, "pread", partial)
    with SafeTensorIndex(tmp_path) as index:
        calls.clear()
        np.testing.assert_array_equal(index.read_rows_numpy("weight", rows), data[rows])
        assert index.snapshot()["pread_calls"] == len(calls) > 1
        assert index.snapshot()["bytes_read"] == len(set(rows)) * data.strides[0]
        path.write_bytes(path.read_bytes()[:-1])
        with pytest.raises(OSError, match="short pread"):
            index.read_tensor("weight")


@pytest.mark.parametrize(
    ("dtype", "error"), [("U8", "overlapping"), ([], "unsupported safetensors dtype")]
)
def test_index_rejects_invalid_metadata(tmp_path, dtype, error):
    header = {
        "first": {"dtype": dtype, "shape": [4], "data_offsets": [0, 4]},
        "second": {"dtype": "U8", "shape": [2], "data_offsets": [2, 4]},
    }
    encoded = json.dumps(header).encode()
    (tmp_path / "invalid.safetensors").write_bytes(
        struct.pack("<Q", len(encoded)) + encoded + b"\0" * 4
    )
    with pytest.raises(ValueError, match=error):
        SafeTensorIndex(tmp_path)


def test_row_reads_restore_order_and_deduplicate(tmp_path):
    _, _ = tiny_file(tmp_path)
    index = SafeTensorIndex(tmp_path)
    name = "model.layers.0.mlp.switch_mlp.gate_proj.weight"
    info = index.tensors[name]
    rows = index.read_rows_numpy(name, [3, 1, 3, 2])
    expected = rows[[1, 3, 0]]
    np.testing.assert_array_equal(rows, expected[[2, 0, 2, 1]])
    stats = index.snapshot()
    assert stats["bytes_read"] == 3 * info.row_bytes
    assert stats["pread_calls"] == 1
    assert stats["rows_read"] == 4
    index.close()


def test_expert_slice_dequant_cache_and_prefetch(tmp_path):
    experts, _ = tiny_file(tmp_path)
    index = SafeTensorIndex(tmp_path, workers=3)
    one_bytes = sum(
        index.tensors[f"model.layers.0.mlp.switch_mlp.{p}_proj.{suffix}"].row_bytes
        for p in ("gate", "up", "down")
        for suffix in ("weight", "scales", "biases")
    )
    store = ExpertStore(
        index,
        budget_bytes=one_bytes * 2,
        num_layers=1,
        num_experts=4,
        group_size=32,
        bits=4,
        prefetch=2,
    )
    future = store.request(0, 2, prefetch=True)
    future.result()
    store.prepare(0, [])
    assert store.snapshot()["ready_prefetch"] == 1
    expert = store.get(0, 2)
    x = mx.array(np.random.default_rng(2).normal(size=(3, 32)).astype(np.float32))
    out = np.array(expert(x))
    qg = mx.quantize(mx.array(experts["gate"][2]), group_size=32, bits=4)
    qu = mx.quantize(mx.array(experts["up"][2]), group_size=32, bits=4)
    qd = mx.quantize(mx.array(experts["down"][2]), group_size=32, bits=4)
    expected = mx.quantized_matmul(
        nn.silu(mx.quantized_matmul(x, *qg, group_size=32, bits=4))
        * mx.quantized_matmul(x, *qu, group_size=32, bits=4),
        *qd,
        group_size=32,
        bits=4,
    )
    np.testing.assert_allclose(out, np.array(expected), rtol=1e-5, atol=1e-5)
    assert store.snapshot()["prefetch_hits"] == 1
    assert store.snapshot()["loaded_bytes"] == one_bytes
    assert store.snapshot()["wait_seconds"] >= 0
    store.get(0, 0)
    store.get(0, 1)
    assert store.cache.snapshot()["bytes"] <= one_bytes * 2
    assert store.cache.snapshot()["evictions"] >= 1
    index.close()


def test_expert_batch_coalesces_contiguous_reads(tmp_path):
    tiny_file(tmp_path)
    index = SafeTensorIndex(tmp_path, workers=3)
    one_bytes = sum(
        index.tensors[f"model.layers.0.mlp.switch_mlp.{p}_proj.{suffix}"].row_bytes
        for p in ("gate", "up", "down")
        for suffix in ("weight", "scales", "biases")
    )
    store = ExpertStore(
        index,
        budget_bytes=one_bytes * 4,
        num_layers=1,
        num_experts=4,
        group_size=32,
        bits=4,
        prefetch=0,
    )
    store.prepare(0, range(4))
    for expert in range(4):
        store.get(0, expert)
    assert index.snapshot()["pread_calls"] == 9
    assert store.snapshot()["loaded_bytes"] == one_bytes * 4
    store.close()
    index.close()


def test_route_frequency_counts_token_assignments(tmp_path):
    tiny_file(tmp_path)
    index = SafeTensorIndex(tmp_path)
    store = ExpertStore(
        index,
        budget_bytes=4096,
        num_layers=1,
        num_experts=4,
        group_size=32,
        bits=4,
        policy="adaptive",
        prefetch=0,
    )
    store.cache.put((0, 1), object(), 1)
    store.record_route(0, [1, 1, 1, 1, 2])
    snapshot = store.snapshot()
    assert snapshot["routes"] == 5
    assert snapshot["frequent_experts"][0] == {"layer": 0, "expert": 1, "count": 4}
    assert snapshot["cache"]["hot"] == 1
    store.close()
    index.close()


def ple_store(index, slots, prefetch=0):
    row_bytes = sum(
        index.tensors[f"model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.{s}"].row_bytes
        for s in ("weight", "scales", "biases")
    )
    return PLEStore(
        index,
        row_bytes * slots,
        layer=0,
        n_shards=2,
        rows_per_shard=8,
        group_size=32,
        bits=4,
        prefetch=prefetch,
    )


def expected_rows(ple, rows):
    q, s, b = mx.quantize(mx.array(ple[rows]), group_size=32, bits=4)
    return np.array(mx.dequantize(q, s, b, group_size=32, bits=4))


def test_ple_only_requested_rows_dequant_and_local_prefetch(tmp_path):
    _, ple = tiny_file(tmp_path)
    with SafeTensorIndex(tmp_path) as index, ple_store(index, 4, prefetch=8) as store:
        rows = [1, 9, 1, 7]
        gids = mx.array([rows])
        store.prefetch_rows(gids)
        out = np.array(store.get_rows(gids))
        np.testing.assert_allclose(out[0], expected_rows(ple, rows), rtol=1e-5, atol=1e-5)
        snap = store.snapshot()
        assert snap["rows_requested"] == 4
        assert snap["unique_rows"] == 3
        assert snap["loaded_bytes"] == 3 * store._row_bytes
        assert snap["prefetch_submitted"] == 3
        assert snap["prefetch_hits"] == 3
        assert snap["cache"]["bytes"] <= 4 * store._row_bytes
        store.close()
        with pytest.raises(RuntimeError):
            store._pool.load(0, [0], [0])


@pytest.mark.parametrize("slots", [1, 2, 5, 16])
@pytest.mark.parametrize("prefetch", [0, 8])
def test_ple_mixed_hits_and_misses_preserve_row_order(tmp_path, slots, prefetch):
    _, ple = tiny_file(tmp_path)
    expected = expected_rows(ple, np.arange(len(ple)))
    rng = np.random.default_rng(98)
    with SafeTensorIndex(tmp_path) as index, ple_store(index, slots, prefetch) as store:
        for count in (0, 1, 2, 4, 9, 3, 16, 1, 5, 2):
            ids = rng.integers(0, len(ple), size=(2, count))
            if count:
                ids[:, -1] = 9
            loads = store.stats.loads
            missing = set(ids.flat).difference(store._slots)
            plan = store.prefetch_rows(ids)
            for request in (plan, ids):
                result = np.asarray(store.get_rows(request))
                if request is plan:
                    assert store.stats.loads - loads == len(missing)
                np.testing.assert_array_equal(result, expected[ids])
                assert not store._loading
                assert len(set(store._slots.values())) == len(store._slots) <= slots


def test_ple_reads_exactly_sixteen_required_rows(tmp_path):
    tiny_file(tmp_path)
    with SafeTensorIndex(tmp_path) as index, ple_store(index, 8) as store:
        before = index.snapshot()["bytes_read"]
        out = store.get_rows(mx.arange(16).reshape(1, 1, 16))
        mx.eval(out)
        assert out.shape == (1, 1, 16, 32)
        assert index.snapshot()["bytes_read"] - before == 16 * store._row_bytes
        assert store.snapshot()["unique_rows"] == 16
        assert store.snapshot()["cache"]["bytes"] <= 8 * store._row_bytes


def test_ple_keeps_cached_row_evicted_by_same_request(tmp_path):
    tiny_file(tmp_path)
    with SafeTensorIndex(tmp_path) as index, ple_store(index, 1) as store:
        first = np.array(store.get_rows(mx.array([0])))
        out = np.array(store.get_rows(mx.array([1, 0])))
        np.testing.assert_array_equal(out[1], first[0])
        assert store.snapshot()["loaded_bytes"] == 2 * store._row_bytes
        assert store.snapshot()["cache"]["bytes"] <= store._row_bytes


def fail_second_submission(pool):
    def load(*args):
        if load.called:
            raise IndexError("submission failed")
        load.called = True
        return pool.load(*args)

    load.called = False
    return SimpleNamespace(load=load)


def test_ple_retry_after_partial_submission(tmp_path, monkeypatch):
    _, ple = tiny_file(tmp_path)
    with SafeTensorIndex(tmp_path) as index, ple_store(index, 2) as store:
        with monkeypatch.context() as patch:
            patch.setattr(store, "_pool", fail_second_submission(store._pool))
            with pytest.raises(IndexError, match="submission failed"):
                store.get_rows(mx.array([0, 9]))
        assert store.snapshot()["loads"] == 1
        out = np.array(store.get_rows(mx.array([0, 9])))
        np.testing.assert_allclose(out, expected_rows(ple, [0, 9]), rtol=1e-5, atol=1e-5)
        assert store.snapshot()["loads"] == 2


def test_ple_read_failure_invalidates_entire_ticket(tmp_path, monkeypatch):
    _, ple = tiny_file(tmp_path)
    with SafeTensorIndex(tmp_path) as index, ple_store(index, 2, prefetch=2) as store:
        ticket = Future()
        ticket.set_exception(OSError("read failed"))
        with monkeypatch.context() as patch:
            patch.setattr(store, "_pool", SimpleNamespace(load=lambda *_: ticket))
            store.prefetch_rows(mx.array([0, 1]))
        with pytest.raises(OSError, match="read failed"):
            store.get_rows(mx.array([0]))
        assert store.snapshot()["inflight"] == store.snapshot()["prefetch_hits"] == 0
        out = np.array(store.get_rows(mx.array([0, 1])))
        np.testing.assert_allclose(out, expected_rows(ple, [0, 1]), rtol=1e-5, atol=1e-5)


def test_expert_retry_after_partial_submission(tmp_path, monkeypatch):
    tiny_file(tmp_path)
    with expert_store(tmp_path, slots=4, prefetch=0) as store:
        with monkeypatch.context() as patch:
            patch.setattr(store.slab, "pool", fail_second_submission(store.slab.pool))
            with pytest.raises(IndexError, match="submission failed"):
                store.request_many(0, [0, 1, 2], prefetch=True)
        assert store.snapshot()["inflight"] == 0
        assert len({store.get(0, expert).slot for expert in range(4)}) == 4
    store.index.close()


def expert_store(path, slots, **kwargs):
    index = SafeTensorIndex(path, workers=3)
    one_bytes = sum(
        index.tensors[f"model.layers.0.mlp.switch_mlp.{p}_proj.{suffix}"].row_bytes
        for p in ("gate", "up", "down")
        for suffix in ("weight", "scales", "biases")
    )
    return ExpertStore(
        index, one_bytes * slots, num_layers=1, num_experts=4, group_size=32, bits=4, **kwargs
    )


def test_failed_expert_read_returns_its_slots(tmp_path):
    tiny_file(tmp_path)
    store = expert_store(tmp_path, slots=2, prefetch=0)
    file = tmp_path / "model.safetensors"
    data = file.read_bytes()
    with open(file, "r+b") as handle:
        handle.truncate(16)
    store.prepare(0, [1, 2])
    with pytest.raises(OSError):
        store.get(0, 1)
    file.write_bytes(data)
    assert store.snapshot()["inflight"] == 0
    assert store.get(0, 1).slot != store.get(0, 2).slot
    store.close()
    store.index.close()


def test_eviction_skips_experts_the_layer_still_needs(tmp_path):
    tiny_file(tmp_path)
    store = expert_store(tmp_path, slots=2, prefetch=0)
    store.get(0, 0)
    store.get(0, 1)
    store.prepare(0, [0, 2, 3])
    assert store.cache.peek((0, 0)) is not None
    assert store.cache.peek((0, 1)) is None
    assert list(store.request_many(0, [3])) == []
    store.close()
    store.index.close()


def test_row_pool_rejects_out_of_range_slots(tmp_path):
    tiny_file(tmp_path)
    store = expert_store(tmp_path, slots=2)
    for rows, slots in (([4], [0]), ([0], [2])):
        with pytest.raises(IndexError):
            store.slab.pool.load(0, rows, slots)
    store.close()
    with pytest.raises(RuntimeError):
        store.slab.pool.load(0, [0], [0])
    store.index.close()


def test_decay_policy_evicts_the_stalest_expert(tmp_path):
    tiny_file(tmp_path)
    store = expert_store(tmp_path, slots=2, prefetch=0)

    def route(expert, tokens):
        store.prepare(0, [expert])
        store.get(0, expert)
        store.record_route(0, [[expert]] * tokens)
        store._needed.clear()

    route(0, 5)
    route(1, 60)
    route(2, 1)
    assert store.cache.peek((0, 0)) is None
    assert store.cache.peek((0, 1)) is not None
    route(3, 60)
    assert store.cache.peek((0, 2)) is None
    assert store.cache.peek((0, 1)) is not None
    store.close()
    store.index.close()


def test_decay_scores_do_not_depend_on_batching(tmp_path):
    tiny_file(tmp_path)
    routes = np.array([[0, 1], [1, 2], [0, 2], [2, 3], [1, 1]])
    heats = []
    for chunks in ([routes], [row[None] for row in routes]):
        store = expert_store(tmp_path, slots=4, prefetch=0)
        for chunk in chunks:
            store.record_route(0, chunk)
        heats.append(store._heat.copy())
        store.close()
        store.index.close()
    np.testing.assert_allclose(*heats)


def test_lookahead_learns_a_constant_offset():
    rng = np.random.default_rng(0)
    offset = rng.normal(size=32) * 4
    lookahead = RouteLookahead(num_layers=2, num_experts=32)
    for step in range(20):
        raw = rng.normal(size=32)
        lookahead.propose(1, mx.array(raw))
        lookahead.start()
        picks = lookahead.take(1, 4)
        if step:
            assert picks == np.argsort(-(raw + offset))[:4].tolist()
        lookahead.observe(1, mx.array(raw + offset + 7))
    assert lookahead.take(1, 4) == []


def test_canceled_ticket_reports_dropped_reads(tmp_path):
    tiny_file(tmp_path)
    with SafeTensorIndex(tmp_path, workers=1) as index:
        name = "model.layers.0.mlp.switch_mlp.gate_proj.weight"
        buffer = np.zeros((4, index.tensors[name].row_bytes), dtype=np.uint8)
        pool = index.open_pool([buffer], [[index.segment(name, 0)] * 64])
        tickets = [pool.load(0, [3, 1], [0, 1], True) for _ in range(50)]
        canceled = tickets[-1].cancel()
        if canceled:
            with pytest.raises((OSError, CancelledError)):
                tickets[-1].result()
        tickets[0].result()
        assert not tickets[0].cancel()
        np.testing.assert_array_equal(
            buffer[:2].view(np.uint32).reshape(2, 32, -1), index.read_rows_numpy(name, [3, 1])
        )


def test_lookahead_ranks_experts_by_votes_over_a_prompt():
    lookahead = RouteLookahead(num_layers=2, num_experts=5)
    logits = mx.array([[[9.0, 8, 0, 0, 0], [0, 8, 9, 0, 0], [0, 9, 0, 7, 0]]])
    lookahead.propose(1, logits)
    lookahead.start()
    assert lookahead.take(1, 2) == [1, 0, 2, 3]
    lookahead.observe(1, logits + mx.array([0, 0, 0, 0, 20.0]))
    lookahead.propose(1, mx.zeros((1, 1, 5)))
    assert lookahead.take(1, 1) == [4]


def test_finished_loads_are_served_together(tmp_path):
    tiny_file(tmp_path)
    store = expert_store(tmp_path, slots=4, prefetch=4)
    loads = store.request_many(0, [0, 1, 2], prefetch=True)
    assert len(set(map(id, loads.values()))) == 3
    for load in loads.values():
        load.ticket.result()
    batches = [experts for experts, _ in store.iter_ready(0, [0, 1, 2, 3])]
    assert batches == [[0, 1, 2], [3]]
    store.close()
    store.index.close()


def test_fallback_row_pool_handles_short_reads_and_large_runs(tmp_path, monkeypatch):
    path = tmp_path / "rows.bin"
    data = np.arange(4096, dtype=np.uint16).reshape(2048, 2)
    path.write_bytes(data.tobytes())
    out = np.zeros_like(data)
    real = os.preadv
    calls = []

    def partial(fd, views, offset):
        calls.append((offset, len(views)))
        if len(calls) == 1:
            return real(fd, [views[0], views[1][:2]], offset)
        return real(fd, views, offset)

    monkeypatch.setattr(os, "preadv", partial)
    with path.open("rb") as handle:
        segment = (handle.fileno(), 0, 4, len(data), 0, 0, 4)
        pool = storage.RowPool(1, [out], [[segment]])
        try:
            pool.load(0, range(len(data)), reversed(range(len(data)))).result()
            np.testing.assert_array_equal(out, data[::-1])
            assert calls[1][0] == 6
            assert pool.stats()[:2] == (len(calls), data.nbytes)
            with pytest.raises(ValueError):
                pool.load(0, [], [])
            with pytest.raises(IndexError):
                pool.load(-1, [0], [0])
        finally:
            pool.close()


def test_pool_sorts_large_scatter_and_rejects_work_during_close(tmp_path):
    data = np.arange(130, dtype=np.int32)
    out = np.empty_like(data)
    path = tmp_path / "rows.bin"
    path.write_bytes(data.tobytes())
    with path.open("rb") as handle:
        segment = (handle.fileno(), 0, 4, len(data), 0, 0, 4)
        pool = getattr(storage._rowio, "Pool", storage.RowPool)(2, [out], [[segment]])
        try:
            rows = np.random.default_rng(5).permutation(data.size).tolist()
            ticket = pool.load(0, rows, range(len(rows)))
            ticket.result()
            ticket.result()
            np.testing.assert_array_equal(out, data[rows])
            assert pool.stats()[:2] == (3, data.nbytes)
            with pytest.raises(IndexError):
                pool.load(0, [2, 0, 1], [0, 130, 1])

            def rows_during_close():
                pool.close()
                yield 0

            with pytest.raises(RuntimeError):
                pool.load(0, rows_during_close(), [0])
        finally:
            pool.close()


def test_lookahead_one_token_breaks_equal_scores_by_id():
    lookahead = RouteLookahead(2, 6)
    lookahead.propose(1, mx.array([[1.0, 3, 2, 3, 2, 0]]))
    assert lookahead.take(1, 4) == [1, 3, 2, 4]
