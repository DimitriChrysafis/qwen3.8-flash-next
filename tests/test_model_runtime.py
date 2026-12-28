import mlx.core as mx
import numpy as np
import pytest
from tiny import build_checkpoint

import colibri_runtime.storage as storage
from colibri_runtime.load import load_model
from colibri_runtime.model import StreamedNGramEmbedding, TextArgs

EXPERT_BYTES = 3 * 32 * 64 // 2 + 2 * 32 * 2 * 4 + 64 * 1 * 4
IDS = [2, 3, 4, 1, 5, 6, 9, 9, 12, 30, 31, 7, 8, 40]


def logits(model, chunks) -> np.ndarray:
    cache = model.make_cache()
    out = [model(mx.array([chunk]), cache=cache) for chunk in chunks]
    return np.array(mx.concatenate(out, axis=1).astype(mx.float32))[0]


def test_activations_and_caches_keep_checkpoint_dtype(tmp_path):
    build_checkpoint(tmp_path)
    model, _ = load_model(tmp_path, expert_budget_bytes=1 << 20, ple_budget_bytes=1 << 16)
    for chunk in (IDS, IDS[:1]):
        cache = model.make_cache()
        assert model(mx.array([chunk]), cache=cache).dtype == mx.bfloat16
        assert cache[2].keys.dtype == mx.bfloat16
        assert cache[2].indexer.raw.dtype == mx.bfloat16
    model.close()


@pytest.mark.parametrize(
    "overrides",
    [{}, {"ple_layer_ids": [3]}, {"linear_conv_kernel_dim": 1, "ple_conv_kernel_size": 1}],
)
def test_decode_matches_prefill(tmp_path, overrides):
    build_checkpoint(tmp_path, **overrides)
    model, _ = load_model(tmp_path, expert_budget_bytes=1 << 20, ple_budget_bytes=1 << 16)
    full = logits(model, [IDS])
    steps = logits(model, [[token] for token in IDS])
    np.testing.assert_allclose(steps, full, atol=0.15)
    model.close()


@pytest.mark.parametrize("slots", [1, 4, 7])
def test_small_expert_budget_matches_full_cache(tmp_path, slots):
    build_checkpoint(tmp_path)
    outputs = []
    for count in (36, slots):
        model, _ = load_model(tmp_path, expert_budget_bytes=EXPERT_BYTES * count)
        assert model.expert_store.slab.slots == count
        outputs.append(logits(model, [IDS[:8], IDS[8:9], IDS[9:10], IDS[10:]]))
        assert model.expert_store.cache.snapshot()["bytes"] <= EXPERT_BYTES * count
        model.close()
    np.testing.assert_array_equal(*outputs)


def test_python_row_pool_matches_native_pool(tmp_path, monkeypatch):
    build_checkpoint(tmp_path)
    outputs = []
    for _ in range(2):
        model, _ = load_model(tmp_path, expert_budget_bytes=EXPERT_BYTES * 9)
        outputs.append(logits(model, [IDS[:8], IDS[8:9]]))
        disk = model.expert_store.index.snapshot()
        assert disk["bytes_read"] >= model.expert_store.stats.loaded_bytes > 0
        model.close()
        monkeypatch.setattr(storage, "_rowio", None)
    np.testing.assert_array_equal(*outputs)


def test_direct_io_reads_the_same_bytes(tmp_path):
    build_checkpoint(tmp_path)
    outputs = []
    for direct in (False, True):
        model, _ = load_model(tmp_path, expert_budget_bytes=EXPERT_BYTES * 9, direct_io=direct)
        outputs.append(logits(model, [IDS[:8], IDS[8:9]]))
        model.close()
    np.testing.assert_array_equal(*outputs)


@pytest.mark.parametrize("slots", [3, 9, 36])
def test_lookahead_prefetch_does_not_change_logits(tmp_path, slots):
    build_checkpoint(tmp_path)
    outputs = []
    for prefetch in (0, 6):
        model, _ = load_model(
            tmp_path, expert_budget_bytes=EXPERT_BYTES * slots, prefetch_experts=prefetch
        )
        outputs.append(logits(model, [IDS[:4], *([token] for token in IDS[4:])]))
        store = model.expert_store
        stats = store.snapshot()
        assert (stats["prefetch_submitted"] > 0) == (prefetch > 0 and slots > 3)
        held = {entry.value.slot for entry in store.cache._items.values()}
        for load in [*store._futures.values(), *store._draining]:
            held.update(load.slots.values())
        assert held.isdisjoint(store._free)
        assert len(held) + len(store._free) == slots
        model.close()
    np.testing.assert_array_equal(*outputs)


class ReadOnDemand:
    def __init__(self, pool):
        self.pool, self.fail = pool, False

    def load(self, *request):
        return ReadOnDemand.Ticket(self, request)

    def close(self):
        self.pool.close()

    class Ticket:
        def __init__(self, owner, request):
            self.owner, self.request = owner, request

        def done(self):
            return False

        def cancel(self):
            return False

        def result(self):
            if self.owner.fail:
                raise OSError("read failed")
            self.owner.pool.load(*self.request).result()


def test_graph_built_before_a_read_waits_for_it(tmp_path):
    build_checkpoint(tmp_path)
    outputs = []
    for on_demand in (False, True):
        model, _ = load_model(tmp_path, expert_budget_bytes=EXPERT_BYTES * 9)
        store = model.expert_store
        if on_demand:
            store.slab.pool = ReadOnDemand(store.slab.pool)
        outputs.append(logits(model, [[token] for token in IDS]))
        assert not store._unread and not store.build_early
        if on_demand:
            store.slab.pool.fail = True
            with pytest.raises(OSError, match="read failed"):
                logits(model, [[token] for token in IDS])
            store.slab.pool.fail = False
            outputs.append(logits(model, [[token] for token in IDS]))
        model.close()
    np.testing.assert_array_equal(outputs[0], outputs[1])
    np.testing.assert_array_equal(outputs[0], outputs[2])


@pytest.mark.parametrize("size", [2, 3, 5, 8])
def test_ngram_rows_match_a_scalar_hash(size):
    args = TextArgs(
        ngram_size=size,
        heads_per_ngram=3,
        ngram_vocab_size_base=11,
        vocab_size=500,
        eos_token_id=[1, 2],
    )
    embedding = StreamedNGramEmbedding(args, 0, None)
    eos = embedding.eos_token_id
    multipliers = embedding.layer_multipliers.tolist()
    sizes = embedding.ngram_heads_vocab_sizes.tolist()
    offsets = embedding.ngram_heads_offsets.tolist()
    history = np.array([[eos, 5, 9, eos, eos, 7, 7, 2], [4, 2, 6, 5, 8, 9, 3, eos]])
    for count in (1, 3, history.shape[1]):
        rows = embedding.indices(history, count)
        for tokens, batch in zip(history.tolist(), rows.tolist(), strict=True):
            for pos, got in enumerate(batch, start=len(tokens) - count):
                mixed = tokens[pos] * multipliers[0]
                expected = []
                window = tokens[:pos][::-1]
                if eos in window:
                    window = window[: window.index(eos)]
                window.extend([eos] * size)
                for shift in range(1, size):
                    mixed ^= window[shift - 1] * multipliers[shift]
                    for head in range(embedding.heads_per_ngram):
                        k = (shift - 1) * embedding.heads_per_ngram + head
                        expected.append(mixed % sizes[k] + offsets[k])
                assert got == expected


def test_ple_rows_survive_a_tiny_budget(tmp_path):
    build_checkpoint(tmp_path)
    ids = mx.array([[3, 9, 4, 1, 7, 7, 2, 5]])
    full, _ = load_model(tmp_path, expert_budget_bytes=1 << 20, ple_budget_bytes=1 << 16)
    tight, _ = load_model(tmp_path, expert_budget_bytes=1 << 20, ple_budget_bytes=200)
    assert tight.ple_store.capacity < full.ple_store.capacity
    np.testing.assert_array_equal(
        np.array(full(ids).astype(mx.float32)), np.array(tight(ids).astype(mx.float32))
    )
    full.close()
    tight.close()


@pytest.mark.parametrize("keep", [1, 3])
def test_logits_to_keep_matches_the_full_forward(tmp_path, keep):
    build_checkpoint(tmp_path)
    model, _ = load_model(tmp_path, expert_budget_bytes=1 << 20, ple_budget_bytes=1 << 16)
    outputs = []
    for count in (0, keep):
        cache = model.make_cache()
        prompt = model(mx.array([IDS]), cache=cache, logits_to_keep=count)[:, -keep:]
        after = model(mx.array([[5]]), cache=cache)
        outputs.append(np.array(mx.concatenate([prompt, after], 1).astype(mx.float32)))
    assert outputs[1].shape[1] == keep + 1
    np.testing.assert_allclose(outputs[1], outputs[0], rtol=1e-2, atol=1e-2)
    model.close()


@pytest.mark.parametrize("batch", [1, 2])
def test_sparse_attention_agrees_across_chunks_and_steps(tmp_path, monkeypatch, batch):
    build_checkpoint(tmp_path)
    model, _ = load_model(tmp_path, expert_budget_bytes=1 << 20, ple_budget_bytes=1 << 16)
    layer = model.layers[2]
    x = mx.random.normal((batch, 23, 64), key=mx.random.key(0)).astype(mx.bfloat16)

    def run(sizes):
        cache = model.make_cache()[2]
        parts = mx.split(x, np.cumsum(sizes)[:-1].tolist(), axis=1)
        out = [
            layer.self_attn(
                part, model.model.rope, None if size == 1 else "causal", cache, cache.indexer
            )
            for part, size in zip(parts, sizes, strict=True)
        ]
        return np.array(mx.concatenate(out, 1).astype(mx.float32))

    whole = run([23])
    monkeypatch.setattr("colibri_runtime.model.ATTENTION_CHUNK", 5)
    np.testing.assert_allclose(run([23]), whole, atol=2e-2)
    np.testing.assert_allclose(run([1] * 23), whole, atol=2e-2)
    np.testing.assert_allclose(run([9, 1, 2, 7, 4]), whole, atol=2e-2)
    model.close()
