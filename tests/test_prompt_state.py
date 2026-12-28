import mlx.core as mx
import numpy as np
import pytest
from tiny import build_checkpoint

from colibri_runtime.generation import generate_tokens
from colibri_runtime.load import load_model
from colibri_runtime.prompt_state import PromptState

PROMPT = [2, 9, 14, 3, 27, 41, 8, 60, 33, 12, 5, 19, 22, 7, 30, 11, 45, 6, 13, 50, 21]


@pytest.fixture
def model(tmp_path):
    build_checkpoint(tmp_path)
    model, _ = load_model(tmp_path, expert_budget_bytes=1 << 20, ple_budget_bytes=1 << 16)
    yield model
    model.close()


def last_logits(model, state, ids):
    return np.asarray(state.read(model, ids)[:, -1].astype(mx.float32))


@pytest.mark.parametrize("split", [1, 6, 11, 20])
def test_saved_state_continues_like_an_unbroken_prompt(model, tmp_path, split):
    whole = last_logits(model, PromptState(), PROMPT)
    state = PromptState()
    state.read(model, PROMPT[:split])
    state.save(tmp_path / "prompt.state", model)
    assert [path.name for path in tmp_path.glob("prompt.state*")] == ["prompt.state"]
    loaded = PromptState.load(tmp_path / "prompt.state", model)
    assert loaded.reusable(PROMPT) == split
    np.testing.assert_allclose(last_logits(model, state, PROMPT), whole, atol=0.05)
    np.testing.assert_array_equal(
        last_logits(model, loaded, PROMPT), last_logits(model, state_at(model, split), PROMPT)
    )


def state_at(model, split):
    state = PromptState()
    state.read(model, PROMPT[:split])
    return state


def test_only_a_strict_prefix_is_reused(model):
    state = PromptState()
    assert state.reusable(PROMPT) == 0
    state.read(model, PROMPT[:8])
    assert state.reusable(PROMPT) == 8
    assert state.reusable(PROMPT[:8]) == 0
    assert state.reusable([1, *PROMPT]) == 0
    np.testing.assert_array_equal(
        last_logits(model, state, PROMPT[3:]), last_logits(model, PromptState(), PROMPT[3:])
    )


def test_second_turn_reads_only_new_tokens(model):
    state = PromptState()
    first, timing = generate_tokens(model, PROMPT[:9], 5, state=state)
    assert timing["reused"] == 0
    assert state.tokens == PROMPT[:9] + first[:-1]
    turn = PROMPT[:9] + first + PROMPT[9:]
    second, timing = generate_tokens(model, turn, 4, state=state)
    assert timing["reused"] == 9 + len(first) - 1
    assert second == generate_tokens(model, turn, 4)[0]


def test_an_interrupted_read_is_not_reused(model, monkeypatch):
    state = PromptState()
    state.read(model, PROMPT[:5])

    def fail(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(model.expert_store, "prepare", fail)
    with pytest.raises(KeyboardInterrupt):
        state.read(model, PROMPT)
    assert state.reusable(PROMPT) == 0


def test_state_from_another_model_is_rejected(model, tmp_path):
    state = state_at(model, 4)
    state.save(tmp_path / "prompt.state", model)
    norm = model.model.hyper_connection_mixer.hc_norm
    norm.weight = norm.weight + 1
    with pytest.raises(ValueError, match="not saved from this model"):
        PromptState.load(tmp_path / "prompt.state", model)


@pytest.mark.parametrize(
    "overrides", [{"ple_layer_ids": [3]}, {"linear_conv_kernel_dim": 1, "ple_conv_kernel_size": 1}]
)
def test_rewind_and_resume_preserve_embedding_context(tmp_path, overrides):
    build_checkpoint(tmp_path, **overrides)
    model, _ = load_model(tmp_path, expert_budget_bytes=1 << 20, ple_budget_bytes=1 << 16)
    try:
        state = state_at(model, 9)
        state.save(tmp_path / "saved.state", model)
        loaded = PromptState.load(tmp_path / "saved.state", model)
        mark = state.mark()
        expected = last_logits(model, state, PROMPT[:10])
        np.testing.assert_array_equal(last_logits(model, loaded, PROMPT[:10]), expected)
        for _ in range(2):
            state.rewind(mark)
            state.append(model, [45, 1, 1, 6])
            state.rewind(mark)
            np.testing.assert_array_equal(last_logits(model, state, PROMPT[:10]), expected)
        if overrides.get("linear_conv_kernel_dim") == 1:
            assert state.cache[0][0].shape[1] == 0
            assert state.cache[1][2] is None
    finally:
        model.close()
