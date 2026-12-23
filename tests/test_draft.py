import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import ArraysCache
from tiny import build_checkpoint

from colibri_runtime.draft import TextDraft
from colibri_runtime.generation import generate_tokens
from colibri_runtime.load import load_model
from colibri_runtime.prompt_state import PromptState

PROMPT = [2, 9, 14, 3, 27, 41, 8, 60, 33, 12, 5, 19, 22, 7, 30, 11, 45, 6, 13, 50, 21]


class Scripted:
    def __init__(self, text):
        self.text = text
        self.passes = []

    def make_cache(self):
        return [ArraysCache(1)]

    def __call__(self, inputs, cache, logits_to_keep):
        start = 0 if cache[0][0] is None else cache[0][0].item()
        ids = inputs[0].tolist()
        self.passes.append(len(ids))
        end = start + len(ids)
        cache[0][0] = mx.array(end)
        following = [
            self.text[i + 1]
            if self.text[start : i + 1] == ids[: i + 1 - start] and i + 1 < len(self.text)
            else 0
            for i in range(start, end)
        ]
        return mx.eye(64)[mx.array(following)][None, -logits_to_keep:]


def run(text, prompt, count, **options):
    model = Scripted(text)
    seen = []
    tokens, timing = generate_tokens(model, text[:prompt], count, on_token=seen.append, **options)
    assert seen == tokens
    return tokens, timing, model.passes


def test_repeated_text_takes_fewer_passes():
    text = PROMPT + PROMPT + PROMPT[:15]
    tokens, timing, passes = run(text, 28, 24, draft_tokens=8)
    assert tokens == text[28:52]
    assert sum(passes[1:]) == 23
    assert len(passes) < 8
    assert timing["drafted"] == timing["accepted"] > 12


def test_wrong_drafts_are_undone():
    changed = [*PROMPT[:10], 55, *PROMPT[11:16], 56, 57, *PROMPT[16:]]
    text = PROMPT + changed + changed + [40, 41, 42]
    for limit in (1, 3, 8, 16):
        for count in (5, 11, len(text) - 28):
            tokens, timing, _ = run(text, 28, count, draft_tokens=limit)
            assert tokens == text[28 : 28 + count]
    assert 0 < timing["accepted"] < timing["drafted"]


def test_generation_stops_at_an_eos_inside_a_draft():
    text = PROMPT + PROMPT + PROMPT
    eos = PROMPT[12]
    state = PromptState()
    tokens, timing, _ = run(text, 28, 30, draft_tokens=16, eos_token_id=eos, state=state)
    assert tokens == text[28:34]
    assert tokens[-1] == eos
    assert state.tokens == text[: len(state.tokens)]
    assert len(state.tokens) == state.cache[0][0].item() <= 33


def test_text_without_repeats_is_never_drafted():
    _, timing, passes = run(list(range(1, 60)), 20, 30, draft_tokens=8)
    assert timing["drafted"] == 0
    assert passes == [20] + [1] * 29


def test_draft_size_follows_acceptance():
    draft = TextDraft(PROMPT + PROMPT[:8], 16)
    assert draft.propose(99) == PROMPT[8:12]
    assert draft.propose(2) == PROMPT[8:10]
    assert draft.propose(0) == []
    draft.score(4, 4)
    assert draft.propose(99) == PROMPT[8:16]
    draft.score(8, 1)
    assert draft.propose(99) == PROMPT[8:12]


@pytest.fixture
def model(tmp_path):
    build_checkpoint(tmp_path)
    model, _ = load_model(tmp_path, expert_budget_bytes=1 << 20, ple_budget_bytes=1 << 16)
    yield model
    model.close()


@pytest.mark.parametrize("start", [3, 9, 12])
@pytest.mark.parametrize("wrong", [1, 2, 7])
def test_rewound_state_matches_one_that_never_moved(model, start, wrong):
    outputs = []
    for detour in (False, True):
        state = PromptState()
        state.read(model, PROMPT[:start])
        if detour:
            mark = state.mark()
            mx.eval(state.append(model, [50, 51, 52, 53, 54, 55, 56][:wrong], wrong))
            state.rewind(mark)
        assert state.tokens == PROMPT[:start]
        parts = [state.append(model, PROMPT[start : start + 4], 4)]
        parts += [state.append(model, [token]) for token in PROMPT[start + 4 : start + 7]]
        outputs.append(np.array(mx.concatenate(parts, 1).astype(mx.float32)))
    np.testing.assert_array_equal(*outputs)
