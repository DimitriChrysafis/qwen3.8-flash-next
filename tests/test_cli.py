import json

import pytest
from mlx_lm.tokenizer_utils import NaiveStreamingDetokenizer
from tiny import build_checkpoint

from colibri_runtime import cli
from colibri_runtime.load import load_model


class ByteTokenizer:
    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, ids):
        return bytes(ids).decode(errors="replace")

    @property
    def detokenizer(self):
        return NaiveStreamingDetokenizer(self)


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    build_checkpoint(tmp_path)

    def load(path, **kwargs):
        model, _ = load_model(path, expert_budget_bytes=1 << 20, ple_budget_bytes=1 << 16)
        return model, ByteTokenizer()

    monkeypatch.setattr(cli, "load", load)
    return ["--model", str(tmp_path)]


def test_generate_streams_split_utf8_and_flushes(checkpoint, monkeypatch, capsys):
    seen = []

    def generate(*args, on_token, **kwargs):
        output = list(b"caf\xc3\xa9 \xe2")
        for token in output:
            on_token(token)
            seen.append(capsys.readouterr().out)
        return output, {"started": 0, "prefill_done": 1, "first_token": 1, "done": 2}

    monkeypatch.setattr(cli, "generate_tokens", generate)
    cli.main([*checkpoint, "generate", "--prompt", "1234"])
    tail, report = capsys.readouterr().out.split("\n", 1)
    assert "".join(seen[:4]) == "caf"
    assert "".join(seen) + tail == "café �"
    assert json.loads(report)["generated_tokens"] == 7


@pytest.mark.parametrize("runs", [1, 3])
def test_benchmark_reports_each_run(checkpoint, capsys, runs):
    cli.main(
        [*checkpoint, "benchmark", "--prompt", "1234", "--runs", str(runs), "--max-tokens", "4"]
    )
    result = json.loads(capsys.readouterr().out)
    reports = [result] if runs == 1 else result
    assert len(reports) == runs
    total = 0
    for i, report in enumerate(reports):
        assert ("load_memory" in report) == (i == 0)
        assert (report["load_seconds"] > 0) == (i == 0)
        delta = report["run_counters"]
        total += delta["disk"]["bytes_read"]
        assert total == report["disk"]["bytes_read"]
        assert "effective_bytes_per_second" not in delta["disk"]
        assert "prefetch_hit_rate" not in delta["expert"]
        assert delta["expert"]["routes"] > 0
    assert total > 0


def test_prompt_state_reports_the_saved_prefix(checkpoint, tmp_path, capsys):
    path = tmp_path / "saved.state"
    generate = [*checkpoint, "generate", "--prompt-state", str(path), "--max-tokens", "1"]
    for prompt, reused in [("1234", 0), ("12345", 3), ("54321", 0)]:
        cli.main([*generate, "--prompt", prompt])
        report = json.loads(capsys.readouterr().out.split("\n", 1)[1])
        assert report["reused_tokens"] == reused
        assert report["prompt_tokens"] == len(prompt)
        assert report["generated_tokens"] == 1
