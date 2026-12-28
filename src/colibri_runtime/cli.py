from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import mlx.core as mx

from .generation import MemorySampler, generate_tokens, metrics
from .load import load, pack_experts
from .prompt_state import PromptState


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a finite positive number")
    return parsed


def _nonnegative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("value must be a finite nonnegative number")
    return parsed


def _probability(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0 < parsed <= 1:
        raise argparse.ArgumentTypeError("value must be in the interval (0, 1]")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be nonnegative")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _bytes_gib(value: float) -> int:
    return int(value * (1 << 30))


def _counters(model: Any) -> dict[str, dict]:
    return {
        "expert": model.expert_store.snapshot(),
        "ple": model.ple_store.snapshot(),
        "disk": model.expert_store.index.snapshot(),
    }


def _delta(after: dict[str, dict], before: dict[str, dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for group in before:
        out[group] = {
            key: after[group][key] - value
            for key, value in before[group].items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and key not in {"inflight", "completed_prefetch", "ready_prefetch", "prefetch_limit"}
        }
        if "cache" in after[group]:
            out[group]["cache"] = {
                key: value - before[group]["cache"].get(key, 0)
                for key, value in after[group]["cache"].items()
                if key in {"hits", "misses", "evictions", "rejected"}
            }
    return out


def _encode(tokenizer: Any, prompt: str, chat: bool) -> list[int]:
    if not chat:
        return tokenizer.encode(prompt)
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _resume(path: Path, model: Any, ids: list[int], longer: list[int]) -> tuple[PromptState, int]:
    """Load the state of a saved prompt, or read and save this one.

    The saved part stops where a longer version of the prompt would differ.
    """
    state = PromptState.load(path, model) if path.exists() else PromptState()
    reused = state.reusable(ids)
    if not reused:
        shared = len(os.path.commonprefix([ids[:-1], longer]))
        state = PromptState()
        if shared:
            state.read(model, ids[:shared])
            state.save(path, model)
    return state, reused


def add_runtime_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--expert-budget-gib", type=_positive_float, default=8.0)
    parser.add_argument("--ple-budget-gib", type=_positive_float, default=1.0)
    parser.add_argument("--mlx-cache-gib", type=_positive_float, default=1.0)
    parser.add_argument("--mlx-memory-gib", type=_positive_float, default=28.0)
    parser.add_argument(
        "--cache-policy", choices=["lru", "lfu", "adaptive", "decay"], default="decay"
    )
    parser.add_argument("--io-workers", type=_positive_int, default=12)
    parser.add_argument("--direct-io", action="store_true", help="bypass the macOS file cache")
    parser.add_argument("--expert-pack", type=Path, help="read experts from a pack-experts file")
    parser.add_argument("--expert-prefetch", type=_nonnegative_int, default=6)
    parser.add_argument("--ple-prefetch", type=_nonnegative_int, default=8)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="colibri-qwen")
    parser.add_argument("--model", required=True)
    add_runtime_options(parser)
    sub = parser.add_subparsers(dest="command", required=True)
    pack = sub.add_parser("pack-experts", help="store each expert contiguously for one read")
    pack.add_argument("--output", type=Path, required=True, help="new .experts file")
    pack.add_argument("--verify", action="store_true", help="read back and compare all bytes")
    gen = sub.add_parser("generate")
    gen.set_defaults(runs=1)
    gen.add_argument("--prompt", required=True)
    gen.add_argument("--max-tokens", type=_nonnegative_int, default=64)
    gen.add_argument("--temperature", type=_nonnegative_float, default=0.0)
    gen.add_argument("--top-p", type=_probability, default=1.0)
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--chat", action="store_true")
    gen.add_argument(
        "--draft-tokens",
        type=_nonnegative_int,
        default=0,
        help="guess up to this many tokens from earlier text and check them in one pass",
    )
    gen.add_argument(
        "--prompt-state",
        type=Path,
        help="save the prompt's state here, or continue from it if the prompt starts the same",
    )
    bench = sub.add_parser("benchmark")
    bench.set_defaults(
        chat=False, prompt_state=None, temperature=0.0, top_p=1.0, seed=0, draft_tokens=0
    )
    bench.add_argument("--prompt", required=True)
    bench.add_argument("--max-tokens", type=_nonnegative_int, default=32)
    bench.add_argument(
        "--runs", type=_positive_int, default=1, help="repeat with the same model and expert cache"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "pack-experts":
        size = pack_experts(args.model, args.output, verify=args.verify)
        print(json.dumps({"expert_pack": str(args.output), "bytes": size}))
        return 0
    mx.set_cache_limit(_bytes_gib(args.mlx_cache_gib))
    mx.set_memory_limit(_bytes_gib(args.mlx_memory_gib))
    mx.reset_peak_memory()
    sampler = MemorySampler()
    model = None
    try:
        t0 = time.perf_counter()
        model, tokenizer = load(
            args.model,
            expert_budget_bytes=_bytes_gib(args.expert_budget_gib),
            ple_budget_bytes=_bytes_gib(args.ple_budget_gib),
            cache_policy=args.cache_policy,
            io_workers=args.io_workers,
            direct_io=args.direct_io,
            expert_pack=args.expert_pack,
            prefetch_experts=args.expert_prefetch,
            prefetch_ple=args.ple_prefetch,
        )
        loaded = time.perf_counter() - t0
        load_memory = sampler.snapshot()
        load_memory["peak_mlx_bytes"] = mx.get_peak_memory()
        ids = _encode(tokenizer, args.prompt, args.chat)
        decoder = tokenizer.detokenizer if args.command == "generate" else None

        def stream(token: int) -> None:
            decoder.add_token(token)
            if segment := decoder.last_segment:
                print(segment, end="", flush=True)

        reports = []
        for run in range(args.runs):
            sampler.reset()
            mx.reset_peak_memory()
            before = _counters(model)
            state, reused = None, 0
            started = time.perf_counter()
            if args.prompt_state is not None:
                longer = _encode(tokenizer, f"{args.prompt}\n\nx", args.chat)
                state, reused = _resume(args.prompt_state, model, ids, longer)
            generated, timing = generate_tokens(
                model,
                ids,
                args.max_tokens,
                args.temperature,
                args.top_p,
                model.args.text.eos_token_id,
                args.seed + run,
                on_token=stream if decoder is not None else None,
                state=state,
                draft_tokens=args.draft_tokens,
            )
            if decoder is not None:
                timing.update(started=started, reused=reused)
                decoder.finalize()
                print(decoder.last_segment)
            report = metrics(
                model,
                len(ids),
                len(generated),
                timing,
                loaded if run == 0 else 0.0,
                sampler.snapshot(),
            )
            report["run_counters"] = _delta(report, before)
            if run == 0:
                report["load_memory"] = load_memory
            reports.append(report)
        print(json.dumps(reports if args.runs > 1 else reports[0], indent=2))
        return 0
    finally:
        sampler.close()
        if model is not None:
            model.close()


if __name__ == "__main__":
    raise SystemExit(main())
