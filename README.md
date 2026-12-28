# Qwen3.8-Flash-Next on Apple silicon

The 4-bit model takes 104 GB on disk. It runs on a 36 GB Mac because each token uses only 10 of the 512 experts in each layer. This MLX runtime reads those experts from SSD and keeps the most useful ones in an 8 GiB cache.

## Run

Use Python 3.11 or newer and the Xcode Command Line Tools. Point `MODEL_DIR` at a local copy of `pipenetwork/Qwen3.8-Flash-Next-MLX-4bit`. Installation leaves the weights alone.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .

MODEL_DIR=/path/to/checkpoint
colibri-qwen --model "$MODEL_DIR" generate --chat --prompt "Why is the sky blue?"
```

For repeated prompts, add `--prompt-state notes.state` to save and reuse the common prefix. To change the cache size, put `--expert-budget-gib` before `generate`.

## Speed

An earlier build on a 36 GB M3 Max decoded **1.33 tokens/s** over a 64-token reply to a 45-token prompt. It read 52.7 GiB with an 8 GiB expert cache.

Short runs can look much faster once the experts are in memory. With an 11-token prompt and four generated tokens, the first run decoded 1.24 tokens/s. The median over five runs was 15.04 tokens/s.

```sh
colibri-qwen --model "$MODEL_DIR" benchmark --prompt "Explain sparse routing." --max-tokens 64 --runs 3
```

Runs share the cache. Compare the first run with later ones and check `run_counters.disk.bytes_read` for each.

## Tests

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
make -C c test parity
```

The tests use tiny local fixtures. The `parity` target compares the experimental [C port](c/) with MLX. The optional Transformers comparison needs `.[validation]`.
