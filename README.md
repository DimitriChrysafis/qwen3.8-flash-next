# qwen3.8-flash-next

Runs the 104 GB 4-bit Qwen3.8-Flash-Next (10 of 512 routed experts per layer, 48 layers) on an M3 Max. It does not fit in RAM, so routed experts stay on SSD and stream in on demand. Model architecture metadata from the upstream checkpoint is tracked in [artifacts/official_summary.json](artifacts/official_summary.json).

The primary runtime is Python/MLX in `src/colibri_runtime/`. The C11/Accelerate port in `c/` is an experimental prototype without full-model benchmark parity yet.

## benchmark

![benchmark](images/benchmark.png)

M3 Max, 36 GB, 8 GiB expert cache, MLX 0.32.2. Medians of 5 runs per prompt, 4 generated tokens. `scripts/run_benchmarks.py` writes raw local output to gitignored `artifacts/benchmark_results.json`.

Short prompts (11 tokens) decode at about 15 tok/s. Medium (122 tokens) and long (362 tokens) prompts run at 1.1 to 1.4 tok/s because they need more experts than the cache holds. For the paired 8-prompt bottleneck breakdown, see [moe-prefetch](https://github.com/DimitriChrysafis/moe-prefetch).

One longer run: 64 tokens from a 45-token prompt, 1.33 tok/s, 52.7 GiB read from disk.

```sh
python -m colibri_runtime.cli --model "$MODEL_DIR" --expert-budget-gib 8 --ple-budget-gib 1 --mlx-cache-gib 1 --mlx-memory-gib 28 --io-workers 6 --expert-prefetch 2 --ple-prefetch 8 benchmark --prompt "Write a detailed explanation of how sparse mixture-of-experts inference streams experts from SSD on Apple Silicon. Cover routing, cache eviction, asynchronous prefetch, and the memory and latency tradeoffs in at least 200 words." --max-tokens 64 --runs 1
```

`MODEL_DIR` is the local 4-bit model directory.

## tests

Python: `pytest` (31 passing, 1 skipped without optional `torch`/`transformers`). C prototype: `make -C c test`.
