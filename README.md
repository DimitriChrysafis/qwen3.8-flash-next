# qwen3.8-flash-next

Runs the 104 GB 4-bit Qwen3.8-Flash-Next (10 of 512 routed experts per layer, 48 layers) on an M3 Max. It does not fit in RAM, so routed experts stay on SSD and stream in on demand. Model architecture metadata from the upstream checkpoint is tracked in [artifacts/official_summary.json](artifacts/official_summary.json).

The primary runtime is Python/MLX in `src/colibri_runtime/`. The C11/Accelerate port in `c/` is an experimental prototype. It has not been benchmarked on the full model yet.

## full-model benchmark (previous runtime)

![benchmark](images/benchmark.png)

M3 Max, 36 GB, 8 GiB expert cache, MLX 0.32.2. Medians of 5 runs per prompt, 4 generated tokens. `scripts/run_benchmarks.py` writes raw local output to gitignored `artifacts/benchmark_results.json`.

Short prompts (11 tokens) decode at about 15 tok/s. Medium (122 tokens) and long (362 tokens) prompts run at 1.1 to 1.4 tok/s because they need more experts than the cache holds. For the paired 8-prompt bottleneck breakdown, see [moe-prefetch](https://github.com/DimitriChrysafis/moe-prefetch).

One longer run: 64 tokens from a 45-token prompt, 1.33 tok/s, 52.7 GiB read from disk.

```sh
python -m colibri_runtime.cli --model "$MODEL_DIR" --expert-budget-gib 8 --ple-budget-gib 1 --mlx-cache-gib 1 --mlx-memory-gib 28 --io-workers 6 --expert-prefetch 2 --ple-prefetch 8 benchmark --prompt "Write a detailed explanation of how sparse mixture-of-experts inference streams experts from SSD on Apple Silicon. Cover routing, cache eviction, asynchronous prefetch, and the memory and latency tradeoffs in at least 200 words." --max-tokens 64 --runs 1
```

`MODEL_DIR` is the local 4-bit model directory.

## performance

These tests used real weights from the first 6 of 48 layers and a 1 GiB expert cache. That gives each layer the same average cache space as 8 GiB on the full model. Other jobs shared the CPU and GPU during the runs.

For Python, both versions processed the same 110 tokens after a 300-token prompt. The order switched every token. With the checkpoint evicted from the OS file cache before the run and caching disabled, median decode time fell from 62–65 ms to 33–34 ms per token. The C timings come from earlier runs without a separate check for cached pages.

| 6-layer slice, 300-token prompt | before | after |
| --- | --- | --- |
| Python decode, median per token | 62 to 65 ms | 33 to 34 ms (1.9x) |
| Python bytes requested per token | 102 MB | 69 MB |
| C decode, median per token | 571 to 607 ms | 28 to 35 ms |
| C prompt | 69 to 74 s | 2.1 to 4.1 s |

### Python and MLX

- Experts are read straight into one fixed MLX buffer, and decode batches the selected experts into one matmul per projection.
- Eviction uses how often an expert was routed to, with 5% decay per token, shared across all layers.
- The next layer's router runs early on the current state, so its likely experts are already being read.
- Single tokens go through compiled graphs, and sparse attention updates its index instead of rebuilding it.
- The graph for the next layer is built while this layer's experts are still being read.
- Prefill groups tokens by expert, batches evictions and computes logits only for the last position during generation.
- The default is 12 I/O workers and 6 expert predictions per layer. Use `--direct-io` to bypass file caching on macOS.

### C and Accelerate

The C runtime keeps experts packed at 4 bits. Decode uses NEON integer dot products, while larger batches unpack weights in chunks for Accelerate's SGEMM. Separate workers read embedding rows while the first layer runs.

Fixes to key/value head grouping, rotary tables and contexts beyond 2,048 tokens brought C and Python logits to a correlation of 0.9994 over 200 decode steps on the slice.

### cache size

These estimates use routes recorded from a 420-token sample and scale the results to 48 layers.

| expert cache | old policy hit rate | new policy hit rate | new SSD reads per token |
| --- | --- | --- | --- |
| 4 GiB | 15% | 47% | 702 MB |
| 8 GiB | 27% | 67% | 441 MB |
| 12 GiB | 35% | 77% | 303 MB |
| 16 GiB | 44% | 84% | 210 MB |
| 20 GiB | 53% | 88% | 159 MB |

### reusing a prompt

`generate --prompt-state FILE` saves the state after the prompt. A later prompt that starts the same way continues from the file and only reads its new tokens. On the slice, a repeated 432-token prompt took 0.18 s instead of 2.0 s. From Python, pass one `PromptState` to every `generate_tokens` call to carry a conversation forward.

```sh
python -m colibri_runtime.cli --model "$MODEL_DIR" generate --chat --prompt-state notes.state --prompt "$(cat notes.md)"
```

### repeated text

`generate --draft-tokens 16` helps when the output repeats earlier text, such as editing a file or quoting a document. When the last 6 tokens appeared before, it guesses that the same text follows and checks up to 16 tokens in one pass. Wrong guesses are undone. It is off by default because checking several tokens at once rounds differently, so a near tie can pick another token.

On the slice, with the output forced to a known text, renaming two variables in a 780-token file took 61 passes instead of 259 and ran 1.7x faster. Continuing C code, where little repeats, ran 1.0 to 1.1x as fast.

## tests

Run `pytest` for Python and `make -C c test` for C. The Python parity test requires the optional `validation` dependencies.
