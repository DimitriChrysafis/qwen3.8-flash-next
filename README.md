# Qwen3.8-Flash-Next on a 36 GB M3 Max

The 4-bit weights take up 104 GB. MLX streams experts from the SSD and caches 8 GiB in RAM.

An earlier build averaged **1.33 tokens/s** for a 64-token reply to a 45-token prompt.

For an 11-token prompt and a four-token reply, the first run averaged 1.24 tokens/s. The median across five runs sharing the cache was 15.04 tokens/s.
