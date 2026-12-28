# Qwen3.8-Flash-Next on a 36 GB Mac

The 4-bit weights take up 104 GB. MLX streams experts from the SSD into an 8 GiB cache.

<p align="center">
  <img src="images/4bit.svg" alt="64-token replies in 4-bit. An earlier build on a 36 GB M3 Max decoded 1.33 tokens/s. Slotstream 0.2.17 on a 16 GB M1 decoded 1.76 tokens/s.">
  <img src="images/iq3.svg" alt="200-token replies in IQ3_XXS on a 32 GB M4 Mac mini. Strata decoded 10.0 tokens/s with Metal and llama.cpp decoded 4.1 tokens/s on CPU.">
</p>

[An earlier build](https://github.com/DimitriChrysafis/qwen3.8-flash-next/blob/900cc83b702810df9acf818e4d66c9ca73d443c2/README.md#benchmark) and [Slotstream](https://github.com/atbender/qwen38-flash-next-mac-mini/blob/fc9b2d5af2b3105260355d08d30d27028a77b261/README.md#measured-result) used different Macs and prompts (45 vs. 19 tokens). The [M4 comparison](https://github.com/Niko1221/Strata/blob/642d27b6a5a3e8acfd5db6ee241a3ac509275efa/docs/MAC.md?plain=1#L233-L240) shows five-run medians for the same prompt on one Mac mini.
