from __future__ import annotations

import json

import mlx.core as mx
from mlx.utils import tree_flatten

from colibri_runtime.model import Model, ModelArgs

TEXT = dict(
    vocab_size=64,
    hidden_size=64,
    num_hidden_layers=3,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=16,
    layer_types=["linear_attention", "linear_attention", "full_attention"],
    linear_num_key_heads=1,
    linear_num_value_heads=2,
    linear_key_head_dim=32,
    linear_value_head_dim=16,
    num_experts=12,
    num_experts_per_tok=3,
    moe_intermediate_size=32,
    shared_expert_intermediate_size=32,
    hc_count=2,
    hc_lowrank=16,
    ple_layer_ids=[2],
    ple_embed_dim=64,
    ple_conv_kernel_size=2,
    heads_per_ngram=1,
    ngram_vocab_size_base=31,
    split_ngram_parts=2,
    indexer_n_heads=2,
    indexer_head_dim=8,
    indexer_budget=8,
    indexer_compress_ratio=2,
    eos_token_id=1,
    partial_rotary_factor=0.5,
    rope_theta=10000.0,
)
QUANT = {"group_size": 32, "bits": 4}


def build_checkpoint(path, **overrides) -> None:
    config = {"text_config": {**TEXT, **overrides}, "quantization": QUANT}
    args = ModelArgs.from_dict(config)
    text = args.text
    mx.random.seed(7)
    tensors = {
        f"language_model.{name}": (mx.random.normal(value.shape) * 0.2).astype(mx.bfloat16)
        if mx.issubdtype(value.dtype, mx.floating)
        else value
        for name, value in tree_flatten(Model(args, None, None).parameters())
    }

    def quantized(name: str, shape: tuple[int, ...]) -> None:
        parts = mx.quantize(mx.random.normal(shape).astype(mx.bfloat16) * 0.2, **QUANT)
        for suffix, value in zip(("weight", "scales", "biases"), parts, strict=True):
            tensors[f"language_model.{name}.{suffix}"] = value

    for layer in range(text.num_hidden_layers):
        base = f"model.layers.{layer}.mlp.switch_mlp"
        inner = (text.num_experts, text.moe_intermediate_size, text.hidden_size)
        quantized(f"{base}.gate_proj", inner)
        quantized(f"{base}.up_proj", inner)
        quantized(f"{base}.down_proj", (inner[0], inner[2], inner[1]))
    table = f"model.layers.{text.ple_layer_ids[0] - 1}.ple.ple_embedding.ngram_embedding"
    heads = (text.ngram_size - 1) * text.heads_per_ngram
    for shard in range(text.split_ngram_parts):
        quantized(f"{table}.shard_{shard}", (64, text.ple_embed_dim // heads))
    mx.eval(tensors)
    mx.save_safetensors(str(path / "model.safetensors"), tensors)
    (path / "config.json").write_text(json.dumps(config))
