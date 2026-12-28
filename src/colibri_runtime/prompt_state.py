from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache


def _pack(layer) -> dict[str, mx.array]:
    arrays = {str(i): array for i, array in enumerate(layer.cache)}
    if isinstance(layer, KVCache):
        arrays.update(
            {
                "keys": layer.keys[..., : layer.offset, :],
                "values": layer.values[..., : layer.offset, :],
                "raw": layer.indexer.raw,
                "blocks": layer.indexer.pooled if layer.indexer.count else None,
            }
        )
    return {name: array for name, array in arrays.items() if array is not None and array.size}


def _unpack(layer, arrays: dict[str, mx.array]) -> None:
    if isinstance(layer, KVCache):
        layer.keys, layer.values = arrays["keys"], arrays["values"]
        layer.offset = layer.keys.shape[2]
        layer.indexer.raw, layer.indexer.blocks = arrays.get("raw"), arrays.get("blocks")
        layer.indexer.count = arrays["blocks"].shape[1] if "blocks" in arrays else 0
    layer.cache = [arrays.get(str(i)) for i in range(len(layer.cache))]


def _mark(layer):
    saved = list(layer.cache)
    if isinstance(layer, KVCache):
        return saved, layer.offset, layer.indexer.raw, layer.indexer.count
    return saved


def _rewind(layer, mark) -> None:
    if isinstance(layer, KVCache):
        mark, layer.offset, layer.indexer.raw, layer.indexer.count = mark
    layer.cache = list(mark)


def _fingerprint(model) -> str:
    digest = hashlib.sha256(repr(model.args).encode())
    norm = model.model.hyper_connection_mixer.hc_norm.weight.astype(mx.float32)
    digest.update(np.asarray(norm).tobytes())
    return digest.hexdigest()


class PromptState:
    """The tokens a model has read and the state they left behind."""

    def __init__(self) -> None:
        self.tokens: list[int] = []
        self.cache = None

    def reusable(self, ids: list[int]) -> int:
        count = len(self.tokens)
        return count if count < len(ids) and ids[:count] == self.tokens else 0

    def read(self, model, ids: list[int]) -> mx.array:
        """Read the part of a prompt that is new and return its last logits."""
        start = self.reusable(ids)
        if not start:
            self.tokens, self.cache = [], model.make_cache()
        return self.append(model, ids[start:])

    def append(self, model, ids: list[int], keep: int = 1) -> mx.array:
        tokens, self.tokens = self.tokens, []
        inputs = mx.array([ids], dtype=mx.int32)
        logits = model(inputs, cache=self.cache, logits_to_keep=keep)
        tokens.extend(ids)
        self.tokens = tokens
        return logits

    def mark(self) -> tuple[int, list]:
        return len(self.tokens), [_mark(layer) for layer in self.cache]

    def rewind(self, mark: tuple[int, list]) -> None:
        count, layers = mark
        del self.tokens[count:]
        for layer, saved in zip(self.cache, layers, strict=True):
            _rewind(layer, saved)

    def save(self, path: str | Path, model) -> None:
        if not self.tokens:
            raise ValueError("the prompt state is empty")
        path = Path(path)
        partial = path.with_name(f"{path.name}.{os.getpid()}.safetensors")
        arrays = {
            f"{i}.{name}": array
            for i, layer in enumerate(self.cache)
            for name, array in _pack(layer).items()
        }
        meta = {"tokens": json.dumps(self.tokens), "model": _fingerprint(model)}
        try:
            mx.save_safetensors(str(partial), arrays, meta)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path, model) -> PromptState:
        arrays, meta = mx.load(str(path), format="safetensors", return_metadata=True)
        if meta.get("model") != _fingerprint(model):
            raise ValueError(f"{path} was not saved from this model")
        layers: list[dict[str, mx.array]] = [{} for _ in model.layers]
        for key, array in arrays.items():
            index, name = key.split(".")
            layers[int(index)][name] = array
        state = cls()
        state.cache = model.make_cache()
        for layer, saved in zip(state.cache, layers, strict=True):
            _unpack(layer, saved)
        state.tokens = json.loads(meta["tokens"])
        return state
