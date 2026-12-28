from __future__ import annotations

import json
import os
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest
from safetensors.numpy import save_file

import colibri_runtime.storage as storage
from colibri_runtime.cli import main as cli_main
from colibri_runtime.expert_pack import ExpertLayout
from colibri_runtime.load import load_model, pack_experts
from colibri_runtime.storage import RowPool, SafeTensorIndex
from tests.tiny import build_checkpoint


def _two_shard_checkpoint(root):
    tensors = {}
    for layer in range(3):
        for i, proj in enumerate(("gate", "up", "down")):
            for j, suffix in enumerate(("weight", "scales", "biases")):
                cols = (32, 4, 4)[j]
                values = np.arange(17 * cols, dtype=np.uint16).reshape(17, cols)
                values = values + 1000 * (9 * layer + 3 * i + j)
                tensors[f"model.layers.{layer}.mlp.switch_mlp.{proj}_proj.{suffix}"] = values
    items = list(tensors.items())
    save_file(dict(items[::2]), root / "part-1.safetensors")
    save_file(dict(items[1::2]), root / "part-2.safetensors")
    return tensors


def test_pack_layout_bytes_and_validation(tmp_path):
    tensors = _two_shard_checkpoint(tmp_path)
    pack = tmp_path / "model.experts"
    with SafeTensorIndex(tmp_path) as index:
        layout = ExpertLayout(index, num_layers=3, num_experts=17)
        assert layout.write(pack, verify=True) == 4 * 16_384
        with pytest.raises(FileExistsError):
            layout.write(pack)
        with pytest.raises(ValueError):
            layout.write(tmp_path / "bad.safetensors")
        with patch.object(layout, "_rows", side_effect=OSError("aborted")):
            before = set(tmp_path.iterdir())
            with pytest.raises(OSError):
                layout.write(tmp_path / "aborted.experts")
            assert set(tmp_path.iterdir()) == before

        blob = pack.read_bytes()
        expected = b"".join(
            tensors[name][8].tobytes() for name in tensors if "layers.1." in name
        )
        start = 32_768 + 8 * len(expected)
        assert blob[start : start + len(expected)] == expected

        groups = layout.packed_groups(pack)
        factories = [RowPool]
        if storage._rowio is not None:
            factories.append(storage._rowio.Pool)
        rows = [16, 1, 0, 5, 7, 8]
        slots = [0, 4, 2, 1, 5, 3]
        for factory in factories:
            raw = np.zeros((6, layout.row_bytes), dtype=np.uint8)
            pool = factory(3, [raw], groups)
            try:
                pool.load(1, rows, slots).result()
                assert pool.stats()[1] == len(rows) * layout.row_bytes
                with pytest.raises(IndexError):
                    pool.load(0, [17], [0])
                with pytest.raises(IndexError):
                    pool.load(0, [16], [6])
                if factory is RowPool:
                    real_preadv = os.preadv

                    def short(fd, views, offset, read=real_preadv):
                        return read(fd, [views[0][:5]], offset)

                    with patch("os.preadv", short):
                        pool.load(2, rows, slots).result()
                else:
                    pool.load(2, rows, slots).result()
                for row, slot in zip(rows, slots, strict=True):
                    want = b"".join(
                        tensors[info.name][row].tobytes()
                        for info in layout.layers[2].values()
                    )
                    assert raw[slot].tobytes() == want
            finally:
                pool.close()

        pack.write_bytes(blob[:-1])
        with pytest.raises(ValueError):
            layout.packed_groups(pack)
        corrupted = bytearray(blob)
        corrupted[16_384] ^= 0xFF
        pack.write_bytes(corrupted)
        with pytest.raises(ValueError):
            layout.packed_groups(pack)
        pack.write_bytes(blob)
        os.utime(tmp_path / "part-1.safetensors", ns=(100_000_000, 100_000_000))
        with pytest.raises(ValueError):
            layout.packed_groups(pack)


def test_pack_experts_cli_and_model_parity(tmp_path, capsys):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    build_checkpoint(model_dir)
    pack = tmp_path / "model.experts"

    assert (
        cli_main(["--model", str(model_dir), "pack-experts", "--output", str(pack), "--verify"])
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["bytes"] == pack.stat().st_size
    assert pack_experts(model_dir, tmp_path / "model2.experts") == payload["bytes"]

    with SafeTensorIndex(model_dir) as index:
        row_bytes = ExpertLayout(index, num_layers=3, num_experts=12).row_bytes
    prompt = mx.array([[2, 5, 7, 11, 13]], dtype=mx.int32)
    step = mx.array([[17]], dtype=mx.int32)
    for direct_io in (False, True):
        for slots in (3, 36):
            budget = row_bytes * slots
            ref_model, _ = load_model(
                model_dir,
                expert_budget_bytes=budget,
                ple_budget_bytes=65_536,
                io_workers=2,
                direct_io=direct_io,
            )
            packed_model, _ = load_model(
                model_dir,
                expert_budget_bytes=budget,
                ple_budget_bytes=65_536,
                io_workers=2,
                direct_io=direct_io,
                expert_pack=pack,
            )
            try:
                assert not ref_model.load_stats["packed_experts"]
                assert packed_model.load_stats["packed_experts"]
                assert (
                    packed_model.expert_store._expert_bytes
                    == ref_model.expert_store._expert_bytes
                )
                ref_cache, packed_cache = ref_model.make_cache(), packed_model.make_cache()
                ref_pre = np.asarray(ref_model(prompt, cache=ref_cache).astype(mx.float32))
                pk_pre = np.asarray(packed_model(prompt, cache=packed_cache).astype(mx.float32))
                assert np.array_equal(ref_pre, pk_pre)
                ref_dec = np.asarray(ref_model(step, cache=ref_cache).astype(mx.float32))
                pk_dec = np.asarray(packed_model(step, cache=packed_cache).astype(mx.float32))
                assert np.array_equal(ref_dec, pk_dec)
            finally:
                ref_model.close()
                packed_model.close()
