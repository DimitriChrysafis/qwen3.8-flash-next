"""Compare the C and MLX runtimes on the same generated checkpoint."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np
from tiny import build_checkpoint

from colibri_runtime.load import load_model


def compare(root: Path) -> None:
    build_checkpoint(root)
    binary = Path(__file__).resolve().parents[1] / "test_model"
    subprocess.run([binary, root, root], check=True)
    model, _ = load_model(root, expert_budget_bytes=1 << 20, ple_budget_bytes=1 << 16)
    try:
        ids = mx.array([[2, 3, 4, 1, 5, 6]])
        for phase, chunks in (("logits", [ids]), ("decode", mx.split(ids, ids.shape[1], axis=1))):
            cache = model.make_cache()
            outputs = [model(chunk, cache=cache) for chunk in chunks]
            expected = np.asarray(mx.concatenate(outputs, axis=1).astype(mx.float32))
            actual = np.fromfile(root / f"qwen_{phase}_c.bin", np.float32).reshape(expected.shape)
            np.testing.assert_allclose(actual, expected, atol=0.01, rtol=0)
            np.testing.assert_array_equal(actual.argmax(-1), expected.argmax(-1))
            print(f"{phase} max absolute difference {np.abs(actual - expected).max():.5f}")
    finally:
        model.close()


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        compare(Path(temp))
