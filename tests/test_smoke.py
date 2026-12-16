"""Phase 0 smoke tests verifying package import, Apple Silicon MLX runtime, and autodiff."""

import mlx.core as mx
import numpy as np

import maxwell_mlx


def test_package_metadata_and_device_summary():
    info = maxwell_mlx.device_summary()
    assert info["mlx_version"] != "unknown"
    assert "default_device" in info
    assert isinstance(info["metal_available"], bool)


def test_mlx_basic_array_and_autodiff():
    x = mx.array([1.0, 2.0, 3.0], dtype=mx.float32)

    def loss_fn(v):
        return mx.sum(v * v)

    val, grad = mx.value_and_grad(loss_fn)(x)
    mx.eval(val, grad)

    assert np.isclose(float(val.item()), 14.0, rtol=1e-6)
    np.testing.assert_allclose(np.array(grad), np.array([2.0, 4.0, 6.0]), rtol=1e-6)
