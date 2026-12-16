"""maxwell-mlx: Apple Silicon native differentiable electromagnetics."""

from __future__ import annotations

__version__ = "0.1.0.dev0"
__all__ = ["__version__", "device_summary", "get_default_device"]


def __getattr__(name: str):
    if name in ("device_summary", "get_default_device"):
        from maxwell_mlx import _device

        return getattr(_device, name)
    raise AttributeError(f"module 'maxwell_mlx' has no attribute {name!r}")
