"""Apple Silicon / MLX device inspection helpers."""

from __future__ import annotations

import platform
from typing import Any

import mlx.core as mx


def get_default_device() -> mx.Device:
    """Return the active MLX default device (Metal GPU on Apple Silicon)."""
    return mx.default_device()


def device_summary() -> dict[str, Any]:
    """Return a concise dictionary describing the local MLX runtime & hardware."""
    dev = mx.default_device()
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "mlx_version": getattr(mx, "__version__", "unknown"),
        "default_device": str(dev),
        "metal_available": mx.metal.is_available(),
    }
    if info["metal_available"]:
        try:
            dev_info_fn = getattr(mx, "device_info", mx.metal.device_info)
            metal_info = dev_info_fn()
            info["metal_device_name"] = metal_info.get("device_name", "Apple Silicon GPU")
            info["max_recommended_working_set_gb"] = round(
                metal_info.get("max_recommended_working_set_size", 0) / (1024**3), 2
            )
            info["memory_gb"] = round(metal_info.get("memory_size", 0) / (1024**3), 2)
        except Exception:
            pass
    return info
