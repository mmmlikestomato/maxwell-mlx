"""Forward routing with optional machine-local, offline measurements."""

import json
import math
import os
from functools import lru_cache
from numbers import Real
from pathlib import Path

from .core import PointSource2D

_LOCAL = Path(__file__).with_name("_metal_profile.json")
_LIB = Path(__file__).parent / "fdtd" / "_dispatch.dylib"


@lru_cache(maxsize=1)
def runtime_key():
    from ._device import device_summary

    info = device_summary()
    return [1, info.get("metal_device_name"), info["platform"], info["mlx_version"]]


def workload_key(grid, steps, source):
    return ",".join(
        str(int(v))
        for v in (
            grid.nx,
            grid.ny,
            grid.npml_x,
            grid.npml_y,
            steps,
            source.ix,
            source.iy,
        )
    )


@lru_cache(maxsize=4)
def _load(path, stamp):
    profile = json.loads(path.read_text())
    if profile["runtime"] != runtime_key() or not isinstance(profile["choices"], dict):
        return {}
    return profile["choices"]


def _positive(value):
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def validate_budget(engine, budget):
    if budget is not None and (engine != "auto" or not _positive(budget)):
        raise ValueError(
            "memory_budget_mib requires auto and a positive finite MiB value"
        )


def measured_engine(grid, steps, source, memory_budget_mib=None):
    """Filter measured RSS plus 5% headroom. This is not a process limit."""
    validate_budget("auto", memory_budget_mib)
    path = Path(os.environ.get("MAXWELL_MLX_PROFILE", _LOCAL))
    choice = None
    try:
        table = _load(path, path.stat().st_mtime_ns)
        choice = table.get(workload_key(grid, steps, source))
    except (OSError, ValueError, TypeError, KeyError):
        pass
    if isinstance(choice, dict):
        viable = []
        for name, metrics in choice.items():
            if name not in (
                "pipeline",
                "stream",
                "reuse",
                "resident",
            ) or not isinstance(metrics, dict):
                continue
            if name != "pipeline" and not _LIB.is_file():
                continue
            rss, score = metrics.get("rss_mib"), metrics.get("score_ms")
            if _positive(rss) and _positive(score):
                viable.append((score, 1.05 * rss, name))
        for _, required, name in sorted(viable):
            if memory_budget_mib is None or required <= memory_budget_mib:
                return name
        if viable:
            minimum = min(row[1] for row in viable)
            raise MemoryError(
                f"memory_budget_mib too low: calibrated minimum {minimum:.3f} MiB including headroom"
            )
    if memory_budget_mib is not None:
        raise ValueError("memory_budget_mib needs matching RSS calibration")
    if choice in ("stream", "reuse") and _LIB.is_file():
        return choice
    return "pipeline"


def select_engine(
    engine,
    metal,
    compiled,
    polarization,
    steps,
    sources,
    observed,
    grid=None,
    memory_budget_mib=None,
):
    validate_budget(engine, memory_budget_mib)
    if engine != "auto":
        return engine
    eligible = metal and compiled and polarization == "TMz" and steps >= 32
    point = (
        not observed
        and sources
        and len(sources) == 1
        and isinstance(sources[0], PointSource2D)
    )
    if memory_budget_mib is not None and not (eligible and point and grid is not None):
        raise ValueError(
            "memory_budget_mib requires a calibrated single-point Metal TMz final-field run"
        )
    if not eligible:
        return "standard"
    if point:
        return (
            measured_engine(grid, steps, sources[0], memory_budget_mib)
            if grid is not None
            else "pipeline"
        )
    return "tiled"
