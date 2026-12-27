"""Read-only forward results. Adjoint and VJP APIs remain separate."""

import platform
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from importlib.metadata import version
from pathlib import Path
from types import MappingProxyType

import numpy as np

from . import __version__


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(map(_freeze, value))
    if isinstance(value, np.ndarray):
        value = value.view()
        value.flags.writeable = False
    return value


@dataclass(frozen=True)
class MonitorResult:
    kind: str
    component: str
    selection: tuple
    values: np.ndarray
    frequency: np.ndarray | None = None


@dataclass(frozen=True)
class SimulationResult:
    fields: Mapping[str, np.ndarray]
    coordinates: Mapping[str, tuple[np.ndarray, np.ndarray]]
    time: np.ndarray | None
    frequency: np.ndarray | None
    monitors: Mapping[str, MonitorResult]
    snapshots: tuple[np.ndarray, ...]
    snapshot_steps: np.ndarray
    config: Mapping
    materials: Mapping[str, np.ndarray]
    metadata: Mapping
    performance: Mapping


@cache
def _revision():
    """Record the checkout revision at first use for this loaded process."""
    root = Path(__file__).resolve().parents[2]
    if (root / ".git").exists():
        try:
            return subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return None


def _build(
    config,
    materials,
    fields,
    offsets,
    *,
    time=None,
    frequency=None,
    monitors=None,
    snapshots=(),
    steps=(),
    wall=None,
    throughput=None,
    dispatch_stats=None,
):
    g = config["grid"]
    coordinates = {}
    for name, field in fields.items():
        # An edge axis has one fewer sample and starts half a cell in.
        coordinates[name] = tuple(
            (np.arange(n, dtype=float) + (g["n" + axis] - n) / 2) * g["d" + axis]
            for axis, n in zip("xy", field.shape)
        )
    backend = config["backend"]
    metadata = {
        "format_version": "1.0",
        "package": __version__,
        "git": _revision(),
        "python": platform.python_version(),
        "mlx": version("mlx") if backend.startswith("mlx") else None,
        "backend": backend,
        "device": "gpu" if backend == "mlx-metal" else "cpu",
        "seed": None,
        "field_time_offsets": offsets,
        "length_unit_m": g["length_unit_m"],
        "units": {"length": "L", "time": "L/c0", "frequency": "c0/L", "field": "a.u."},
        "sampling": "post-update k*dt" if time is not None else "single frequency",
    }
    performance = {"wall_time_s": wall, "throughput_mcells_s": throughput}
    if dispatch_stats:
        performance["dispatch"] = dispatch_stats
    return SimulationResult(
        *map(
            _freeze,
            (
                fields,
                coordinates,
                time,
                frequency,
                monitors or {},
                snapshots,
                np.asarray(steps, dtype=np.int64),
                config,
                materials,
                metadata,
                performance,
            ),
        )
    )


def from_fdtd(raw, *, config, materials):
    """Wrap legacy storage without stacking or copying the field history."""
    tm = raw.polarization == "TMz"
    primary = "Ez" if tm else "Hz"
    offsets = {
        k: 0 if k == primary else (-0.5 if tm else 0.5) for k in raw.final_fields
    }
    monitors = {}
    for m in config["monitors"]:
        name = m["name"]
        if name in raw.probes:
            monitors[name] = MonitorResult(
                "probe", primary, (m["ix"], m["iy"]), _freeze(raw.probes[name])
            )
        else:
            monitors[name] = MonitorResult(
                "dft",
                primary,
                _freeze((m["x_slice"], m["y_slice"])),
                _freeze(raw.dft[name]),
                _freeze(np.asarray(m["frequencies"], dtype=float)),
            )
    return _build(
        config,
        materials,
        raw.final_fields,
        offsets,
        time=np.arange(raw.n_steps) * raw.dt,
        monitors=monitors,
        snapshots=raw.snapshots,
        steps=raw.snapshot_steps,
        wall=raw.wall_time_s,
        throughput=raw.throughput_mcells_s,
        dispatch_stats=raw.dispatch_stats,
    )


def from_fdfd(raw, *, config, materials):
    """Keep the optional RHS axis separate from the frequency coordinate."""
    return _build(
        config,
        materials,
        {"Ez": raw},
        {},
        frequency=np.array([config["frequency"]], dtype=float),
    )
