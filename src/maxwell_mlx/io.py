"""Portable versioned forward runs. Reading never invokes a solver."""

import json
from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path

import numpy as np

from .result import MonitorResult, SimulationResult, _freeze

_VERSION = "1.0"


def _write(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf8",
    )


def _encode(value, arrays):
    if isinstance(value, np.ndarray):
        key = f"a{len(arrays)}"
        if value.dtype.hasobject:
            raise ValueError("object arrays are not supported")
        arrays[key] = value
        return {"$array": key, "shape": value.shape, "dtype": value.dtype.str}
    if isinstance(value, Mapping):
        return {k: _encode(v, arrays) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(x, arrays) for x in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _decode(value, archive):
    if isinstance(value, list):
        return tuple(_decode(v, archive) for v in value)
    if not isinstance(value, dict):
        return value
    if set(value) == {"$array", "shape", "dtype"} and isinstance(value["$array"], str):
        key = value["$array"]
        if archive is None or key not in archive.files:
            raise ValueError(f"missing array {key}")
        a = archive[key]
        if list(a.shape) != value["shape"] or a.dtype.str != value["dtype"]:
            raise ValueError(f"invalid shape or dtype for {key}")
        return a
    return {k: _decode(v, archive) for k, v in value.items()}


def save(r, path, *, metrics=None, summary=False, animation=False, report=False):
    """Save a complete run in a new directory. Optional metrics are JSON scalars or lists."""
    path = Path(path)
    if animation and not r.snapshots:
        raise ValueError("animation requires snapshots")
    stride = r.config["snapshot_every"]
    expected = range(0, r.config["n_steps"], stride) if stride else ()
    if len(r.snapshots) != len(expected) or not np.array_equal(
        r.snapshot_steps, expected
    ):
        raise ValueError("snapshot steps do not match snapshot_every")
    path.mkdir(parents=True, exist_ok=False)
    arrays = {}
    config = _encode(r.config, arrays)
    config["format_version"] = _VERSION
    _write(path / "config.json", config)
    data = {
        k: getattr(r, k)
        for k in (
            "fields",
            "materials",
            "coordinates",
            "time",
            "frequency",
            "snapshots",
            "snapshot_steps",
        )
    }
    meta = {
        **r.metadata,
        "format_version": _VERSION,
        "performance": r.performance,
        "axes": {
            "fields": "x,y[,rhs]",
            "snapshots": "frame,x,y",
            "probe": "time",
            "dft": "frequency,selected axes",
        },
        "missing": "null = not applicable, empty sequence = not recorded",
        "data": data,
    }
    manifest = _encode(meta, arrays)
    np.savez_compressed(path / "fields.npz", **arrays)
    mon_arrays = {}
    manifest["monitors"] = _encode(
        {name: vars(m) for name, m in r.monitors.items()}, mon_arrays
    )
    if mon_arrays:
        np.savez_compressed(path / "monitors.npz", **mon_arrays)
    _write(path / "metadata.json", manifest)
    if metrics is not None:
        _write(path / "metrics.json", metrics)
    if summary or animation:
        from . import plotting

        if summary:
            fig = plotting.summary(r)
            try:
                fig.savefig(path / "summary.png", dpi=150)
            finally:
                plotting.plt.close(fig)
        if animation:
            plotting.animate(r, path / "animation.gif")
    if report:
        g = r.config["grid"]
        (path / "report.md").write_text(
            f"# {r.config['solver'].upper()} · {r.config['polarization']}\n\n"
            f"{g['nx']} × {g['ny']} · {r.metadata['backend']} · {r.config['precision']}\n\n"
            f"Fields {', '.join(r.fields)} · {len(r.monitors)} monitors · {len(r.snapshots)} frames\n\n"
            "[Configuration](config.json) · [Run metadata](metadata.json)\n",
            encoding="utf8",
        )
    return path


def load(path):
    """Restore raw data and metadata with pickle disabled and no device selection."""
    path = Path(path)
    config, meta = (
        json.loads((path / f"{k}.json").read_text(encoding="utf8"))
        for k in ("config", "metadata")
    )
    version = config.pop("format_version", None)
    if version != meta.get("format_version") or str(version).split(".")[0] != "1":
        raise ValueError("incompatible format_version")
    records = meta.pop("monitors")
    with np.load(path / "fields.npz", allow_pickle=False) as archive:
        config = _decode(config, archive)
        meta = _decode(meta, archive)
    monitors = {}
    if records:
        with np.load(path / "monitors.npz", allow_pickle=False) as archive:
            for name, record in records.items():
                monitors[name] = MonitorResult(**_freeze(_decode(record, archive)))
    data = meta.pop("data")
    performance = meta.pop("performance")
    meta.pop("axes", None)
    meta.pop("missing", None)
    return SimulationResult(
        **_freeze(data),
        config=_freeze(config),
        metadata=_freeze(meta),
        performance=_freeze(performance),
        monitors=_freeze(monitors),
    )


def rerun(r):
    """Rebuild a forward simulation from resolved materials and allowlisted descriptors."""
    from .core import (
        ContinuousWave,
        GaussianPulse,
        LineDFTMonitor2D,
        LineSource2D,
        PointProbe2D,
        PointSource2D,
        UnidirectionalModeSource2D,
    )
    from .simulation import RHS, Boundary, Grid, Material, Simulation

    allowed = {
        obj.__name__: obj
        for obj in (
            ContinuousWave,
            GaussianPulse,
            LineSource2D,
            PointSource2D,
            UnidirectionalModeSource2D,
            PointProbe2D,
            LineDFTMonitor2D,
            RHS,
        )
    }

    def restore(x):
        if not isinstance(x, Mapping):
            return x
        if set(x) == {"start", "stop", "step"}:
            return slice(x["start"], x["stop"], x["step"])
        if x.get("type") not in allowed:
            raise ValueError("unsupported descriptor")
        return allowed[x["type"]](
            **{k: restore(v) for k, v in x.items() if k != "type"}
        )

    c = r.config
    args = {
        f.name: c[f.name]
        for f in fields(Simulation)
        if f.name in c
        and f.name
        not in ("grid", "boundary", "sources", "monitors", "geometry", "background")
    }
    sim = Simulation(
        grid=Grid(**c["grid"]),
        boundary=Boundary(**c["boundary"]),
        background=Material(**r.materials),
        sources=tuple(map(restore, c["sources"])),
        monitors=tuple(map(restore, c["monitors"])),
        **args,
    )
    return sim.run(
        n_steps=c["n_steps"],
        snapshot_every=c["snapshot_every"],
        frequency=c["frequency"],
    )
