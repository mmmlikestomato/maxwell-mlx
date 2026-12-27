"""Validated, normalized 2D forward simulations. See docs/architecture/api_design.md."""

from dataclasses import dataclass, fields, is_dataclass
from numbers import Integral, Real
from typing import TYPE_CHECKING

import numpy as np

from .core import (
    ContinuousWave,
    GaussianPulse,
    LineDFTMonitor2D,
    LineSource2D,
    PointProbe2D,
    PointSource2D,
    UnidirectionalModeSource2D,
    YeeGrid2D,
)
from .result import _freeze

if TYPE_CHECKING:
    from .result import SimulationResult


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(x):
    return isinstance(x, Integral) and not isinstance(x, bool)


def _positive(x, name):
    _check(
        isinstance(x, Real) and not isinstance(x, bool) and np.isfinite(x) and x > 0,
        f"{name} must be positive and finite",
    )


def _copy(x):
    if isinstance(x, np.ndarray):
        a = x.copy()
        a.flags.writeable = False
        return a
    if is_dataclass(x):
        return type(x)(**{f.name: _copy(getattr(x, f.name)) for f in fields(x)})
    if isinstance(x, (tuple, list)):
        return tuple(map(_copy, x))
    return x


def _record(x):
    if is_dataclass(x):
        return dict(
            type=type(x).__name__,
            **{f.name: _record(getattr(x, f.name)) for f in fields(x)},
        )
    if isinstance(x, slice):
        return {"start": x.start, "stop": x.stop, "step": x.step}
    return x


@dataclass(frozen=True)
class Grid:
    nx: int
    ny: int
    dx: float
    dy: float | None = None
    length_unit_m: float = 1e-6

    def __post_init__(self):
        if self.dy is None:
            object.__setattr__(self, "dy", self.dx)
        for key in ("nx", "ny"):
            n = getattr(self, key)
            _check(_integer(n) and n >= 5, f"{key} must be an integer >= 5")
        for key in ("dx", "dy", "length_unit_m"):
            _positive(getattr(self, key), key)


@dataclass(frozen=True)
class Material:
    eps_r: float | np.ndarray = 1.0
    mu_r: float | np.ndarray = 1.0
    sigma_e: float | np.ndarray = 0.0


@dataclass(frozen=True)
class Region:
    mask: np.ndarray
    material: Material


@dataclass(frozen=True)
class Boundary:
    kind: str
    npml_x: int
    npml_y: int


@dataclass(frozen=True)
class RHS:
    values: np.ndarray


def _materials(shape, background, geometry):
    maps = {}
    for region in geometry:
        _check(
            isinstance(region, Region)
            and isinstance(region.mask, np.ndarray)
            and region.mask.dtype == bool
            and region.mask.shape == shape,
            f"Region.mask must be boolean {shape}",
        )
    for key in ("eps_r", "mu_r", "sigma_e"):
        for region in (None, *geometry):
            mat = background if region is None else region.material
            _check(isinstance(mat, Material), "expected Material")
            value = getattr(mat, key)
            _check(
                isinstance(value, (Real, np.ndarray, tuple)),
                f"{key} must be scalar or NumPy data",
            )
            a = np.asarray(value)
            _check(
                a.dtype.kind in "fiu"
                and (not a.ndim or (region is None and a.shape == shape)),
                f"{key} requires scalar or background {shape}",
            )
            _check(
                np.isfinite(a).all()
                and (a.min() >= 0 if key == "sigma_e" else a.min() > 0),
                f"invalid {key}: require finite eps_r,mu_r > 0 and sigma_e >= 0",
            )
            if region is None:
                maps[key] = np.broadcast_to(a, shape).astype(float)
            else:
                maps[key][region.mask] = a
    return _freeze(maps)


def _indices(index, n):
    if isinstance(index, slice):
        _check(
            all(v is None or _integer(v) for v in (index.start, index.stop, index.step))
            and (index.step is None or index.step > 0)
            and (index.start is None or index.start >= 0)
            and (index.stop is None or index.stop <= n),
            "slice outside grid or nonpositive stride",
        )
        r = range(*index.indices(n))
        _check(
            len(r) > 0 and (index.stop is None or index.stop >= 0),
            "empty or negative slice",
        )
        return r
    _check(_integer(index) and 0 <= index < n, f"index must be in [0,{n})")
    return range(index, index + 1)


def _validate_sampling(sources, monitors, grid, tm):
    shape = (grid.nx - int(not tm), grid.ny - int(not tm))
    limit = 0.5 / grid.dt
    names = set()
    for m in monitors:
        _check(isinstance(m, (PointProbe2D, LineDFTMonitor2D)), "unsupported monitor")
        _check(
            isinstance(m.name, str) and m.name and m.name not in names,
            "monitor names must be nonempty and unique",
        )
        names.add(m.name)
        if isinstance(m, LineDFTMonitor2D):
            f = m.frequencies
            _check(
                np.isfinite(f).all() and (abs(f) <= limit).all(),
                "monitor frequencies exceed Nyquist or are nonfinite",
            )
    for src in sources:
        _check(
            isinstance(src, (PointSource2D, LineSource2D, UnidirectionalModeSource2D)),
            "unsupported FDTD source",
        )
        w = src.waveform
        _check(
            isinstance(w, (GaussianPulse, ContinuousWave)),
            "use GaussianPulse or ContinuousWave",
        )
        _check(
            all(
                v is None or isinstance(v, Real) and np.isfinite(v)
                for v in vars(w).values()
            ),
            "waveform parameters must be finite",
        )
        _positive(w.f0, "f0")
        _check(w.f0 <= limit, "source f0 exceeds Nyquist")
        if isinstance(w, GaussianPulse):
            _positive(w.fwidth, "fwidth")
        else:
            _check(w.ramp_cycles >= 0, "ramp_cycles must be nonnegative")
        if isinstance(src, UnidirectionalModeSource2D):
            _check(
                tm
                and src.direction in (-1, 1)
                and src.profile is not None
                and isinstance(src.y_slice, slice),
                "mode source requires TMz, direction ±1, y_slice and profile",
            )
            _positive(src.n_eff, "n_eff")
    for obj in (*sources, *monitors):
        if isinstance(obj, (PointSource2D, PointProbe2D)):
            idx = obj.ix, obj.iy
            _check(all(map(_integer, idx)), "point indices must be integers")
        elif isinstance(obj, UnidirectionalModeSource2D):
            idx = obj.ix, obj.y_slice
            _check(_integer(obj.ix), "mode ix must be integer")
        else:
            idx = obj.x_slice, obj.y_slice
        axes = [_indices(i, n) for i, n in zip(idx, shape)]
        if tm and hasattr(obj, "waveform"):
            _check(
                all(r[0] > 0 and r[-1] < n - 1 for r, n in zip(axes, shape)),
                "TMz source must be interior",
            )
        if getattr(obj, "profile", None) is not None:
            profile = np.asarray(obj.profile)
            expected = tuple(len(r) for r, i in zip(axes, idx) if isinstance(i, slice))
            _check(
                profile.shape == expected
                and profile.dtype.kind in "fiu"
                and np.isfinite(profile).all(),
                f"profile must be finite real {expected}",
            )


@dataclass(frozen=True, kw_only=True)
class Simulation:
    """One immutable setup. Each run begins with zero fields."""

    grid: Grid
    solver: str = "fdtd"
    background: Material = Material()
    geometry: tuple = ()
    sources: tuple = ()
    monitors: tuple = ()
    polarization: str = "TMz"
    boundary: Boundary | None = None
    backend: str | None = None
    precision: str | None = None
    courant: float | None = None
    compiled: bool | None = None
    eval_every: int | None = None
    source_mode: str | None = None
    engine: str | None = None
    memory_budget_mib: float | None = None

    def __post_init__(self):
        g = self.grid
        _check(isinstance(g, Grid), "grid must be Grid")
        _check(self.solver in ("fdtd", "fdfd"), "solver must be fdtd or fdfd")
        td = self.solver == "fdtd"
        if self.memory_budget_mib is not None:
            from .policy import validate_budget

            validate_budget(self.engine, self.memory_budget_mib)
            _check(td, "memory_budget_mib is FDTD only")
        defaults = {
            "boundary": Boundary("cpml" if td else "pml", 12, 12),
            "backend": "mlx-cpu" if td else "scipy-cpu",
            "precision": "float32" if td else "complex128",
        }
        timing = {
            "courant": 0.95,
            "compiled": True,
            "eval_every": 32,
            "source_mode": "current",
            "engine": "standard",
        }
        if td:
            defaults.update(timing)
        else:
            for k in timing:
                _check(getattr(self, k) is None, f"{k} is FDTD only")
        for k, v in defaults.items():
            if getattr(self, k) is None:
                object.__setattr__(self, k, v)
        for k in ("sources", "monitors", "geometry", "background"):
            object.__setattr__(self, k, _copy(getattr(self, k)))
        b = self.boundary
        _check(
            isinstance(b, Boundary) and b.kind in (("pec", "cpml") if td else ("pml",)),
            "use pec/cpml for fdtd or pml for fdfd",
        )
        for n, p in ((g.nx, b.npml_x), (g.ny, b.npml_y)):
            _check(_integer(p) and 0 <= 2 * p < n - 2, "npml must leave interior cells")
        if td:
            _check(
                (b.kind == "pec") == (b.npml_x == b.npml_y == 0),
                "pec requires zero thickness, cpml requires absorbing cells",
            )
        _check(
            self.backend in (("mlx-cpu", "mlx-metal") if td else ("scipy-cpu",)),
            f"backend incompatible with {self.solver}",
        )
        _check(
            self.precision == defaults["precision"],
            f"precision must be {defaults['precision']}",
        )
        _check(
            self.polarization == "TMz" or td and self.polarization == "TEz",
            "polarization must be TMz or FDTD TEz",
        )
        shape = (g.nx, g.ny)
        mats = _materials(shape, self.background, self.geometry)
        object.__setattr__(self, "_materials", mats)
        args = (g.nx, g.ny, g.dx, g.dy)
        if td:
            _positive(self.courant, "courant")
            _check(
                self.courant**2 < mats["eps_r"].min() * mats["mu_r"].min(),
                "courant violates material CFL bound",
            )
            _check(
                isinstance(self.compiled, bool)
                and _integer(self.eval_every)
                and self.eval_every > 0,
                "compiled must be bool and eval_every positive integer",
            )
            _check(
                self.source_mode in ("current", "additive"),
                "source_mode must be current or additive",
            )
            _check(
                self.engine in ("standard", "auto")
                or (
                    self.engine in ("tiled", "pipeline", "reuse", "stream", "resident")
                    and self.polarization == "TMz"
                    and self.backend == "mlx-metal"
                    and self.compiled
                ),
                "engine must be standard, auto, tiled, pipeline, reuse, stream or resident (compiled TMz mlx-metal only)",
            )
            grid = YeeGrid2D(*args, self.courant, b.npml_x, b.npml_y)
            _validate_sampling(
                self.sources, self.monitors, grid, self.polarization == "TMz"
            )
        else:
            from .pngf.fdfd2d import FDFDGrid2D

            grid = FDFDGrid2D(*args, b.npml_x, b.npml_y)
            _check(not self.monitors, "FDFD does not accept monitors")
            _check(
                (mats["mu_r"] == 1).all() and (mats["sigma_e"] == 0).all(),
                "FDFD requires mu_r=1 and sigma_e=0",
            )
            _check(
                len(self.sources) == 1 and isinstance(self.sources[0], RHS),
                "FDFD requires one RHS",
            )
            rhs = np.asarray(self.sources[0].values)
            n = g.nx * g.ny
            _check(
                (
                    rhs.shape in (shape, (n,))
                    or rhs.ndim == 2
                    and rhs.shape[0] == n
                    and rhs.shape[1] > 0
                )
                and rhs.dtype.kind in "fiuc"
                and np.isfinite(rhs).all(),
                f"RHS must be finite {shape}, ({n},) or ({n},R)",
            )
        object.__setattr__(self, "_grid", grid)

    def run(
        self, *, n_steps=None, snapshot_every=None, frequency=None
    ) -> "SimulationResult":
        from .result import from_fdfd, from_fdtd

        td = self.solver == "fdtd"
        config = {
            k: getattr(self, k)
            for k in (
                "solver",
                "polarization",
                "backend",
                "precision",
                "courant",
                "compiled",
                "eval_every",
                "source_mode",
                "engine",
                "memory_budget_mib",
            )
        }
        config.update(
            grid=vars(self.grid),
            boundary=vars(self.boundary),
            sources=tuple(map(_record, self.sources)),
            monitors=tuple(map(_record, self.monitors)),
            n_steps=n_steps,
            snapshot_every=snapshot_every,
            frequency=frequency,
            dt=self._grid.dt if td else None,
        )
        kwargs = {"config": _freeze(config), "materials": self._materials}
        if not td:
            _check(
                n_steps is None and snapshot_every is None,
                "n_steps and snapshot_every are FDTD only",
            )
            _positive(frequency, "frequency")
            from .pngf.fdfd2d import solve_tmz_fdfd

            try:
                raw = solve_tmz_fdfd(
                    self._grid,
                    frequency,
                    self._materials["eps_r"],
                    self.sources[0].values,
                )
            except RuntimeError as exc:
                raise RuntimeError("FDFD factorization failed") from exc
            return from_fdfd(raw, **kwargs)
        _check(frequency is None, "frequency is FDFD only")
        _check(_integer(n_steps) and n_steps > 0, "n_steps must be a positive integer")
        _check(
            snapshot_every is None or _integer(snapshot_every) and snapshot_every > 0,
            "snapshot_every must be a positive integer",
        )
        from .policy import select_engine

        engine = select_engine(
            self.engine, self.backend == "mlx-metal", self.compiled, self.polarization,
            n_steps, self.sources, bool(self.monitors or snapshot_every), self._grid,
            self.memory_budget_mib,
        )
        if self.engine == "auto":
            kwargs["config"] = _freeze(dict(config, resolved_engine=engine))
        return from_fdtd(self._advance(n_steps, snapshot_every, engine), **kwargs)

    def _advance(self, n_steps, stride, engine):
        import mlx.core as mx

        from .fdtd import FDTD2D

        metal = self.backend == "mlx-metal"
        if metal and not mx.metal.is_available():
            raise RuntimeError("Metal unavailable")
        previous = mx.default_device()
        target = mx.gpu if metal else mx.cpu
        try:
            mx.set_default_device(target)
            if mx.default_device() != target:
                raise RuntimeError(f"Cannot select {self.backend}")
            solver = FDTD2D(
                self._grid,
                **self._materials,
                polarization=self.polarization,
                compiled=self.compiled,
                eval_every=self.eval_every,
                source_mode=self.source_mode,
            )
            probes = [m for m in self.monitors if isinstance(m, PointProbe2D)]
            dfts = [m for m in self.monitors if isinstance(m, LineDFTMonitor2D)]
            return solver.run(
                n_steps, list(self.sources), probes, dfts, stride, engine=engine
            )
        finally:
            mx.set_default_device(previous)
