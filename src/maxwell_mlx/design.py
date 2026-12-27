"""Bounded inverse design. Callbacks own the physical solve and any VJP."""

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Goal:
    """Minimize a metric, or maximize it by reversing its sign."""

    name: str
    maximize: bool = False
    scale: float = 1.0
    weight: float = 1.0

    def __post_init__(self):
        if not self.name or not all(
            np.isfinite(v) and v > 0 for v in (self.scale, self.weight)
        ):
            raise ValueError("named goal requires positive scale and weight")


@dataclass(frozen=True)
class Limit:
    """Inclusive upper or lower bound in raw metric units."""

    name: str
    bound: float
    lower: bool = False
    scale: float = 1.0

    def __post_init__(self):
        if (
            not self.name
            or not np.isfinite(self.bound)
            or not np.isfinite(self.scale)
            or self.scale <= 0
        ):
            raise ValueError("invalid limit")


class Problem:
    """One shaped real variable with box bounds or a binary domain."""

    def __init__(
        self,
        name,
        initial,
        measure: Callable,
        goals,
        *,
        bounds=(0, 1),
        binary=False,
        limits=(),
        gradient=None,
    ):
        self.name = name
        self.binary = binary
        self.goals = tuple(goals)
        self.limits = tuple(limits)
        self.measure = measure
        self.gradient = gradient
        if (
            not name
            or not callable(measure)
            or not self.goals
            or (gradient is not None and (binary or not callable(gradient)))
        ):
            raise ValueError("invalid problem or gradient")
        self.shape = np.shape(initial)
        self.low, self.high = (
            np.broadcast_to(np.array(b, float), self.shape) for b in bounds
        )
        if (
            not self.shape
            or not np.all(np.isfinite(self.high - self.low))
            or np.any(self.low >= self.high)
            or binary
            and (np.any(self.low != 0) or np.any(self.high != 1))
        ):
            raise ValueError("invalid bounds")
        self.initial = self.validate(initial)
        self.initial.setflags(write=False)

    def validate(self, x):
        if np.iscomplexobj(x):
            raise ValueError("real variables required")
        x = np.array(x, dtype=float, copy=True)
        if (
            x.shape != self.shape
            or not x.size
            or not np.all((self.low <= x) & (x <= self.high))
            or self.binary
            and not np.isin(x, [0, 1]).all()
        ):
            raise ValueError("invalid design shape, bounds or binary value")
        return x

    def evaluate(self, x):
        x = self.validate(x)
        raw = {k: float(v) for k, v in self.measure(x.copy()).items()}
        if not np.isfinite(list(raw.values())).all() or any(
            g.name not in raw for g in (*self.goals, *self.limits)
        ):
            raise ValueError("missing or nonfinite metric")
        values = [raw[g.name] * (-1 if g.maximize else 1) / g.scale for g in self.goals]
        excess = [
            max(0, (raw[g.name] - g.bound) * (-1 if g.lower else 1) / g.scale)
            for g in self.limits
        ]
        loss = sum(g.weight * v for g, v in zip(self.goals, values))
        if not np.isfinite([loss, *excess]).all():
            raise ValueError("nonfinite cost")
        return {
            "x": x.tolist(),
            "metrics": raw,
            "values": values,
            "violations": excess,
            "loss": loss,
        }


def rank(row):
    return sum(row["violations"]), row["loss"]


def tiles(x, size):
    """Expand binary blocks to a cell mask."""
    if (
        not isinstance(size, int)
        or size < 1
        or np.ndim(x) != 2
        or not np.isin(x, [0, 1]).all()
    ):
        raise ValueError("expected binary 2D tiles and positive block size")
    return np.repeat(np.repeat(x, size, axis=0), size, axis=1).astype(bool)


def optimize(
    problem, method, budget, *, seed=30, step=0.1, resume=None, checkpoint=None
):
    """Return chronological evaluations. Budget includes any resumed history."""
    p = problem
    if (
        method not in ("ga", "dbs", "gd")
        or not isinstance(budget, int)
        or budget < 1
        or not 0 < step <= 1
    ):
        raise ValueError("invalid method, budget or step")
    if method == "gd" and (p.gradient is None or p.limits):
        raise ValueError("gd needs explicit loss gradient and box constraints only")
    if method == "dbs" and not p.binary:
        raise ValueError("dbs needs binary variables")
    config = [
        1,
        p.name,
        p.initial.tolist(),
        p.low.tolist(),
        p.high.tolist(),
        p.binary,
        [asdict(g) for g in p.goals],
        [asdict(g) for g in p.limits],
        method,
        seed,
        step,
    ]
    rng = np.random.default_rng(seed)
    history = []
    if resume:
        state = json.loads(Path(resume).read_text())
        if config != state["config"] or len(state["history"]) > budget:
            raise ValueError("incompatible checkpoint or budget")
        history = state["history"]
        rng.bit_generator.state = state["rng"]
    elite = sorted(history, key=rank)[:8]
    for i in range(len(history), budget):
        if not i:
            x = p.initial
        elif method == "dbs":
            x = np.array(elite[0]["x"])
            j = (i - 1) % x.size
            x.flat[j] = 1 - x.flat[j]
        elif method == "gd":
            x = np.array(history[-1]["x"])
            grad = np.asarray(p.gradient(x.copy()))
            if (
                grad.shape != x.shape
                or not np.isrealobj(grad)
                or not np.isfinite(grad).all()
            ):
                raise ValueError("invalid gradient")
            x = np.clip(x - step * grad, p.low, p.high)
        else:
            a, b = [np.array(elite[j]["x"]) for j in rng.integers(len(elite), size=2)]
            x = np.where(rng.random(p.shape) < 0.5, a, b)
            if p.binary:
                x = np.where(rng.random(p.shape) < 1 / x.size, 1 - x, x)
            else:
                x = np.clip(
                    x + rng.normal(size=p.shape) * step * (p.high - p.low),
                    p.low,
                    p.high,
                )
        row = p.evaluate(x)
        history.append(row)
        elite = sorted([*elite, row], key=rank)[:8]
    if checkpoint:
        with Path(checkpoint).open("x") as f:
            json.dump(
                {"config": config, "history": history, "rng": rng.bit_generator.state},
                f,
                allow_nan=False,
            )
    return history


def pareto(history):
    """First feasible occurrence per nondominated normalized objective vector."""
    front = []
    for row in history:
        v = np.asarray(row["values"])
        if any(row["violations"]) or any(np.all(r["values"] <= v) for r in front):
            continue
        front = [r for r in front if not np.all(v <= r["values"])]
        front.append(row)
    return front


def fabrication(mask, minimum):
    """One-cell cross perturbations and axis-aligned short runs (including edges)."""
    from scipy.ndimage import binary_dilation, binary_erosion

    x = tiles(mask, 1)
    if not isinstance(minimum, int) or minimum < 1:
        raise ValueError("minimum must be a positive cell count")
    flags = {}
    for label, phase in (("solid", x), ("gap", ~x)):
        bad = np.zeros_like(x)
        for axis in (0, 1):
            for line, dest in zip(
                np.moveaxis(phase, axis, 0), np.moveaxis(bad, axis, 0)
            ):
                for lo, hi in np.flatnonzero(
                    np.diff(np.r_[False, line, False])
                ).reshape(-1, 2):
                    if hi - lo < minimum:
                        dest[lo:hi] = True
        flags[label] = bad
    return {
        "nominal": x,
        "eroded": binary_erosion(x),
        "dilated": binary_dilation(x),
    }, flags


def conditions(states, frequencies, solve, *, holdout=()):
    """Call solve(state, frequencies) once per state. Preserve frequency × port matrices."""
    f = np.array(frequencies, float)
    if (
        not states
        or f.ndim != 1
        or not len(f)
        or not np.all(np.isfinite(f) & (f > 0))
        or len(np.unique(f)) != len(f)
    ):
        raise ValueError("invalid states or frequencies")
    split = np.isin(f, list(holdout))
    if split.all() or not np.isin(list(holdout), f).all():
        raise ValueError("invalid holdout")
    tables = np.stack([solve(state, f.copy()) for state in states.values()])
    if (
        tables.ndim != 3
        or tables.shape[1] != len(f)
        or not tables.shape[2]
        or not np.isfinite(tables).all()
    ):
        raise ValueError("expected finite state × frequency × port data")
    return {"states": list(states), "frequency": f, "holdout": split, "values": tables}


def smooth_mask(distance, width):
    """MLX occupancy of a signed distance field, negative inside, in matching units."""
    import mlx.core as mx

    if not np.isfinite(width) or width <= 0:
        raise ValueError("positive transition width required")
    return 0.5 * (1 - mx.tanh(distance / width))
