import runpy
from pathlib import Path

import numpy as np
import pytest

from maxwell_mlx.demux import occupancy, optimize, rank, residuals, stable, strips

ROOT = Path(__file__).resolve().parents[1]
COUPLER = runpy.run_path(str(ROOT / "examples/demux/coupler.py"))


def test_stopping_decisions():
    rows = [
        {"steps": n, "power": [0.1 + n * 0.001], "ranking": [1, 0], "accepted": [False]}
        for n in (1, 2, 3)
    ]
    assert not stable(rows[:2])
    assert stable(rows)
    for k, v in (
        ("accepted", [True]),
        ("ranking", [0, 1]),
        ("power", [0.09]),
        ("power", [np.nan]),
        ("steps", 2),
    ):
        assert not stable([*rows[:2], {**rows[2], k: v}])


@pytest.mark.parametrize("method", ["minimax", "augmented"])
@pytest.mark.parametrize("constrained", [True, False])
def test_epigraph(method, constrained):
    def measure(x):
        return [[x[0], x[0] if constrained else 0], [1 - x[0], 0]]

    h = optimize(measure, [0.16], [(0, 1)], method, limit=0.3)
    best = min(h, key=rank)
    assert best["violation"] <= 0
    assert abs(best["minimum"] - (0.3 if constrained else 0.5)) < 0.002
    assert len(h) <= 96


@pytest.mark.parametrize("method", ["minimax", "augmented", "random"])
def test_budget(method):
    calls = []

    def measure(x):
        calls.append(x.copy())
        return [[x[0], 1 - x[0]]]

    assert len(optimize(measure, [0.4], [(0, 1)], method, budget=2)) == len(calls) == 2
    with pytest.raises(ValueError):
        residuals([[1, np.nan]])


def test_minimum_and_shape_derivative():
    dx = 0.02
    y = (np.arange(100) - 49.5) * dx
    with pytest.raises(ValueError):
        strips(y, 0.19, 0.2, -0.04)
    with pytest.raises(ValueError):
        strips(y, 0.2, 0.19, 0.04)
    for b in COUPLER["BIAS"]:
        w, g = 0.241, 0.253
        a, dw, dg = occupancy(y, w, g, b, dx)
        assert abs(a.sum() * dx - 2 * (w + 2 * b)) < 1e-12
        for h in (1e-5, 1e-6):

            def move(t, w=w, g=g, b=b):
                return occupancy(y, w + t, g - 0.3 * t, b, dx)[0]

            np.testing.assert_allclose(
                (move(h) - move(-h)) / (2 * h), dw - 0.3 * dg, atol=1e-5, rtol=0
            )


def test_tree_and_supermodes():
    identity = np.eye(2)
    root = identity[[0, 1, 0, 1]]
    children = identity[[0, 0, 1, 1]]
    np.testing.assert_array_equal(
        COUPLER["cascade"](root, children, children), np.eye(4)
    )
    p = COUPLER["response"]([0.24, 0.24, 0], 0.04)
    np.testing.assert_array_equal(p[..., 0], 1.0)
    np.testing.assert_array_equal(p[..., 1], 0.0)
    q = COUPLER["response"]([0.24, 0.24, 12], 0.04)
    np.testing.assert_allclose(q.sum(-1), 1.0, atol=1e-12, rtol=0)


def test_level_set_plane_motion():
    from maxwell_mlx.demux import advance_level_set

    coords = np.arange(21) * 0.02
    phi = 0.6 * coords[:, None] - 0.8 * coords[None, :]
    for v in (-1.0, 1.0):
        moved = advance_level_set(phi, v, 0.02, 0.005)
        np.testing.assert_allclose(
            moved[1:-1, 1:-1], (phi - 0.005 * v)[1:-1, 1:-1], atol=1e-12, rtol=0
        )
    with pytest.raises(ValueError, match="CFL"):
        advance_level_set(phi, 1.0, 0.02, 0.011)


def test_taper_phase_quadrature():
    p = COUPLER["tapered"]([0.27744, 0.32, 7.3426], 0.02)
    assert p.shape == (3, 2, 2)
    np.testing.assert_allclose(p.sum(-1), 1.0, atol=1e-12, rtol=0)
    assert not np.allclose(
        p, COUPLER["routed"](COUPLER["response"]([0.27744, 0.32, 7.3426], 0.02), [0, 1])
    )


def test_window_report():
    from maxwell_mlx.demux import compare_windows

    rows = [
        {
            "steps": n,
            "power": np.zeros((3, 3, 2, 2)).tolist(),
            "ranking": [0, 1, 2],
            "accepted": [False, True],
            "stable": False,
        }
        for n in (2, 4, 8)
    ]
    rows[0]["accepted"] = [True, False]
    rows[0]["power"][2][1][1][0] = 0.1
    summary = compare_windows(rows)
    assert summary["reference"] == 8
    first = summary["windows"][0]
    assert first["false_accepts"] == first["false_rejects"] == 1
    assert first["target_error"] == 0 and first["leak_error"] == 0.1
