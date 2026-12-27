import json

import numpy as np
import pytest

from maxwell_mlx.studio.cad import BASE, number, parameters
from maxwell_mlx.studio.diagnostics import reason
from maxwell_mlx.studio.model import empty_reference, material, mesh, project, validate


def doc(*rows):
    return project() | {
        "version": 2,
        "objects": [],
        "cad": {"params": "a=400nm; b=2*a", "rows": [BASE | r for r in rows]},
    }


def test_units():
    env = parameters("a=40 nm; b=2*a; core=1.46")
    assert number("b+0.001mm+2µm", env) == pytest.approx(3.08)
    for s in ("2**3", "open('x')", "1/0", "a.x", "1e999", "undefined", "[1]"):
        with pytest.raises(ValueError):
            number(s, env)


def test_physical():
    d = doc({"Width": "b", "Height": "a", "Angle": "90", "Index": "2"})
    validate(json.loads(json.dumps(d)))
    for dx, n in [(0.04, 321), (0.02, 641)]:
        e = material(d | {"dx": dx, "nx": n, "ny": 1 + int(8 / dx)})
        x, y = np.where(e == 4)
        assert np.allclose(
            [x.min() * dx, x.max() * dx, y.min() * dx, y.max() * dx],
            [5.8, 6.2, 3.6, 4.4],
        )


def test_layers():
    d = doc(
        {"Width": "4", "Height": "2"},
        {"Kind": "Disk", "Width": "0.4", "Operation": "Cut"},
        {"Kind": "Region"},
        {"Show": "0", "Index": "3"},
    )
    e, m = mesh(d)
    assert e[150, 100] == 1 and e[160, 100] == pytest.approx(1.45**2)
    assert m[150, 100] and not m[5, 5]
    assert np.all(material(empty_reference(d)) == 1)
    assert reason(doc({"X": "1"}))


def test_intersect_array():
    d = doc(
        {"Width": "5"},
        dict(
            Kind="Disk",
            X="5",
            Width=".4",
            Count="2",
            **{"Step X": "2", "Operation": "Intersect"},
        ),
    )
    e = material(d)
    assert e[125, 100] > 1 and e[175, 100] > 1 and e[150, 100] == 1


def test_polygon_arc():
    e = material(doc({"Kind": "Arc", "Points": "90", "Height": ".2"}))
    assert e[175, 100] > 1 and e[150, 125] > 1 and e[125, 100] == 1 and e[150, 100] == 1
    e = material(doc({"Kind": "Polygon", "Points": "-1,-1;1,-1;0,1"}))
    assert e[150, 100] > 1 and e[170, 120] == 1 and e[150, 125] > 1


@pytest.mark.parametrize(
    "r",
    [
        {"X": "-10"},
        {"Count": "500"},
        {"Index": "0"},
        {"Kind": "Polygon"},
        {"Lock": "A"},
        {"Height": "0"},
    ],
)
def test_bad(r):
    with pytest.raises(ValueError):
        validate(doc(r))
