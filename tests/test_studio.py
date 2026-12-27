"""Studio project checks do not require Qt or a display."""

import json

import numpy as np
import pytest

from maxwell_mlx.studio.model import material, project, validate


def test_studio_materials():
    d = json.loads(json.dumps(project()))
    validate(d)
    e = material(d)
    assert e.shape == (321, 201)
    assert e[145, 100] == pytest.approx(1.8**2)
    assert e[163, 118] == 1
    d["objects"].append({"kind": "Box", "x": 145, "y": 100, "w": 2, "h": 4, "n": 2.5})
    validate(d)
    assert np.all(material(d)[144:147, 98:103] == 6.25)


@pytest.mark.parametrize(
    "patch",
    [
        {"courant": 1},
        {"wavelength": 0},
        {"pml": 63},
        {"pml": 1},
        {"stride": 0},
        {"steps": 50000},
        {"nx": True},
        {"version": 2},
    ],
)
def test_preflight(patch):
    with pytest.raises(ValueError):
        validate(project() | patch)
