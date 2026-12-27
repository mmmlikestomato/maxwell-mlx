import json
from pathlib import Path

import numpy as np
import pytest

from maxwell_mlx.core import ContinuousWave
from maxwell_mlx.studio.model import material, mode_source, validate
from maxwell_mlx.studio.photonics import (
    auto_grid,
    matrix,
    mode,
    resample,
    sbend,
    variant,
)


def bend():
    path = Path(__file__).parents[1] / "docs/devlog/gui35_data/bend.mxsim"
    return json.loads(path.read_text()) | {"monitors": [245, 140, 56, 264]}


def test_remesh():
    d = bend()
    q = resample(d, 0.02)
    assert (q["nx"], q["ny"], q["sx"], q["pml"], q["steps"]) == (641, 401, 72, 48, 3000)
    assert q["monitors"] == [490, 280, 112, 528]
    assert auto_grid(d, 20)["dx"] == 0.039
    with pytest.raises(ValueError):
        resample(d, 0.001)
    with pytest.raises(ValueError):
        resample(d | {"objects": [{}]}, 0.02)


def test_bend():
    d = bend()
    e = material(d)
    q = sbend(d, 45)
    b = material(q)
    np.testing.assert_array_equal(e[:58], b[:58])
    np.testing.assert_array_equal(e[264:], b[264:])
    np.testing.assert_array_equal(e, material(sbend(d, 90)))
    assert not np.array_equal(e, b)
    with pytest.raises(ValueError):
        variant(d, "no_such_parameter", 1)
    with pytest.raises(ValueError):
        matrix(d | {"monitors": [245, 140, 140, 264]}, 1.55)
    with pytest.raises(ValueError):
        validate(d | {"order": -1})


@pytest.mark.parametrize("m", [0, 1])
def test_two_port_phase(m):
    d = variant(bend(), "width", 1.12)
    d["order"] = m
    e = material(d)
    n, u = mode(e, d, d["sx"], 1.55, m)
    src = mode_source(d, e, ContinuousWave(1 / 1.55))
    assert src.n_eff == pytest.approx(n)
    assert np.dot(u, u) == pytest.approx(1)
    assert np.sum(np.diff(np.signbit(u))) == m
    z = matrix(d, 1.55, m, straight=True)
    phase = 2 * np.arcsin(np.pi * n * d["dx"] / 1.55) * (264 - 56)
    target = np.exp(-1j * phase)
    assert np.max(abs(z - np.array([[0, target], [target, 0]]))) < 0.002
    assert np.max(abs(z.conj().T @ z - np.eye(2))) < 0.002


def test_cutoff():
    d = bend()
    with pytest.raises(ValueError):
        mode(material(d), d, 56, 1.55, 5)


def test_fixed_reference_planes():
    d = bend()
    anchors = (2.24, 10.56)
    original = matrix(d, 1.55, straight=True, reference_um=anchors)
    shifted = d | {"monitors": [245, 140, 57, 263]}
    corrected = matrix(shifted, 1.55, straight=True, reference_um=anchors)
    np.testing.assert_allclose(corrected, original, atol=2e-5)
    with pytest.raises(ValueError, match="Reference planes"):
        matrix(d, 1.55, reference_um=(6, 10.56))
