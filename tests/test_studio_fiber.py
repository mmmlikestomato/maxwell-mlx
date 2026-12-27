import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from maxwell_mlx.core import ContinuousWave, YeeGrid2D
from maxwell_mlx.fdtd import FDTD2D
from maxwell_mlx.studio.model import frames, material, mode_source, validate


@pytest.mark.parametrize("name", ["layered", "weak"])
def test_fiber(name):
    d = json.loads(
        (
            Path(__file__).parents[1] / "docs/devlog/fiber01_data" / (name + ".mxsim")
        ).read_text()
    )
    validate(d)
    e = material(d)
    np.testing.assert_array_equal(e, e[:, ::-1])
    assert np.all(e == e[0]) and e[d["sx"], d["sy"]] == e.max()
    with pytest.raises(ValueError):
        validate(d | {"sx": d["monitors"][2]})
    with pytest.raises(ValueError):
        mode_source(d, np.ones_like(e), ContinuousWave(1 / d["wavelength"]))
    src = mode_source(d, e, ContinuousWave(1 / d["wavelength"]))
    assert e.min() < src.n_eff**2 < e.max()
    if mx.default_device() == mx.gpu:
        g = YeeGrid2D(d["nx"], d["ny"], d["dx"], npml_x=d["pml"], npml_y=d["pml"])
        n = 203
        ref = FDTD2D(g, eps_r=e).run(n, sources=[src]).final_fields["Ez"]
        last = list(frames(d | {"steps": n, "stride": 99}))[-1][1]
        assert np.linalg.norm(last - ref) / np.linalg.norm(ref) < 1e-4


def test_templates():
    from maxwell_mlx.studio.model import fiber_template

    for name in ("layered", "weak"):
        d = fiber_template(name)
        original = json.loads(
            (
                Path(__file__).parents[1]
                / "docs/devlog/fiber01_data"
                / (name + ".mxsim")
            ).read_text()
        )
        assert d == original
        d["objects"].clear()
        assert fiber_template(name) == original
    with pytest.raises(ValueError):
        fiber_template("../weak")
