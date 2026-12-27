import runpy
from pathlib import Path

import numpy as np

b = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/beam.py"))


def test_currents_and_null():
    rows = b["drives"]()
    np.testing.assert_allclose(np.sum(abs(rows) ** 2, axis=1), 8)
    assert abs(np.vdot(b["steering"](-12), rows[-1])) < 1e-10
    assert abs(np.vdot(b["steering"](20), rows[-1])) > 7


def test_beam_shaping():
    p = b["patterns"](b["simulate"](16), b["drives"]())
    assert b["array"]["metrics"](p[1])["sidelobe_db"] < -22
    assert p[2, np.argmin(abs(b["angles"] + 12))] < 1e-4
