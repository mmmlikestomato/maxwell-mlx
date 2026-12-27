import runpy
from pathlib import Path

import numpy as np

h = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/horn.py"))


def test_pec():
    for kind in h["TYPES"]:
        points, w, res = h["solve"](kind, 48)
        assert res < 1e-8
        p = h["pattern"](points, w)
        np.testing.assert_allclose(p, p[::-1], atol=1e-8)
        assert h["ANGLES"][p.argmax()] == 0
        assert h["compare"](kind)[0] < 0.03
