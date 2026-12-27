import runpy
from pathlib import Path

import numpy as np

s = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/shapes.py"))


def test_positions_and_beam():
    for name, p in s["layouts"]():
        assert p.shape == (8, 2)
        pairs = np.vstack((p, p[0])) if name == "Ring" else p
        np.testing.assert_allclose(
            np.linalg.norm(np.diff(pairs, axis=0), axis=1), s["L"] / 2
        )
        assert np.isclose(s["pattern"](p, 20), 1)
        if name == "Linear":
            assert np.isclose(s["pattern"](p, 160), 1)


def test_large_radius():
    angles = np.arange(-180, 180)
    x, y = (s["unit"](angles) * 10000 * s["L"]).T
    for _, p in s["layouts"]():
        mag = abs(s["field"](x, y, p))
        assert abs(mag / mag.max() - np.sqrt(s["pattern"](p, angles))).max() < 0.01
