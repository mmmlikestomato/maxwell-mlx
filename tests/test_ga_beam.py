import runpy
from pathlib import Path

import numpy as np

g = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/ga_beam.py"))


def test_model_and_genetics():
    h = g["evolve"](steps=12)
    assert np.all(np.diff(h[:, 0]) <= 0)
    y, w = g["decode"](h[:, 1:])
    assert np.min(np.diff(y, axis=1)) >= 0.375
    np.testing.assert_allclose(y[:, 7] - y[:, 0], 3.5)
    np.testing.assert_allclose(np.sum(abs(w) ** 2, axis=1), 8)
    np.testing.assert_allclose(w[0], g["base"], atol=1e-14)
    p = g["response"](g["initial"], g["basis"](g["theta"]))[0]
    ref = g["a"]["power"](
        np.exp(2j * np.pi * np.outer(np.sin(np.deg2rad(g["theta"])), y[0]))
        @ w[0]
        * np.sin(np.pi / 2 * np.cos(np.deg2rad(g["theta"])))
    )
    np.testing.assert_allclose(p, ref, atol=1e-12)


def test_layout():
    h = g["evolve"](True, offset=np.array([0, -1, 0]))
    _, m = g["check"](h[-1, 1:], 16)
    assert m["worst_db"] < -40
    assert (
        abs(m["peak_deg"] - 20) <= 1 and m["sidelobe_db"] <= -25 and m["hpbw_deg"] <= 18
    )
