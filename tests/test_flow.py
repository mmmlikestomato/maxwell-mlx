import json
from pathlib import Path

import numpy as np
import pytest

from maxwell_mlx.studio.flow import analyze, balance, edge_fields


@pytest.mark.parametrize("qx,qy", [(0.3, 0.0), (-0.3, 0.0), (0.24, 0.18), (0.0, -0.32)])
def test_plane_wave(qx, qy):
    x, y = np.ogrid[:21, :24]
    wave = np.exp(-1j * (qx * x + qy * y))
    omega = 3.1
    dx = 0.05
    _, _, sx, sy = edge_fields(wave, omega, dx)
    np.testing.assert_allclose(sx, np.sin(qx) / (2 * omega * dx), atol=1e-14)
    np.testing.assert_allclose(sy, np.sin(qy) / (2 * omega * dx), atol=1e-14)
    assert abs(balance(sx, sy, dx, 4, 16, 2)["closure"]) < 1e-13


def test_evanescent_tail():
    x, y = np.ogrid[:20, :30]
    wave = np.exp(-0.4j * x - 0.1 * y)
    _, _, sx, sy = edge_fields(wave, 2.0, 0.1)
    assert np.all(sx > 0)
    assert abs(sy).max() < 1e-14


@pytest.mark.parametrize("straight", [True, False])
def test_control_volume(straight):
    d = json.loads(
        (
            Path(__file__).parents[1] / "docs/devlog/gui45_data/original.mxsim"
        ).read_text()
    )
    t, f = analyze(d, straight)
    assert abs(t["closure"]) < 1e-9
    assert np.all(f["energy"] >= 0)
    assert f["Sx"].shape == f["energy"].shape == (len(f["x"]), len(f["y"]))
    assert t["side"] == pytest.approx(d["dx"] * (f["top"] + f["bottom"]).sum())
    assert t["T"] + t["R"] + t["side"] + t["end_residual"] + t["other_out"] - t[
        "other_in"
    ] == pytest.approx(1, abs=1e-9)
    if straight:
        assert abs(t["side"]) < 1e-4 and abs(t["T"] - 1) < 1e-4
    else:
        assert 0.4 < t["side"] < 0.45
        assert t["end_residual"] > 0.4
