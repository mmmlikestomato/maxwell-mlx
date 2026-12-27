import runpy
from pathlib import Path

import numpy as np


def test_demux_reference_and_ports():
    d = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples/demux/run.py")
    )
    for w in d["L"]:
        n, u = d["mode"](0.04, w)
        assert 1 < n < np.sqrt(8)
        np.testing.assert_allclose(u @ u, 1.0, atol=1e-12)
    grid, eps, ds, _, ports = d["setup"]()
    assert eps[ds].shape == (150, 150)
    assert grid.nx == 512 and grid.ny == 384
    assert np.all(eps[345, ports] == 8)


def test_projection_and_window_diagnostics():
    import json

    root = Path(__file__).resolve().parents[1]
    d = runpy.run_path(str(root / "examples/demux/diagnose.py"))
    data = root / "docs/devlog/23_data"
    after = np.load(data / "inputs.npz")["post"]
    np.testing.assert_array_equal(d["project"](after, np.inf), d["mask"])
    assert np.all((d["project"](after, 16) >= 0) & (d["project"](after, 16) <= 1))
    assert d["score"](np.eye(4)) == 1
    windows = json.loads((data / "extended.json").read_text())
    assert max(r["change"] for r in windows.values()) < 0.005
    matched = np.array(json.loads((data / "discrete.json").read_text()))
    old = np.loadtxt(root / "docs/devlog/22_data/frequency.csv", delimiter=",")
    t = np.array(windows["64000"]["T"])
    assert abs(t - matched).max() < abs(t - old).max()
