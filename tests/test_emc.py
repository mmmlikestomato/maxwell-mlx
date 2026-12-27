"""Analytic, numerical and archived checks for the 2-D EMC experiments."""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/devlog/emc_data"


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    import emc
    import emc_inverse

    return emc, emc_inverse


def test_green_derivative(study):
    _, g = study
    f = 0.25

    def ez(h):
        return g.kernel(g.X, h, f, g.TRUE)[0]

    h = 1e-5
    derivative = (ez(0.8 + h) - ez(0.8 - h)) / (2 * h)
    np.testing.assert_allclose(
        1j * derivative / (2 * np.pi * f),
        g.kernel(g.X, 0.8, f, g.TRUE)[1],
        atol=1e-9,
        rtol=0,
    )


def test_openings_and_closed_shield(study):
    e, _ = study
    for p in (20, 40, 80):
        for d in e.CAND:
            holes = ~e.geometry(p, d)[3 * p : 5 * p + 1, 4 * p + round(0.7 * p)]
            assert holes.sum() + d[0] == round(0.8 * p)
            assert np.count_nonzero(np.diff(holes)) == 2 * d[0]
    field = e.solve(10, 0.25, (0, 0))
    assert abs(field[40, 40]) > 0.01
    assert e.probes(field, 10) < 1e-12


def test_held_out_and_sparse(study):
    _, g = study
    for f in g.FREQ:
        with np.load(DATA / f"scan-{f}.npz") as d:
            a, b, c = [g.kernel(g.X, h, f, g.S)[1] for h in d["heights"]]
            train = np.vstack((a, b))
            source = d["scans"][:2].ravel()
            predicted = c @ g.invert(train, source, "complex")
            assert g.error(predicted, d["scans"][2]) < 0.05
            _, ids = g.omp(train, source, 3)
            assert abs(np.sort(g.S[ids]) - g.TRUE).max() <= 0.2


def test_shield_selection(study):
    e, _ = study
    rows = json.loads((DATA / "shield.json").read_text())
    best = max(
        e.CAND,
        key=lambda d: min(
            v for p, _, design, v in rows if p == 20 and tuple(design) == d
        ),
    )
    for f in e.FREQ:
        a, b = [(tuple(d), v) for p, w, d, v in rows if p == 40 and w == f]
        assert a[0] == e.CAND[0] and b[0] == best and b[1] - a[1] >= 10
    assert json.loads((DATA / "metrics.json").read_text())["td_error"] < 0.02
