from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "examples/demux")
    )
    import calibrate
    import phase_check

    return calibrate, phase_check


def test_frozen_layout_on_both_grids(study):
    c, _ = study
    x, delays = c.frozen()
    assert delays == (7.96, 7.677)
    for delay in delays:
        for dx in (0.04, 0.02):
            eps, y = c.layout(x, delay, -0.04, dx)
            assert eps.shape == (round(52.48 / dx), len(y))
            np.testing.assert_allclose(eps, eps[::-1], atol=1e-10, rtol=0)
            np.testing.assert_allclose((eps[0] - 1).sum() * dx / 7, 0.256, atol=1e-12)


def test_symmetry_solve_complex_reference(study):
    c, _ = study
    from network import guide, mode, scattering

    y = (np.arange(112) - 55.5) * 0.04
    eps = guide(y[None, :], np.full((240, 1), 0.24))
    eps[100:140] = guide(y, 0.32)
    q, u = mode(y, 0.24, 1.55)
    ports = [(s, q, u) for s in (0, 1)]
    direct = scattering(eps, ports, 1.55)
    r, t = c.symmetric(eps, [(q, u)], 1.55, 0.04)
    np.testing.assert_allclose([r.item(), t.item()], direct[:, 0], rtol=0, atol=1e-8)
    _, _, field = c.symmetric(eps, [(q, u)], 1.55, 0.04, return_field=True)
    projected = field[[66, -67]] @ u * np.sqrt(np.sin(q))
    np.testing.assert_allclose(projected, direct[:, 0] + [1, 0], rtol=0, atol=1e-8)
    eps[1, 2] = 3.0
    with pytest.raises(ValueError, match="mirror"):
        c.symmetric(eps, [(q, u)], 1.55, 0.04)


def test_straight_arm_origin(study):
    c, _ = study
    r, t, ref, ideal = c.arm(0.208, 0, 0, 1.5, 0.04)
    np.testing.assert_allclose([r, t / ref, ideal], [0, 1, 1], atol=1e-8, rtol=0)


def test_phase_wrap_and_holdout_isolation(study):
    _, p = study
    z = 0.8 * np.exp(1j * np.array([3.10, 3.14, -3.14, 0.11, 0.1, 0.09]))
    corrected = np.angle(z / p.factors(z))
    assert abs(corrected[2]) < 0.004
    before = p.factors(z)
    z[p.HELD] = np.nan
    np.testing.assert_array_equal(p.factors(z), before)
    z[1] = 0
    with pytest.raises(ValueError):
        p.factors(z)


def test_reconnected_ideal_splitter(study):
    _, p = study
    m = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    zero = np.zeros_like(m)
    split = np.block([[zero, m], [m, zero]])
    for r in (1, 1j, -1, 0.6 + 0.2j):
        pred = p.network_power(split, 0.41, 0.02, r)
        np.testing.assert_allclose(
            pred, np.abs([1 - r, 1 + r]) ** 2 / 4, atol=1e-12, rtol=0
        )


def test_separate_targets(study):
    _, p = study
    power = np.zeros((3, 6, 2))
    power[:, :3, 0] = 0.97
    power[:, 3:, 1] = 0.94
    power[2, 0, 1] = 0.01
    report = p.performance(power)
    assert report["center"]["passed"]
    assert report["center"]["minimum"] == 0.94
    assert not report["holdout"]["passed"]


def test_straight_references(study):
    import refinement as g

    width, w = 0.208, 1.5
    k = 2 * np.pi / w
    beta = g.slab_beta(width, w)
    transverse = np.sqrt(8 * k**2 - beta**2)
    np.testing.assert_allclose(
        transverse * np.tan(transverse * width / 2),
        np.sqrt(beta**2 - k**2),
        atol=1e-10,
        rtol=0,
    )
    _, r, t, ref = g.straight(width, w, 0.04)
    assert max(abs(r), abs(t - ref)) < 1e-8


def test_component_check(study):
    import refinement as g

    s = np.array([[0, 0], [0, 0], [1, 1j], [1j, 1]], complex) / np.sqrt(2)
    a = {
        "arm": g.pairs(np.array([0, -np.exp(0.003j), 1, 1])),
        "split": g.pairs(s),
        "beta": 9.0,
        "straight_error": 0.0,
    }
    b = {**a, "arm": g.pairs(np.array([0, -np.exp(-0.003j), 1, 1]))}
    result = g.compare(a, b, 7.96)
    assert result["arm_rad"] == pytest.approx(0.006)
    assert result["stable"]
    assert not g.compare(a, {**b, "beta": 9.002}, 7.96)["stable"]
    s[2, 0] *= 1.01
    assert not g.compare(a, {**b, "split": g.pairs(s)}, 7.96)["stable"]


def test_single_pass_phase_bounds(study):
    import refinement as g

    t = np.array([[0.8, 0.6j], [0.6j, 0.8]])
    s = np.block([[t * 0, t], [t, t * 0]])
    lo, hi = g.phase_limits(s, 0.95j)
    observed = abs(t @ (t[:, 0, None] * np.array([[1, 1], [0.95, -0.95]]))) ** 2
    np.testing.assert_allclose(lo, observed.min(axis=1), atol=1e-14)
    np.testing.assert_allclose(hi, observed.max(axis=1), atol=1e-14)
