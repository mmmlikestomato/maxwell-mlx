from types import SimpleNamespace

import numpy as np
import pytest

from maxwell_mlx import analysis as a


@pytest.mark.parametrize("tm", [True, False])
def test_centering(tm):
    # Affine functions: averages must reproduce half positions and half time.
    ones = np.ones((4, 3))
    x, y = np.indices(ones.shape)
    cx, cy = np.indices((3, 2)) + 0.5
    r = SimpleNamespace(
        time=[0, 1],
        materials={"eps_r": ones * 2, "mu_r": ones},
        snapshot_steps=np.array([0]),
        snapshots=[x + y],
    )
    if tm:
        r.fields = {"Ez": x + y + 2, "Hx": x[:, :-1], "Hy": y[:-1]}
        z = cx + cy + 1
        expected = z**2 + 0.5 * (cx**2 + cy**2)
        flow = (-z * cy, z * cx)
        prev = None
    else:
        prev = {"Ex": y[:-1], "Ey": x[:, :-1]}
        r.fields = {"Hz": ones[:-1, :-1], "Ex": prev["Ex"] + 2, "Ey": prev["Ey"] + 2}
        expected = (cy + 1) ** 2 + (cx + 1) ** 2 + 0.5
        flow = (cx + 1, -cy - 1)
    np.testing.assert_allclose(a.energy(r, previous_e=prev), expected)
    np.testing.assert_allclose(a.power_flow(r, previous_e=prev), flow)
    r.snapshot_steps = []
    with pytest.raises(ValueError):
        a.energy(r)


@pytest.mark.parametrize("window", ["hann", "boxcar"])
@pytest.mark.parametrize("n", [63, 64])
def test_tones(window, n):
    t = np.arange(n)
    signal = 2 + 3 * np.cos(2 * np.pi * 6 * t / n + 0.4)
    if n % 2 == 0:
        signal += 4 * (-1.0) ** t
    m = SimpleNamespace(kind="probe", values=signal)
    f, b = a.spectrum(
        SimpleNamespace(monitors={"m": m}, time=t, config={"dt": 0.25}),
        "m",
        window=window,
    )
    np.testing.assert_allclose(
        [f[6], b[0], b[6]], [24 / n, 2, 3 * np.exp(0.4j)], atol=1e-12
    )
    if n % 2 == 0:
        assert abs(b[-1] - 4) < 1e-12


def test_power():
    np.testing.assert_allclose(a.phasor_flow([0, 0, 2j], [0, -3j, 0]), [3, 0, 0])
    np.testing.assert_allclose(a.reflection_transmission(10, 3, 7), [0.3, 0.7])
    assert a.decibels(0.01, kind="power") == a.decibels(0.1j, kind="amplitude") == -20
    with pytest.raises(ValueError):
        a.reflection_transmission(0, 1, 1)


def test_line():
    f = np.linspace(5, 15, 101)
    np.testing.assert_allclose(a.resonance(f, 1 / (1 + (f - 10) ** 2)), [10, 5])
    assert abs(a.sensitivity(np.sin, 0.5, 1e-5) - np.cos(0.5)) < 1e-9
    with pytest.raises(ValueError):
        a.resonance(f, f)
