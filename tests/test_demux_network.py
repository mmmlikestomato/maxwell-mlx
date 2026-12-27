import runpy
from pathlib import Path

import numpy as np

N = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "examples/demux/network.py")
)


def test_feedback_against_block_solve():
    rng = np.random.default_rng(63)
    a, b = [
        0.08 * (rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size)))
        for size in (4, 5)
    ]
    whole = np.zeros((9, 9), complex)
    whole[:4, :4] = a
    whole[4:, 4:] = b
    wires = np.zeros_like(whole)
    wires[[2, 3, 4, 5], [4, 5, 2, 3]] = 1
    ext = [0, 1, 6, 7, 8]
    expected = np.linalg.solve(np.eye(9) - whole @ wires, whole)[np.ix_(ext, ext)]
    np.testing.assert_allclose(N["join"](a, b, 2), expected, rtol=0, atol=1e-12)


def test_uniform_link_phase():
    a = N["link"](0.24, 0.24, 0.0, 1.5, True)
    y = (np.arange(112) - 55.5) * 0.04
    q, _ = N["mode"](y, 0.24, 1.5)
    np.testing.assert_allclose(
        a, np.array([[0, 1], [1, 0]]) * np.exp(-1j * 127 * q), atol=1e-8, rtol=0
    )


def test_tree_path_order():
    link = np.array([[0, 1], [1, 0]], complex)

    def split(t):
        m = np.array(
            [[np.sqrt(t), 1j * np.sqrt(1 - t)], [1j * np.sqrt(1 - t), np.sqrt(t)]]
        )
        zero = np.zeros_like(m)
        return np.block([[zero, m], [m, zero]])

    tree = N["tree"]([split(t) for t in (0.4, 0.2, 0.3)], [link, link])
    np.testing.assert_allclose(
        abs(tree[:, 0]) ** 2, [0, 0.08, 0.18, 0.32, 0.42], atol=1e-12
    )


def test_mzi_fringe_and_geometry(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "examples/demux"
    monkeypatch.syspath_prepend(str(folder))
    from interferometer import mzi
    from layout import amplitude, layout

    m = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    zero = np.zeros_like(m)
    s = np.block([[zero, m], [m, zero]])
    for delay in (0.04, 0.2, 0.44):
        phase = 0.7 * delay / 0.04
        actual = mzi(s, 0.7, delay, False)
        np.testing.assert_allclose(
            abs(actual[2:, 0]) ** 2,
            [np.sin(phase / 2) ** 2, np.cos(phase / 2) ** 2],
            atol=1e-12,
        )
        np.testing.assert_allclose(mzi(s, 0.7, delay, True)[2:, 0], actual[3:1:-1, 0])
    t = np.linspace(0, 30, 30001)
    y = amplitude(7.96) * np.sin(np.pi * t / 10) ** 2
    assert abs(np.hypot(np.diff(t), np.diff(y)).sum() - 37.96) < 1e-6
    eps, _ = layout([0.208, 0.2, 0.04], 7.96, -0.04)
    np.testing.assert_allclose(eps[0], eps[-1], atol=1e-12)
    assert np.all((eps >= 1) & (eps <= 8))


def test_matched_taper_reduces_reflection():
    step, cosine = [
        N["link"](0.2672095246, 0.2020611534, -0.04, 1.6, s) for s in (False, True)
    ]
    assert abs(cosine[0, 0]) ** 2 < 0.001 < abs(step[0, 0]) ** 2
    assert abs(cosine[1, 0]) ** 2 > 0.99 > abs(step[1, 0]) ** 2
    assert abs(cosine[1, 0] - cosine[0, 1]) < 1e-5


def test_metrics_dont_average_over_bias_or_wavelength():
    s = np.zeros((3, 4, 3, 3), complex)
    s[:, :2, 1, 0] = 0.95
    s[:, 2:, 2, 0] = 0.96
    targets = np.array([0, 0, 1, 1])
    assert N["metrics"](s, targets)["passed"]
    s[2, 3, 1, 0] = 0.11
    report = N["metrics"](s, targets)
    assert not report["passed"] and report["leak"] == 0.11**2
