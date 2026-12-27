import numpy as np

from maxwell_mlx.cell import debye, operator, slab, solve


def test_bloch():
    nx, ny = 23, 17
    x, y = np.indices((nx, ny))
    dx = 0.05
    a, b = 0.19, -0.28
    field = np.exp(1j * (x * a + y * b))
    eps = np.full((nx, ny), debye(1, 2, 1, 0.2))
    assert eps[0, 0].imag < 0
    opts = {"phase": (nx * a, ny * b), "mu": (2, 3)}
    rhs = field * (
        4 / dx**2 * (np.sin(a / 2) ** 2 / 3 + np.sin(b / 2) ** 2 / 2)
        - (2 * np.pi) ** 2 * eps
    )
    np.testing.assert_allclose(
        operator(eps, dx, 1, **opts) @ field.ravel(), rhs.ravel(), atol=1e-9, rtol=0
    )
    np.testing.assert_allclose(solve(eps, dx, 1, rhs, **opts), field, atol=1e-9, rtol=0)


def test_slab():
    errors = []
    for n in [20, 40]:
        r, t = slab(np.full(n, 4.0), 0.125 / n, 1)
        assert abs(abs(r) ** 2 + abs(t) ** 2 - 1) < 1e-10
        errors.append(abs(abs(t) ** 2 - 0.64))
    assert errors[1] < errors[0] < 0.01
    r, t = slab(np.full(40, debye(1, 2, 1, 0.2)), 0.005, 1)
    assert abs(t) ** 2 + abs(r) ** 2 < 1


def test_robust():
    import runpy
    from pathlib import Path

    experiment = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "benchmarks/check_robust.py")
    )["experiment"]
    fixed = experiment()
    variable = experiment(True)
    assert not fixed["front"] and fixed["held"]["feasible"] == 0
    assert (
        variable["best"]["metrics"]["reflection"]
        < fixed["best"]["metrics"]["reflection"]
    )
    assert variable["blind"]["feasible"] == 1 and variable["front"]
