import numpy as np
import pytest

from maxwell_mlx import design as d


def make(binary=False):
    return d.Problem(
        "power-v1",
        [0, 1],
        lambda x: {"power": x.sum(), "gap": x[0]},
        [d.Goal("power", True, 2)],
        binary=binary,
        limits=[d.Limit("gap", 0.25, lower=True)],
    )


@pytest.mark.parametrize("binary", [True, False])
def test_problem(binary):
    p = make(binary)
    assert d.rank(p.evaluate(p.initial)) == (0.25, -0.5)
    assert d.rank(p.evaluate([1, 1])) == (0, -1)
    for x in [[np.nan, 0], [0, 2], [1]]:
        with pytest.raises(ValueError):
            p.evaluate(x)
    if binary:
        with pytest.raises(ValueError):
            p.evaluate([0.2, 1])
    blocks = np.eye(3)
    np.testing.assert_array_equal(d.tiles(blocks, 3)[::3, ::3], blocks)


def test_budget(tmp_path):
    p = make(True)
    h = d.optimize(p, "dbs", 4)
    assert min(h, key=d.rank)["x"] == [1, 1]
    assert h[-1]["x"] == [0, 1]
    with pytest.raises(ValueError):
        d.optimize(make(), "gd", 2)
    f = tmp_path / "state"
    d.optimize(p, "ga", 7, checkpoint=f)
    with pytest.raises(ValueError):
        d.optimize(p, "ga", 12, seed=3, resume=f)
    assert d.optimize(p, "ga", 24, resume=f) == d.optimize(p, "ga", 24)


def test_restart(tmp_path):
    import subprocess
    import sys

    f = tmp_path / "state"
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            f"""from maxwell_mlx import design as d
p=d.Problem("power-v1",[0,1],lambda x:{{"power":x.sum(),"gap":x[0]}},[d.Goal("power",True,2)],limits=[d.Limit("gap",.25,lower=True)])
d.optimize(p,"ga",9,checkpoint={str(f)!r})""",
        ],
        check=True,
    )
    assert d.optimize(make(), "ga", 24, resume=f) == d.optimize(make(), "ga", 24)


def test_gd():
    p = d.Problem(
        "square",
        [1],
        lambda x: {"sq": x.item() ** 2},
        [d.Goal("sq")],
        gradient=lambda x: 2 * x,
    )
    assert d.optimize(p, "gd", 10)[-1]["loss"] < 0.02


def test_pareto():
    p = d.Problem(
        "trade",
        [0, 0],
        lambda x: {"a": x[0], "b": x[1]},
        [d.Goal("a"), d.Goal("b")],
        limits=[d.Limit("a", 0.1, True)],
    )
    h = [p.evaluate(x) for x in [[0, 0], [1, 1], [0.5, 0.5], [0.5, 0.5], [1, 0]]]
    assert d.pareto(h) == [h[2], h[4]]


def test_fab():
    x = np.zeros((9, 9))
    x[:, 3:6] = 1
    states, bad = d.fabrication(x, 3)
    assert not any(a.any() for a in bad.values())
    assert states["eroded"].sum() == 7
    x[3, 4] = 0
    _, bad = d.fabrication(x, 3)
    assert bad["gap"][3, 4] and bad["solid"][3, 3]


def test_conditions():
    cases = {"a": 2, "b": 4}
    t = d.conditions(
        cases,
        [1, 2, 3],
        lambda state, f: np.column_stack((f * state, f + state)),
        holdout=[3],
    )
    assert t["holdout"].tolist() == [False, False, True]
    for i, v in enumerate(cases.values()):
        for j, f in enumerate([1, 2, 3]):
            np.testing.assert_array_equal(t["values"][i, j], [f * v, f + v])


def test_shape_derivative():
    import mlx.core as mx

    def area(r):
        return mx.mean(d.smooth_mask(mx.linspace(0, 1, 64) - r, 0.08))

    r = mx.array(0.4)
    grad = mx.grad(area)(r).item()
    for h in [0.01, 0.005]:
        fd = (area(r + h) - area(r - h)).item() / (2 * h)
        assert abs(grad - fd) < 0.005 * abs(fd)
