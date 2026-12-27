from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import binary_dilation, binary_erosion


@pytest.fixture
def experiment(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "examples/demux")
    )
    import joint

    return joint


def test_single_flip_etched_delta(experiment):
    rng = np.random.default_rng(51)
    shape = (6, 8)
    grad = rng.normal(size=shape)
    for density in (0, 0.3, 0.7, 1):
        x = rng.random(shape) < density
        for state, etch in ((0, np.copy), (-1, binary_erosion), (1, binary_dilation)):
            baseline = etch(x).astype(float)
            expected = np.empty(shape)
            for cell in np.ndindex(shape):
                trial = x.copy()
                trial[cell] ^= True
                expected[cell] = np.sum(grad * (etch(trial) - baseline))
            np.testing.assert_allclose(
                experiment.flip_gain(x, state, grad), expected, atol=1e-12, rtol=0
            )


def test_joint_direction_uses_all_three_states(experiment):
    x = np.eye(5, dtype=bool)
    states = (x, binary_erosion(x), binary_dilation(x))
    gradients = np.random.default_rng(51).normal(size=(3, *x.shape))

    def evaluate(y, grad):
        assert grad
        i = next(i for i, mask in enumerate(states) if np.array_equal(mask, y))
        return None, gradients[i]

    expected = []
    for state, g in zip((0, -1, 1), gradients, strict=True):
        _, back = experiment.etch(x, state)
        expected.append(back(g) * np.where(x, -1, 1))
    np.testing.assert_allclose(
        experiment.joint(evaluate, x, None), np.mean(expected, 0)
    )
    gains = [
        experiment.flip_gain(x, state, g)
        for state, g in zip((0, -1, 1), gradients, strict=True)
    ]
    np.testing.assert_allclose(
        experiment.discrete(evaluate, x, None), np.mean(gains, 0)
    )


def test_componentwise_crosstalk_guard(experiment):
    old = np.tile(np.eye(2) * 0.05, (3, 1, 1))
    old[1, 0, 1] = 0.04
    trial = old.copy()
    assert not experiment.improves(trial, old)
    trial[:, [0, 1], [0, 1]] += 0.01
    trial[0, 1, 0] = 0.01
    assert experiment.improves(trial, old)
    trial[0, 1, 0] += 1e-6
    assert not experiment.improves(trial, old)


def test_rejected_batches_do_not_change_next_trial(experiment, tmp_path):
    seed = np.zeros((24, 24), dtype=bool)
    t = np.tile(np.eye(2) * 0.02, (3, 1, 1))

    def rank(f, x, powers):
        gains = np.zeros_like(x, dtype=float)
        gains[::6, ::6] = np.arange(1, 17).reshape(4, 4)
        return gains

    def evaluate(mask):
        # Only the single flip improves every state, including erosion.
        return np.eye(2) * (0.03 if mask.sum() <= 5 else 0.01)

    chosen = experiment.search(evaluate, seed, t, tmp_path, rank)
    assert not seed.any()
    assert chosen.sum() == 1 and chosen[18, 18]
    with np.load(tmp_path / "1-1.npz") as rejected:
        assert not rejected["accepted"] and not rejected["mask"].any()
