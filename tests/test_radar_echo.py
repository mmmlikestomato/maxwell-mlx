"""Numerical checks for the pulse radar example, including the air subtraction."""

import runpy
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

radar = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/05_radar_echo.py"))


@lru_cache
def air(width, backend):
    return radar["simulate"](backend, width, None, shape="air")[1]


def record(width="short", backend="numpy", **target):
    t, total, _ = radar["simulate"](backend, width, None, **target)
    echo = total - air(width, backend)
    envelope, peaks = radar["measure"](t, echo)
    return t[peaks] / 2, envelope[peaks], echo


def test_echo_delay_and_scattering():
    near, _, _ = record(distance=2)
    far, metal, echo = record(distance=4)
    np.testing.assert_allclose(far, [4.0], atol=0.05)
    np.testing.assert_allclose(far - near, [2.0], atol=0.02)
    # No scattered field before a causal round trip to the plate.
    assert np.max(np.abs(echo[:400])) < 1e-8 * np.max(np.abs(echo))
    _, wood, _ = record(material="wood")
    _, round_target, _ = record(shape="round")
    _, tilted, _ = record(shape="tilt")
    assert len(wood) == 2 and max(wood) < 0.4 * max(metal)
    assert 0 < max(tilted) < max(round_target) < max(metal)


def test_pulse_width_changes_resolution():
    target = {"distance": 3, "gap": 0.48}
    resolved, _, _ = record("short", **target)
    merged, _, _ = record("long", **target)
    np.testing.assert_allclose(resolved, [3.0, 3.48], atol=0.06)
    assert len(merged) == 1 and 3.0 < merged[0] < 3.48


def test_radar_mlx_and_reference_agree():
    try:
        import mlx.core
    except ImportError as exc:
        if "No Metal device available" in str(exc):
            pytest.skip(str(exc))
        else:
            raise
    _, _, ref = record(material="wood")
    _, _, mlx = record(backend="mlx", material="wood")
    assert np.linalg.norm(mlx - ref) < 1e-3 * np.linalg.norm(ref)
