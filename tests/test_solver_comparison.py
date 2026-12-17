"""Recompute the reported metrics from independent solver records."""

import runpy
from pathlib import Path

import numpy as np

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
comparison = runpy.run_path(str(BENCHMARKS / "solver_comparison.py"))


def test_archived_cross_solver_agreement():
    metrics = comparison["compare"](BENCHMARKS / "comparison")
    comparison["validate"](metrics)
    for name in ("native_errors", "meep_errors"):
        assert np.all(np.diff(metrics[name]) < 0)
    assert np.all(np.diff(metrics["derivative_errors"]) < 0)


def test_cavity_peak_estimator():
    dt = 0.05
    time = np.arange(0, 120, dt)
    freq = 1.07 * comparison["F11"]
    signal = np.sin(2 * np.pi * freq * time) + 0.2 * np.sin(4 * np.pi * freq * time)
    np.testing.assert_allclose(comparison["peak"](signal, dt), freq, rtol=1e-5)
