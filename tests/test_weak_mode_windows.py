"""Small independent checks for the weak-mode sweep."""

from pathlib import Path
import runpy

import numpy as np

study = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmarks/weak_mode_windows.py"))


def test_physical_reference_by_direct_summation():
    # 50 decay times, differentiating the sampled signal before summing.
    t = np.arange(100000) * 0.05
    phase = 2 * np.pi * 0.8 * t
    dy = -0.001 * t * np.sin(phase + 0.21) * np.exp(-0.01 * t)
    direct = -0.05 * np.sum(dy * np.sin(phase))
    row = study["study"]["trial"](0, 0.0, diagnostics=True)
    np.testing.assert_allclose(row["exact"], direct, rtol=1e-10)
    np.testing.assert_allclose(row["implicit"]["derivative"], direct, rtol=1e-6)


def test_failures_and_rank_switch_are_visible():
    rows = [
        dict(error="failure"),
        dict(ranks=[4, 3, 4, 4, 4], fallback=[None] * 5),
        dict(ranks=[0] * 5, fallback=["unresolved_decay"] * 5),
    ]
    stats = study["summarize"](rows)
    assert stats["valid"] == 0 and stats["total"] == 3
    assert stats["rank_changed"] == stats["fallback"] == stats["failed"] == 1
    assert stats["rank_below_four"] == 2
    assert stats["implicit"]["physical"] is None


factorial = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "benchmarks/weak_mode_factorial.py")
)


def test_stability_uses_observables_only():
    stable = factorial["stable"]
    fit = dict(rank=4, fallback=None, gradient=-100.0)
    assert stable(dict(fit, gradient=-98.0), fit)
    assert not stable(dict(fit, gradient=-97.0), fit)
    assert not stable(dict(fit, rank=3), fit)
    assert not stable(fit, dict(fit, fallback="unresolved_decay"))


def test_varying_record_end_keeps_physical_target():
    for start in factorial["STARTS"]:
        for length in factorial["LENGTHS"]:
            fit = factorial["measure"](32, 0.0, start, length)
            assert fit["rank"] == 4 and not fit["fallback"]
            np.testing.assert_allclose(fit["gradient"], fit["reference"], rtol=1e-6)
