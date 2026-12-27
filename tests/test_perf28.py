"""RSS filters, profile compatibility and resident input refresh."""

import json
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from maxwell_mlx import io, policy
from maxwell_mlx.core import ContinuousWave, PointSource2D, YeeGrid2D
from maxwell_mlx.fdtd import FDTD2D
from maxwell_mlx.simulation import Boundary, Grid, Simulation


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), True, "64"])
def test_budget_input(value):
    with pytest.raises(ValueError, match="memory_budget_mib"):
        Simulation(grid=Grid(48, 40, 0.1), engine="auto", memory_budget_mib=value)


def test_budget_filter(tmp_path, monkeypatch):
    grid = YeeGrid2D(48, 40, 0.1)
    src = PointSource2D(24, 20, ContinuousWave(0.6))
    key = policy.workload_key(grid, 128, src)
    data = {
        key: {
            "pipeline": {"rss_mib": 100, "score_ms": 1},
            "reuse": {"rss_mib": 80, "score_ms": 2},
            "resident": {"rss_mib": 0, "score_ms": 0.1},
        }
    }
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"runtime": policy.runtime_key(), "choices": data}))
    monkeypatch.setenv("MAXWELL_MLX_PROFILE", str(path))
    monkeypatch.setattr(policy, "_LIB", path)

    def pick(budget):
        return policy.measured_engine(grid, 128, src, budget)

    assert pick(None) == pick(105) == "pipeline"
    assert pick(104.9) == pick(84) == "reuse"
    with pytest.raises(MemoryError, match="84.000"):
        pick(83.99)
    with pytest.raises(ValueError, match="calibration"):
        policy.measured_engine(grid, 129, src, 105)
    with pytest.raises(ValueError, match="requires auto"):
        policy.select_engine(
            "pipeline", True, True, "TMz", 128, [src], False, grid, 105
        )
    with pytest.raises(ValueError, match="single-point"):
        policy.select_engine("auto", True, True, "TMz", 128, [src], True, grid, 105)
    monkeypatch.setattr(policy, "_LIB", tmp_path / "absent")
    with pytest.raises(MemoryError):
        pick(100)


def test_resident_refresh(tmp_path, monkeypatch):
    grid = YeeGrid2D(48, 40, 0.1, npml_x=6, npml_y=4)
    point = PointSource2D(24, 20, ContinuousWave(0.6))
    if mx.default_device() != mx.gpu:
        with pytest.raises(ValueError, match="engine"):
            FDTD2D(grid).run(128, [point], engine="resident")
        return
    if not policy._LIB.exists():
        with pytest.raises(RuntimeError, match="build_dispatch"):
            FDTD2D(grid).run(128, [point], engine="resident")
        return
    for i, steps in enumerate([128, 256, 256, 128]):
        src = [PointSource2D(24, 20, ContinuousWave(0.6 + i * 0.1))]
        solver = FDTD2D(grid, eps_r=1.1 + i, mu_r=1.2, sigma_e=0.01 * i)
        a = solver.run(steps, src, engine="pipeline")
        b = solver.run(steps, src, engine="resident")
        for k, v in a.final_fields.items():
            np.testing.assert_array_equal(v, b.final_fields[k])
    key = policy.workload_key(grid, 128, point)
    path = tmp_path / "profile.json"
    path.write_text(
        json.dumps(
            {
                "runtime": policy.runtime_key(),
                "choices": {key: {"resident": {"rss_mib": 70, "score_ms": 2}}},
            }
        )
    )
    monkeypatch.setenv("MAXWELL_MLX_PROFILE", str(path))
    sim = Simulation(
        grid=Grid(48, 40, 0.1),
        boundary=Boundary("cpml", 6, 4),
        sources=(point,),
        backend="mlx-metal",
        engine="auto",
        memory_budget_mib=75,
    )
    result = sim.run(n_steps=128)
    assert result.config["resolved_engine"] == "resident"
    io.save(result, tmp_path / "run")
    repeat = io.rerun(io.load(tmp_path / "run"))
    assert repeat.config["memory_budget_mib"] == 75
    np.testing.assert_array_equal(result.fields["Ez"], repeat.fields["Ez"])
    with pytest.raises(MemoryError):
        replace(sim, memory_budget_mib=60).run(n_steps=128)
