"""Measured routing, runtime isolation and buffer reset."""

import json
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from maxwell_mlx import io, policy
from maxwell_mlx.core import ContinuousWave, PointSource2D, YeeGrid2D
from maxwell_mlx.fdtd import FDTD2D
from maxwell_mlx.simulation import Boundary, Grid, Simulation


@pytest.mark.parametrize(
    "invalid", ["missing", "runtime", "malformed", "unknown", "library"]
)
def test_profile_fallback(tmp_path, monkeypatch, invalid):
    grid = YeeGrid2D(43, 39, 0.1, npml_x=5, npml_y=4)
    point = PointSource2D(21, 19, ContinuousWave(0.6))
    path = tmp_path / "profile.json"
    monkeypatch.setenv("MAXWELL_MLX_PROFILE", str(path))
    key = policy.workload_key(grid, 128, point)
    data = {"runtime": policy.runtime_key(), "choices": {key: "stream"}}
    if invalid == "runtime":
        data["runtime"] = ["other"]
    if invalid == "unknown":
        data["choices"][key] = "arbitrary"
    if invalid == "library":
        monkeypatch.setattr(policy, "_LIB", tmp_path / "absent")
    if invalid != "missing":
        path.write_text("{" if invalid == "malformed" else json.dumps(data))
    assert policy.measured_engine(grid, 128, point) == "pipeline"


def test_measured_selection(tmp_path, monkeypatch):
    grid = YeeGrid2D(43, 39, 0.1, npml_x=5, npml_y=4)
    point = PointSource2D(21, 19, ContinuousWave(0.6))
    path = tmp_path / "profile.json"
    key = policy.workload_key(grid, 128, point)
    path.write_text(
        json.dumps({"runtime": policy.runtime_key(), "choices": {key: "stream"}})
    )
    monkeypatch.setenv("MAXWELL_MLX_PROFILE", str(path))
    assert policy.measured_engine(grid, 129, point) == "pipeline"
    assert (
        policy.select_engine("auto", True, True, "TMz", 128, [point], True, grid)
        == "tiled"
    )
    if not policy._LIB.exists():
        assert policy.measured_engine(grid, 128, point) == "pipeline"
        return
    assert policy.measured_engine(grid, 128, point) == "stream"
    if mx.default_device() != mx.gpu:
        return
    sim = Simulation(
        grid=Grid(43, 39, 0.1),
        backend="mlx-metal",
        engine="auto",
        boundary=Boundary("cpml", 5, 4),
        sources=(point,),
    )
    result = sim.run(n_steps=128)
    assert result.config["resolved_engine"] == "stream"
    ref = replace(sim, engine="pipeline").run(n_steps=128)
    io.save(result, tmp_path / "run")
    repeat = io.rerun(io.load(tmp_path / "run"))
    for k, v in ref.fields.items():
        np.testing.assert_array_equal(v, result.fields[k])
        np.testing.assert_array_equal(v, repeat.fields[k])


@pytest.mark.parametrize("p,q,n", [(0, 0, 384), (0, 4, 103), (6, 3, 204), (7, 5, 1024)])
def test_stream_lease(p, q, n):
    grid = YeeGrid2D(43, 39, 0.1, 0.13, npml_x=p, npml_y=q)
    for i in range(3):
        src = [PointSource2D(16, 18, ContinuousWave(0.6 + i * 0.1))]
        sim = FDTD2D(grid, eps_r=1.1 + i, mu_r=1.2, sigma_e=0.01)
        if mx.default_device() != mx.gpu:
            with pytest.raises(ValueError, match="engine"):
                sim.run(n, src, engine="stream")
            return
        if not policy._LIB.exists():
            with pytest.raises(RuntimeError, match="build_dispatch"):
                sim.run(n, src, engine="stream")
            return
        ref = sim.run(n, src, engine="pipeline")
        result = sim.run(n, src, engine="stream")
        for k, v in result.final_fields.items():
            np.testing.assert_array_equal(v, ref.final_fields[k])
