"""Async slots must isolate waveforms, outputs, errors and lifetimes."""

import copy
import gc
import time
import weakref
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from maxwell_mlx.core import ContinuousWave, PointSource2D, YeeGrid2D
from maxwell_mlx.fdtd import FDTD2D, reuse
from maxwell_mlx.fdtd.async_point import PointStream


@pytest.mark.parametrize("capacity", [0, 9, 1.5, True])
def test_invalid_capacity(capacity):
    with pytest.raises(ValueError, match="capacity"):
        PointStream(None, capacity)


def make_plan(n, variable=False):
    g = YeeGrid2D(51, 41, 0.1, 0.13, npml_x=6, npml_y=3)
    eps = np.random.default_rng(16).uniform(1.3, 2, (51, 41)) if variable else 1.3
    sim = FDTD2D(g, eps_r=eps, mu_r=1.1, sigma_e=0.01)
    point = PointSource2D(18, 15, ContinuousWave(0.6))
    if mx.default_device() != mx.gpu:
        with pytest.raises(ValueError, match="Metal"):
            sim.prepare_point(point, n)
        return None
    if not Path(reuse.__file__).with_name("_dispatch.dylib").exists():
        with pytest.raises(RuntimeError, match="build_dispatch"):
            sim.prepare_point(point, n)
        return None
    return sim.prepare_point(point, n)


@pytest.mark.parametrize(
    "n,variable", [(103, False), (384, False), (384, True), (4096, False), (4096, True)]
)
def test_stream_order(n, variable):
    plan = make_plan(n, variable)
    if plan is None:
        return
    waves = [ContinuousWave(0.5 + 0.1 * i) for i in range(5)]
    refs = [plan.run(waveform=w) for w in waves]
    with plan.stream(2) as q:
        assert not q.ready()
        with pytest.raises(TypeError):
            copy.copy(q)
        with pytest.raises(RuntimeError, match="no pending"):
            q.receive()
        q.submit(waves[0])
        q.submit(waves[1])
        with pytest.raises(BufferError):
            q.submit()
        with pytest.raises(ValueError):
            q.receive(out={})
        assert q.pending == 2
        out = plan.allocate()
        for i, ref in enumerate(refs):
            r = q.receive(out=out)
            for k, v in out.items():
                assert r.final_fields[k] is v
                np.testing.assert_array_equal(v, ref.final_fields[k])
            for phase in ("gpu_s", "resume_s", "pickup_s", "notify_s", "queue_s"):
                assert np.isfinite(r.dispatch_stats[phase])
            if i + 2 < len(waves):
                q.submit(waves[i + 2])
        assert q.pending == 0
        q.submit()
    assert q.pending == 0
    q.close()
    with pytest.raises(RuntimeError, match="closed"):
        q.submit()


def test_completion_and_abandonment():
    plan = make_plan(2048)
    if plan is None:
        return
    q = plan.stream(1)
    q.submit()
    deadline = time.monotonic() + 10
    while not q.ready() and time.monotonic() < deadline:
        time.sleep(0.001)
    assert q.ready()
    r = q.receive()
    assert r.dispatch_stats["commands"] > 1
    assert r.dispatch_stats["pickup_s"] >= 0
    q.submit()
    ref = weakref.ref(q)
    del q
    gc.collect()
    assert ref() is None
    np.testing.assert_array_equal(r.final_fields["Ez"], plan.run().final_fields["Ez"])


def test_shared_event_repeated():
    plan = make_plan(384)
    if plan is None:
        return
    with pytest.raises(ValueError, match="completion"):
        plan.stream(completion="invalid")
    waves = [ContinuousWave(f) for f in (0.35, 0.41, 0.62)]
    refs = [plan.run(waveform=w) for w in waves]
    with plan.stream(2, completion="event") as q:
        for i in range(20):
            q.submit(waves[i % 3])
            q.submit(waves[(i + 1) % 3])
            for j in [i, i + 1]:
                r = q.receive()
                assert (
                    "event_wait_s" in r.dispatch_stats or "notify_s" in r.dispatch_stats
                )
                for k, v in refs[j % 3].final_fields.items():
                    np.testing.assert_array_equal(v, r.final_fields[k])
        q.submit()
    with make_plan(2048).stream(1, completion="event") as q:
        q.submit()
        assert q.receive().dispatch_stats["commands"] > 1
