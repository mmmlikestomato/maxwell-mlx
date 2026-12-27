"""Use native curl implementations in one common PEC harness (not full applications)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as j
import numpy as np
from perf import measure, problem


def run(out, engine):
    eps, _, point, dx, _, drive = problem("pec")
    nx, ny = eps.shape
    dt = np.float32(0.95 * dx / np.sqrt(2))
    if engine == "beamz":
        from beamz.simulation.kernels import tm_xy_curl_e_to_h_2d as ce
        from beamz.simulation.kernels import tm_xy_curl_h_to_e_2d as ch
    if engine == "fdtdx":
        from fdtdx.core.physics.curl import curl_E, curl_H

        config = SimpleNamespace(has_nonuniform_grid=False)
        objects = SimpleNamespace(pml_objects=())

    def padded(x, y, z):
        return j.pad(j.stack((x, y, z))[..., None], ((0, 0), (1, 1), (1, 1), (1, 1)))

    def step(state, value):
        e, x, y = state
        if engine == "beamz":
            u, v = ce(e.T, dx, x.T.shape, y.T.shape, frozenset())
            x = x - dt * u.T
            y = y - dt * v.T
            curl = ch(x.T, y.T, dx, e.T.shape).T[1:-1, 1:-1]
        elif engine == "fdtdx":
            z = j.zeros_like(e)
            h, _ = curl_E(config, padded(z, z, e), {}, objects, False)
            x = x - dt * h[0, :, :-1, 0]
            y = y - dt * h[1, :-1, :, 0]
            ee, _ = curl_H(
                config,
                padded(j.pad(x, ((0, 0), (0, 1))), j.pad(y, ((0, 1), (0, 0))), z),
                {},
                objects,
                False,
            )
            curl = ee[2, 1:-1, 1:-1, 0]
        elif engine == "jax":
            x = x - dt * j.diff(e, axis=1)
            y = y + dt * j.diff(e, axis=0)
            curl = j.diff(y, axis=0)[:, 1:-1] - j.diff(x, axis=1)[1:-1, :]
        else:
            raise ValueError(engine)
        e = j.pad(e[1:-1, 1:-1] + dt * curl, 1).at[point].add(-value * dt)
        return (e, x, y), None

    @jax.jit
    def solve(wave):
        init = (j.zeros((nx, ny)), j.zeros((nx, ny - 1)), j.zeros((nx - 1, ny)))
        return jax.lax.scan(step, init, wave)[0]

    assert jax.default_backend() == "cpu"

    def bench():
        values = jax.block_until_ready(solve(j.asarray(drive[:, 0])))
        return [np.array(a)[None] for a in values]

    measure(bench, out, "pec-cpu-" + engine)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
