"""Recompute nominal MZI fields and render fixed-scale propagation movies."""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from calibrate import frozen, symmetric
from layout import layout
from network import mode

DX = 0.02
WAVES = (1.50, 1.55)
ROOT = Path(__file__).resolve().parents[2]


def frequency(out):
    x, delays = frozen()
    ref = json.loads((ROOT / "docs/devlog/63_grid_data/results.json").read_text())
    for i, delay in enumerate(delays):
        eps, y = layout(x, delay, 0, DX)
        for j, w in enumerate(WAVES):
            ports = [mode(y - center, x[0], w, DX) for center in (-0.8, 0.8)]
            r, t, ez = symmetric(eps, ports, w, DX, return_field=True)
            expected = ref[("original", "adjusted")[i]]["20"]["power"][0][1 + 3 * j]
            power = abs(t[:, 0]) ** 2
            np.testing.assert_allclose(power, expected, rtol=0, atol=1e-8)
            print(i, w, power, abs(ez).max(), flush=True)
            np.savez(
                out / f"field{i}{j}.npz",
                ez=ez,
                power=power,
                reflection=r[:, 0],
                eps=eps,
                y=y,
            )


@dataclass
class Packet:
    phase: float

    def sample(self, times):
        t = np.asarray(times) - 30.0
        return np.exp(-0.5 * (t / 7.5) ** 2) * np.sin(2 * np.pi * t / 1.5 + self.phase)


def pulse(out):
    import mlx.core as mx

    from maxwell_mlx.core import (
        UnidirectionalModeSource2D,
        YeeGrid2D,
        solve_tmz_slab_mode,
    )
    from maxwell_mlx.fdtd import FDTD2D

    mx.set_default_device(mx.gpu)
    x, delays = frozen()
    eps, _ = layout(x, delays[0], 0, DX)
    grid = YeeGrid2D(*eps.shape, DX, npml_x=48, npml_y=48)
    n, u = solve_tmz_slab_mode(eps[80, 60:180], DX, 1 / 1.5)
    print(grid.dt, eps.shape, flush=True)
    for k in range(2):
        src = UnidirectionalModeSource2D(
            80, slice(60, 180), Packet(k * np.pi / 2), u, n
        )
        result = FDTD2D(grid, eps_r=eps, compiled=True).run(
            16801, [src], snapshot_every=100
        )
        fields = np.lib.format.open_memmap(
            out / f"pulse{k}.npy",
            mode="w+",
            dtype=np.float32,
            shape=(len(result.snapshots), *eps.shape),
        )
        for i, frame in enumerate(result.snapshots):
            fields[i] = frame
        np.save(
            out / "fs.npy", np.asarray(result.snapshot_steps) * grid.dt / 0.299792458
        )
        print(k, len(fields), np.max(abs(fields[50])), flush=True)
        del fields, result


if __name__ == "__main__":
    (pulse if "--pulse" in sys.argv else frequency)(Path(sys.argv[1]))
