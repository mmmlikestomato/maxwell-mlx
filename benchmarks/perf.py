"""One backend and workload per process. Report synchronized final-field costs."""

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "examples/demux"))


class Wave:
    def __init__(self, data):
        self.data = data

    def sample(self, times):
        return self.data


def problem(case):
    x, y, p, n, dx = 192, 160, 0, 384, 1.0
    mask = None
    eps = None
    if case == "emc":
        from emc import geometry

        x = y = 321
        p, n, dx = 60, 640, 0.025
        mask = geometry(40, (4, 0.5))
    if case == "mzi":
        from calibrate import frozen
        from layout import layout

        params, delays = frozen()
        eps, _ = layout(params, delays[0], 0, 0.04)
        x, y = eps.shape
        p, n, dx = 24, 6144, 0.04
    if case in ("batch", "pml"):
        p = 16
    point = (40, 60) if case == "mzi" else (x // 2, y // 2)
    if eps is None:
        eps = np.ones((x, y))
    dt = 0.95 * dx / np.sqrt(2)
    t = (np.arange(n) + 0.5) * dt
    f = {"emc": 0.25, "mzi": 1 / 1.5}.get(case, 0.045)
    width = min(n * dt / 10, 1 / f)
    v = t - 4 * width
    channels = 4 if case == "batch" else 1
    wave = np.stack(
        [
            np.cos(2 * np.pi * f * (1 + 0.1 * j) * v) * np.exp(-0.5 * (v / width) ** 2)
            for j in range(channels)
        ],
        axis=1,
    ).astype("f")
    return eps, mask, point, dx, p, wave


def measure(fn, out, name, mx=None):
    times = []
    peaks = []
    for i in range(6):
        if mx is not None:
            mx.reset_peak_memory()
        start = time.perf_counter()
        values = fn()
        times.append(time.perf_counter() - start)
        if mx is not None:
            peaks.append(mx.get_peak_memory() / 2**20)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    record = {
        "cold_s": times[0],
        "warm_s": times[1:],
        "median_s": float(np.median(times[1:])),
        "rss_mib_macos": rss,
        "mlx_peak_mib": max(peaks) if peaks else None,
    }
    np.savez(out / f"{name}.npz", *values)
    (out / f"{name}.json").write_text(json.dumps(record, indent=2))
    print(name, record, flush=True)


def mlx_run(out, case, engine, device, report=measure):
    import mlx.core as mx

    from maxwell_mlx.core import PointSource2D, YeeGrid2D
    from maxwell_mlx.fdtd import FDTD2D
    from maxwell_mlx.fdtd.fast import PointPlan

    mx.set_default_device(getattr(mx, device))
    eps, mask, point, dx, p, wave = problem(case)
    grid = YeeGrid2D(*eps.shape, dx, npml_x=p, npml_y=p)
    sim = FDTD2D(grid, eps_r=eps)
    if mask is not None:
        # Fixed interior PEC, zero E update at the same nodes in both paths.
        metal = mx.array(mask[1:-1, 1:-1])
        sim._ca_ez = mx.where(metal, 0.0, sim._ca_ez)
        sim._cb_ez = mx.where(metal, 0.0, sim._cb_ez)
    sources = [PointSource2D(*point, Wave(w)) for w in wave.T]
    if engine in ("base", "auto", "tiled-api"):

        def run():
            mode = {"base": "standard", "tiled-api": "tiled"}.get(engine, engine)
            results = [sim.run(len(wave), [s], engine=mode).final_fields for s in sources]
            return [np.stack([r[k] for r in results]) for k in ("Ez", "Hx", "Hy")]
    else:
        if engine.startswith("tile"):
            from maxwell_mlx.fdtd.tiled import TilePlan

            if engine == "tiled":
                plan = TilePlan(sim, point)
            else:
                depth, h, w = map(int, engine[4:].split("x"))
                plan = TilePlan(sim, point, depth, (h, w))
        else:
            plan = PointPlan(sim, point, engine=engine)

        def run():
            result = plan(mx.array(wave) * float(-sim._cb_ez_full[point]))
            mx.eval(*result)
            return [np.array(a) for a in result]

    report(run, out, f"{case}-{device}-{engine}", mx)


if __name__ == "__main__":
    mlx_run(Path(sys.argv[1]), *sys.argv[2:])
