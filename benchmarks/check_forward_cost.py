"""Compare release, checkout and unified forward calls in fresh serial processes."""

import argparse
import gc
import hashlib
import json
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path


def measure(src, backend, api):
    sys.path.insert(0, str(src.resolve()))
    import mlx.core as mx
    import numpy as np

    import maxwell_mlx
    from maxwell_mlx.core import ContinuousWave, PointProbe2D, PointSource2D, YeeGrid2D
    from maxwell_mlx.fdtd import FDTD2D

    if not Path(maxwell_mlx.__file__).resolve().is_relative_to(src.resolve()):
        raise RuntimeError("incorrect source tree")
    target = getattr(mx, backend)
    mx.set_default_device(target)
    if mx.default_device() != target:
        raise RuntimeError(backend)
    eps = np.ones((240, 200))
    eps[112:128, :] = 4
    source = PointSource2D(60, 100, ContinuousWave(1.0))
    probe = PointProbe2D("p", 160, 100)
    if api == "unified":
        from maxwell_mlx.simulation import Boundary, Grid, Material, Simulation
    times = []
    loops = []
    peaks = []
    hashes = set()
    for i in range(6):
        gc.collect()
        mx.reset_peak_memory()
        start = time.perf_counter()
        if api == "unified":
            sim = Simulation(
                grid=Grid(240, 200, 0.04),
                background=Material(eps),
                boundary=Boundary("cpml", 16, 16),
                sources=(source,),
                monitors=(probe,),
                backend="mlx-metal" if backend == "gpu" else "mlx-cpu",
            )
            r = sim.run(n_steps=420)
            fields, trace, wall = (
                r.fields,
                r.monitors["p"].values,
                r.performance["wall_time_s"],
            )
        else:
            sim = FDTD2D(YeeGrid2D(240, 200, 0.04, npml_x=16, npml_y=16), eps_r=eps)
            r = sim.run(420, [source], [probe])
            fields, trace, wall = r.final_fields, r.probes["p"], r.wall_time_s
        elapsed = time.perf_counter() - start
        peak = mx.get_peak_memory()
        if i:
            times.append(elapsed)
            loops.append(wall)
            peaks.append(peak)
        h = hashlib.sha256()
        for a in (fields["Ez"], fields["Hx"], fields["Hy"], trace):
            if not np.isfinite(a).all():
                raise ValueError("nonfinite")
            h.update(a.tobytes())
        hashes.add(h.hexdigest())
        del sim, r, fields, trace, a
    if len(hashes) != 1 or not any(peaks):
        raise RuntimeError("nonrepeatable output or missing memory counter")
    print(
        json.dumps(
            {
                "api": api,
                "backend": backend,
                "elapsed_s": times,
                "loop_s": loops,
                "mlx_bytes": peaks,
                "rss_bytes_macos": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "sha256": hashes.pop(),
                "median_s": statistics.median(times),
                "median_loop_s": statistics.median(loops),
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--worker", nargs=2)
    args = parser.parse_args()
    if args.worker:
        measure(args.base, *args.worker)
        return
    if sys.platform != "darwin":
        parser.error("RSS units assume macOS")
    rows = []
    for backend in ("cpu", "gpu"):
        for api in ("release", "legacy", "unified"):
            src = (
                args.base
                if api == "release"
                else Path(__file__).resolve().parents[1] / "src"
            )
            rows.append(
                json.loads(
                    subprocess.check_output(
                        [
                            sys.executable,
                            "-I",
                            __file__,
                            str(src),
                            "--worker",
                            backend,
                            api,
                        ]
                    )
                )
            )
        if len({r["sha256"] for r in rows[-3:]}) != 1:
            raise ValueError(f"field or probe mismatch on {backend}")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
