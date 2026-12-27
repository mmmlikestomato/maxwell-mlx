"""Optional Apple Metal command queue for single-point final-field solves."""

import ctypes as ct
import time
import weakref
from functools import lru_cache
from pathlib import Path

import numpy as np

from .tiled import _SOURCE


class _Pipeline:
    def __init__(self, source):
        path = Path(__file__).with_name("_dispatch.dylib")
        if not path.exists():
            raise RuntimeError("Run sh tools/build_dispatch.sh in the source checkout")
        lib = ct.CDLL(str(path))
        ptr = ct.c_void_p
        lib.make_tile.argtypes = [ct.c_char_p]
        lib.make_tile.restype = ptr
        lib.drop_tile.argtypes = [ptr]
        lib.drop_tile.restype = None
        lib.run_tile.argtypes = [
            ptr,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.POINTER(ct.c_size_t),
            ct.POINTER(ptr),
            ct.POINTER(ptr),
            ct.POINTER(ct.c_double),
        ]
        self.ptr = lib.make_tile(source.encode())
        if not self.ptr:
            raise RuntimeError("Metal tile compilation or queue creation failed")
        self.lib = lib
        self.run = lib.run_tile
        self.stream = getattr(lib, "stream_tile", None)
        if self.stream is not None:
            self.stream.argtypes = lib.run_tile.argtypes
        self.resident = getattr(lib, "resident_tile", None)
        if self.resident is not None:
            self.resident.argtypes = lib.run_tile.argtypes
        self.timed = getattr(lib, "timed_resident_tile", None)
        if self.timed is not None:
            self.timed.argtypes = lib.run_tile.argtypes
            lib.prepared_tile.argtypes = lib.run_tile.argtypes
            lib.new_workspace.argtypes = [ptr]
            lib.new_workspace.restype = ptr
        self.profile = getattr(lib, "profile_tile", None)
        if self.profile is not None:
            self.profile.argtypes = lib.run_tile.argtypes
            lib.start_tile.argtypes = lib.run_tile.argtypes[:7]
            lib.start_tile.restype = ct.c_int
            if hasattr(lib, "start_fenced_tile"):
                lib.start_fenced_tile.argtypes = lib.start_tile.argtypes
                lib.start_fenced_tile.restype = ct.c_int
            lib.tile_done.argtypes = [ptr]
            lib.collect_tile.argtypes = [ptr, *lib.run_tile.argtypes[-2:]]
        weakref.finalize(self, lib.drop_tile, self.ptr)


@lru_cache(maxsize=8)
def _pipeline(x, y, p, q, site, r, resident, uniform=False, asynchronous=False):
    names = (
        "ez hx hy phx phy pex pey ca cb cx cy sx sy ex ey inv wave oe ou ov o1 o2 o3 o4"
    )
    params = [
        "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
    ]
    for k, name in enumerate(names.split()):
        qualifier = "const " if k < 17 else ""
        params.append(f"device {qualifier}float *{name} [[buffer({k})]]")
    header = f"""#include <metal_stdlib>
using namespace metal;
constant int X={x},Y={y},P={p},Q={q},S={site},B=1,W=32,H=32,R={r},RECORD=0;
"""
    if resident:
        header += "#define RESIDENT_SIMD 1\n"
    body = _SOURCE
    if uniform:
        from ._pair import PAIR

        header += "#define PAIR_CELLS 1\n"
        if asynchronous and r == 4:
            header += "#define ASYNC_TILE 1\n"
        body = PAIR
    return _Pipeline(
        header + "kernel void step(" + ",".join(params) + "){" + body + "}"
    )


def propagate(solver, point, drive, steps, *, stream=False, resident=False):
    g = solver.grid
    x, y, p, q = map(int, (g.nx, g.ny, g.npml_x, g.npml_y))
    i, j = point
    if not (0 < i < x - 1 and 0 < j < y - 1):
        raise ValueError("reuse requires an interior point")
    site = i * y + j
    depth = 4 if stream or x * y <= 65536 else 3
    steps = int(steps)
    if x * y > 2**30 or steps > 2**30 or drive.shape != (steps,):
        raise ValueError("invalid single-point dispatch size")
    # Keep one compiled kernel per solve, including odd step counts.
    r = next(i for i in range(depth, 0, -1) if steps % i == 0)
    pipe = _pipeline(x, y, p, q, site, r, resident)

    inputs, shapes, sizes = _buffers(solver, drive)
    outputs = [np.empty(s, dtype=np.float32) for s in shapes]

    def pointers(arrays):
        return (ct.c_void_p * len(arrays))(*(a.ctypes.data for a in arrays))

    stats = (ct.c_double * 9)()
    ready = time.perf_counter()
    run = (
        (pipe.timed or pipe.resident)
        if resident
        else pipe.stream
        if stream
        else pipe.run
    )
    if run is None:
        raise RuntimeError("Rebuild Metal backend with sh tools/build_dispatch.sh")
    code = run(
        pipe.ptr,
        x,
        y,
        r,
        steps // r,
        (ct.c_size_t * 17)(*sizes),
        pointers(inputs),
        pointers(outputs),
        stats,
    )
    if code:
        raise RuntimeError(f"Metal dispatch failed ({code})")
    keys = "submit_s wait_s download_s buffer_bytes commands min_blocks max_blocks upload_s"
    if resident and pipe.timed is not None:
        keys += " gpu_s"
    else:
        stats = stats[:8]
    return (
        dict(zip(("Ez", "Hx", "Hy"), outputs, strict=True)),
        dict(zip(keys.split(), stats, strict=True)),
        ready,
    )


def _buffers(solver, drive):
    g = solver.grid
    x, y, p, q = map(int, (g.nx, g.ny, g.npml_x, g.npml_y))

    # Only final fields cross this host boundary. Pack short coefficient
    # profiles here to avoid an extra MLX GPU submission before Metal.
    def profile(axis):
        if solver.cpml is None:
            return np.zeros(1, dtype=np.float32)
        return np.stack(
            [
                np.asarray(getattr(solver.cpml, key + axis)).ravel()
                for key in ("b_", "a_", "inv_k_")
            ],
            axis=1,
        )

    args = (
        solver._ca_ez,
        solver._cb_ez,
        solver._ch_x,
        solver._ch_y,
        *(profile(axis) for axis in ("hx", "hy", "ex", "ey")),
        [1 / g.dx, 1 / g.dy],
        drive,
    )
    inputs = [np.ascontiguousarray(a, dtype=np.float32) for a in args]
    shapes = [(x, y), (x, y - 1), (x - 1, y)]

    strips = [2 * x * q, 2 * p * y, 2 * (p - 1) * (y - 2), 2 * (x - 2) * (q - 1)]
    sizes = (
        [4 * i * j for i, j in shapes]
        + [4 * max(1, n) for n in strips]
        + [a.nbytes for a in inputs]
    )

    return inputs, shapes, sizes
