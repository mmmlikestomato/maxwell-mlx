"""Fixed-grid, reusable single-point Metal propagation."""

import ctypes as ct
import weakref
from threading import Lock
from time import perf_counter

import mlx.core as mx
import numpy as np

from ..core import PointSource2D
from .reuse import _buffers, _pipeline
from .solver2d import FDTDResult2D


class PreparedPoint:
    """Snapshot one solver's coefficients and reuse an independent Metal workspace.

    Each call starts from zero fields. Only the waveform can change. Serialize
    calls per workspace. The default result owns its arrays; supplying out
    lets subsequent runs overwrite those same arrays.
    """

    def __init__(self, solver, source, steps, *, depth=None):
        if not (
            solver.compiled
            and solver.polarization == "TMz"
            and mx.default_device() == mx.gpu
        ):
            raise ValueError("prepared solves require compiled TMz on Metal")
        if not isinstance(source, PointSource2D):
            raise TypeError("expected a single PointSource2D")
        if type(steps) is not int or not 1 <= steps <= 2**30:
            raise ValueError("expected a positive integer step count")
        g = solver.grid
        x, y, p, q = map(int, (g.nx, g.ny, g.npml_x, g.npml_y))
        i, j = source.ix, source.iy
        if not (0 < i < x - 1 and 0 < j < y - 1 and x * y <= 2**30):
            raise ValueError("expected an interior point and supported grid size")
        if depth is None:
            depth = next(d for d in (4, 3, 2, 1) if steps % d == 0)
        if type(depth) is not int or not 1 <= depth <= 8 or steps % depth:
            raise ValueError("depth must be 1..8 and divide steps")
        self._dt = g.dt
        self._scale = np.float32(
            -solver._cb_ez_full[i, j] if solver.source_mode == "current" else g.dt
        )
        self._wave = source.waveform
        self._steps = steps
        self._times = (np.arange(steps, dtype=np.float64) + 0.5) * g.dt
        self._times.setflags(write=False)
        self._drive = np.empty(steps, np.float32)
        inputs, shapes, sizes = _buffers(solver, self._drive)
        self._shapes = dict(zip(("Ez", "Hx", "Hy"), shapes, strict=True))
        uniform = all(np.all(a == a.flat[0]) for a in inputs[:4])
        if uniform:
            for k in range(4):
                inputs[k] = inputs[k].reshape(-1)[:1]
                sizes[7 + k] = 4
        self._inputs = [a.copy() for a in inputs[:-1]] + [self._drive]
        self._spec = (x, y, p, q, int(i * y + j), depth, True, uniform)
        self._pipe = _pipeline(*self._spec)
        if self._pipe.timed is None:
            raise RuntimeError("Rebuild Metal backend with sh tools/build_dispatch.sh")
        lib = self._pipe.lib
        ptr = lib.new_workspace(self._pipe.ptr)
        if not ptr:
            raise RuntimeError("Metal workspace creation failed")
        weakref.finalize(self, lib.drop_tile, ptr)
        self._params = (
            ptr,
            x,
            y,
            depth,
            steps // depth,
            (ct.c_size_t * 17)(*sizes),
            (ct.c_void_p * 10)(*(a.ctypes.data for a in self._inputs)),
        )
        self._stats = (ct.c_double * 11)()
        self._outptr = (ct.c_void_p * 3)()
        self._lock = Lock()

    def __copy__(self):
        raise TypeError("create a separate prepared point for an independent workspace")

    def allocate(self):
        """Allocate one reusable set of writable, contiguous Float32 fields."""
        return {k: np.empty(shape, np.float32) for k, shape in self._shapes.items()}

    def run(self, *, waveform=None, out=None):
        """Run from rest using the original or a replacement waveform."""
        with self._lock:
            t = perf_counter()
            self._sample(waveform, self._drive)
            fields = self._outputs(out, self._outptr)
            stats = self._stats
            ct.memset(ct.addressof(stats), 0, ct.sizeof(stats))
            ready = perf_counter()
            run = self._pipe.profile or self._pipe.lib.prepared_tile
            code = run(*self._params, self._outptr, stats)
            if code:
                raise RuntimeError(f"Metal workspace failed ({code})")
            elapsed = perf_counter() - t
            keys = "submit_s wait_s download_s buffer_bytes commands min_blocks max_blocks upload_s gpu_s"
            if self._pipe.profile is not None:
                keys += " queue_s completion_tail_s"
            else:
                stats = stats[:9]
            info = dict(zip(keys.split(), stats, strict=True))
            info["prepare_s"] = ready - t
            return FDTDResult2D(
                "TMz",
                self._steps,
                self._dt,
                elapsed,
                fields["Ez"].size * self._steps / elapsed / 1e6,
                fields,
                dispatch_stats=info,
            )

    def _sample(self, waveform, drive):
        wave = self._wave if waveform is None else waveform
        samples = np.asarray(wave.sample(self._times), dtype=np.float32)
        if samples.shape != drive.shape:
            raise ValueError("waveform must provide one sample per step")
        np.multiply(samples, self._scale, out=drive)

    def _outputs(self, out, pointers):
        fields = self.allocate() if out is None else dict(out)
        if fields.keys() != self._shapes.keys():
            raise ValueError("out requires Ez, Hx and Hy")
        for idx, (key, shape) in enumerate(self._shapes.items()):
            a = fields[key]
            if not (
                type(a) is np.ndarray
                and a.shape == shape
                and a.dtype == np.float32
                and a.flags.c_contiguous
                and a.flags.writeable
            ):
                raise ValueError(f"invalid out field {key}")
            pointers[idx] = a.ctypes.data
        if out is not None and any(
            np.shares_memory(fields[k], fields[l])
            for k, l in (("Ez", "Hx"), ("Ez", "Hy"), ("Hx", "Hy"))
        ):
            raise ValueError("out fields must not overlap")
        return fields

    def stream(self, capacity=2, *, completion="callback"):
        """Create a bounded FIFO of independent zero-field solves, not time segments."""
        from .async_point import PointStream

        return PointStream(self, capacity, completion=completion)
