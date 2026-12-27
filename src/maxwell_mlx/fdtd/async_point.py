"""Bounded asynchronous Metal point solves. Each slot owns a native workspace."""

import ctypes as ct
import weakref
from threading import Lock
from time import perf_counter

import numpy as np

from .reuse import _pipeline
from .solver2d import FDTDResult2D


class _Slot:
    def __init__(self, plan):
        self.plan = plan
        self.drive = np.empty_like(plan._drive)
        self.pipe = _pipeline(*plan._spec, asynchronous=True)
        self.lib = self.pipe.lib
        ptr = self.lib.new_workspace(self.pipe.ptr)
        if not ptr:
            raise RuntimeError("Metal workspace creation failed")
        self.params = (
            ptr,
            *plan._params[1:-1],
            (ct.c_void_p * 10)(
                *(a.ctypes.data for a in plan._inputs[:-1]), self.drive.ctypes.data
            ),
        )
        self.stats = (ct.c_double * 13)()
        self.outputs = (ct.c_void_p * 3)()
        self.busy = False

    def __del__(self):
        if hasattr(self, "params"):
            if getattr(self, "busy", False):
                self.lib.collect_tile(self.params[0], None, self.stats)
            self.lib.drop_tile(self.params[0])


def _drain(slots):
    # Keep every slot, its plan and its native input addresses alive until
    # completion. Also used if the caller abandons an outstanding stream.
    error = 0
    for slot in slots:
        if slot.busy:
            error = slot.lib.collect_tile(slot.params[0], None, slot.stats) or error
            slot.busy = False
    slots.clear()
    return error


class PointStream:
    """FIFO with explicit backpressure. Use as a context manager.

    submit samples a waveform before returning. receive waits for the oldest
    job. Only receive writes caller arrays. close drains and discards pending
    results. Each job advances the plan's entire step count from zero fields.
    """

    def __init__(self, plan, capacity, *, completion="callback"):
        if type(capacity) is not int or not 1 <= capacity <= 8:
            raise ValueError("capacity must be an integer from 1 to 8")
        if completion not in ("callback", "event"):
            raise ValueError("completion must be callback or event")
        if plan._pipe.profile is None or (
            completion == "event" and not hasattr(plan._pipe.lib, "start_fenced_tile")
        ):
            raise RuntimeError("Rebuild Metal backend with sh tools/build_dispatch.sh")
        self._event = completion == "event"
        self._lock = Lock()
        self._plan = plan
        self._head = 0
        self._count = 0
        self._slots = [_Slot(plan) for _ in range(capacity)]
        self._release = weakref.finalize(self, _drain, self._slots)

    def __copy__(self):
        raise TypeError("create a separate stream instead")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @property
    def pending(self):
        with self._lock:
            return self._count

    def ready(self):
        """True when the oldest pending solve has completed or failed."""
        with self._lock:
            if not self._count:
                return False
            slot = self._slots[self._head]
            return bool(slot.lib.tile_done(slot.params[0]))

    def submit(self, waveform=None):
        """Submit without waiting for GPU completion. Full queues raise BufferError."""
        with self._lock:
            if not self._slots:
                raise RuntimeError("stream closed")
            if self._count == len(self._slots):
                raise BufferError("stream full; receive a result first")
            slot = self._slots[(self._head + self._count) % len(self._slots)]
            slot.start = perf_counter()
            self._plan._sample(waveform, slot.drive)
            slot.prepare = perf_counter() - slot.start
            start = slot.lib.start_fenced_tile if self._event else slot.lib.start_tile
            code = start(*slot.params)
            if code:
                raise RuntimeError(
                    f"Metal submission failed ({code}); close the stream"
                )
            slot.busy = True
            self._count += 1

    def _collect(self, pointers):
        slot = self._slots[self._head]
        code = slot.lib.collect_tile(slot.params[0], pointers, slot.stats)
        slot.busy = False
        self._head = (self._head + 1) % len(self._slots)
        self._count -= 1
        return code

    def receive(self, *, out=None):
        """Return the next result. wall_time_s includes time spent in the FIFO."""
        with self._lock:
            if not self._count:
                raise RuntimeError("no pending solve")
            slot = self._slots[self._head]
            fields = self._plan._outputs(out, slot.outputs)
            code = self._collect(slot.outputs)
            if code:
                raise RuntimeError(f"Metal stream failed ({code})")
            elapsed = perf_counter() - slot.start
            keys = "submit_s wait_s download_s buffer_bytes commands min_blocks max_blocks upload_s gpu_s queue_s notify_s resume_s pickup_s"
            info = dict(zip(keys.split(), slot.stats, strict=True))
            if self._event and np.isnan(info["gpu_s"]):
                # Metal publishes command timestamps later than the GPU fence.
                for k in ("gpu_s", "queue_s", "notify_s", "resume_s", "pickup_s"):
                    del info[k]
                info["event_wait_s"] = info["wait_s"]
            info["prepare_s"] = slot.prepare
            n = self._plan._steps
            return FDTDResult2D(
                "TMz",
                n,
                self._plan._dt,
                elapsed,
                fields["Ez"].size * n / elapsed / 1e6,
                fields,
                dispatch_stats=info,
            )

    def close(self):
        """Drain all jobs before releasing the slot buffers. Safe to repeat."""
        with self._lock:
            error = self._release()
            self._count = 0
            if error:
                raise RuntimeError(f"Metal stream failed ({error})")
