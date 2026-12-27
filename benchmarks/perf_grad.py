"""Compare full MLX reverse mode to recomputed VJPs."""

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from perf import measure

from maxwell_mlx.fdtd.fast import terminal_gradient


def run(out, span, n, native=False):
    from maxwell_mlx.fdtd.metal_adjoint import metal_terminal_gradient

    gradient = metal_terminal_gradient if native else terminal_gradient
    mx.set_default_device(mx.gpu)
    eps = mx.full((128, 96), 1.5)
    wave = mx.array(
        np.sin(0.23 * np.arange(n)) * np.exp(-(((np.arange(n) - 40) / 18) ** 2)),
        dtype=mx.float32,
    )

    def forward():
        v, g = gradient(eps, wave, (64, 48), 0.65, 1.0, span=span)
        mx.eval(v, g)
        return np.array(v), np.array(g)

    measure(forward, out, f"grad-{n}-{span}" + ("metal" if native else ""), mx)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), "--metal" in sys.argv)
