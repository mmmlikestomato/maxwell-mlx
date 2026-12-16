"""Time-domain field probes and on-the-fly Discrete Fourier Transform (DFT) monitors."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PointProbe2D:
    """Records scalar field value at ``(ix, iy)`` at every time step."""

    name: str
    ix: int
    iy: int


@dataclass(frozen=True)
class LineDFTMonitor2D:
    """On-the-fly running DFT of the primary field along a 1D line slice.

    Accumulates:
        F(w) = sum_{n=0}^{N-1} field[x_slice, y_slice](t_n) * exp(-j * 2*pi*f * t_n) * dt
    with zero time-history memory growth.
    """

    name: str
    x_slice: slice | int
    y_slice: slice | int
    frequencies: np.ndarray

    def __post_init__(self) -> None:
        freqs = np.asarray(self.frequencies, dtype=np.float64)
        if freqs.ndim != 1 or freqs.size == 0:
            raise ValueError("frequencies must be a non-empty 1D array.")
        object.__setattr__(self, "frequencies", freqs)

    def phase_factors(self, n_steps: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (cos_table, sin_table) of shape (n_steps, n_freqs) for exp(-j*2*pi*f*t)*dt."""
        t = np.arange(n_steps, dtype=np.float64)[:, None] * dt
        angles = 2.0 * math.pi * t * self.frequencies[None, :]
        return (np.cos(angles) * dt).astype(np.float32), (-np.sin(angles) * dt).astype(np.float32)
