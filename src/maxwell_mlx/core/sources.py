"""Time-domain waveforms and 2D spatial source descriptors."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class Waveform(Protocol):
    """Protocol for scalar time-domain source waveforms."""

    def sample(self, times: np.ndarray) -> np.ndarray:
        """Evaluate waveform at a 1D array of simulation times."""
        ...


@dataclass(frozen=True)
class GaussianPulse:
    """Modulated Gaussian pulse centered at frequency ``f0`` with bandwidth ``fwidth``."""

    f0: float
    fwidth: float
    t0: float | None = None
    amplitude: float = 1.0
    cutoff_sigmas: float = 5.0

    @property
    def tau(self) -> float:
        """Time-domain Gaussian width sigma_t."""
        return 1.0 / (math.pi * self.fwidth)

    @property
    def peak_time(self) -> float:
        return self.t0 if self.t0 is not None else self.cutoff_sigmas * self.tau

    def sample(self, times: np.ndarray) -> np.ndarray:
        t = np.asarray(times, dtype=np.float64)
        dt_shift = t - self.peak_time
        env = np.exp(-0.5 * (dt_shift / self.tau) ** 2)
        return self.amplitude * env * np.sin(2.0 * math.pi * self.f0 * dt_shift)


@dataclass(frozen=True)
class ContinuousWave:
    """Smoothly ramped monochromatic sinusoid at frequency ``f0``."""

    f0: float
    ramp_cycles: float = 3.0
    amplitude: float = 1.0

    def sample(self, times: np.ndarray) -> np.ndarray:
        t = np.asarray(times, dtype=np.float64)
        ramp_t = max(self.ramp_cycles / self.f0, 1e-9)
        ramp = 0.5 * (1.0 - np.cos(math.pi * np.clip(t / ramp_t, 0.0, 1.0)))
        return self.amplitude * ramp * np.sin(2.0 * math.pi * self.f0 * t)


@dataclass(frozen=True)
class PointSource2D:
    """Soft current source injected at a single Yee grid index ``(ix, iy)``."""

    ix: int
    iy: int
    waveform: Waveform


@dataclass(frozen=True)
class LineSource2D:
    """Soft current source injected along an axis-aligned 1D line with a spatial profile."""

    x_slice: slice | int
    y_slice: slice | int
    waveform: Waveform
    profile: np.ndarray | None = None  # Defaults to uniform ones along the line


@dataclass(frozen=True)
class UnidirectionalModeSource2D:
    """Unidirectional +x Huygens (Jz + My) mode launcher for 2D TMz waveguides.

    Injects paired electric (Ez at x = ix) and magnetic (Hy at x = ix - 1/2)
    surface-equivalent currents with exact half-cell spatial and half-step
    temporal staggering so:
        1. Leftward (-x) radiation cancels;
        2. Back-reflected waves from the device do zero net work on the source,
           guaranteeing strictly passive S-parameter normalization (T <= 100%).
    """

    ix: int
    y_slice: slice
    waveform: Waveform
    profile: np.ndarray
    n_eff: float
    direction: int = 1  # +1 launches toward +x, -1 launches toward -x
