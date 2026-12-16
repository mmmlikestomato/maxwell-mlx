"""Core Yee grid, CPML boundaries, waveguide eigenmodes, sources, and monitors."""

from __future__ import annotations

from maxwell_mlx.core.grid import C0_SI, UnitScale, YeeGrid2D
from maxwell_mlx.core.modes import solve_tmz_slab_mode
from maxwell_mlx.core.monitors import LineDFTMonitor2D, PointProbe2D
from maxwell_mlx.core.sources import (
    ContinuousWave,
    GaussianPulse,
    LineSource2D,
    PointSource2D,
    UnidirectionalModeSource2D,
    Waveform,
)

__all__ = [
    "C0_SI",
    "CPMLCoeffs2D",
    "CPMLParams",
    "ContinuousWave",
    "GaussianPulse",
    "LineDFTMonitor2D",
    "LineSource2D",
    "PointProbe2D",
    "PointSource2D",
    "UnidirectionalModeSource2D",
    "UnitScale",
    "Waveform",
    "YeeGrid2D",
    "build_cpml_2d",
    "solve_tmz_slab_mode",
]


def __getattr__(name: str):
    if name in ("CPMLCoeffs2D", "CPMLParams", "build_cpml_2d"):
        from maxwell_mlx.core import cpml

        return getattr(cpml, name)
    raise AttributeError(f"module 'maxwell_mlx.core' has no attribute {name!r}")
