"""2D Yee grid definition and optional SI <-> natural unit conversion helpers.

Internal convention:
    Normalized natural units with c0 = eps0 = mu0 = 1.
    If 1 simulation length unit equals ``length_unit_m`` meters (e.g., 1e-6 for um
    or 1e-3 for mm), then:
        - wavelength_sim = wavelength_m / length_unit_m
        - freq_sim = 1.0 / wavelength_sim = freq_hz * length_unit_m / C0
        - time_sim = time_s * C0 / length_unit_m
"""

from __future__ import annotations

import math
from dataclasses import dataclass

C0_SI = 299_792_458.0


@dataclass(frozen=True)
class UnitScale:
    """Bidirectional converter between SI units and normalized (c0=1) units."""

    length_unit_m: float = 1e-6  # Default: 1 sim unit = 1 micrometer

    def length_to_sim(self, meters: float) -> float:
        return meters / self.length_unit_m

    def length_to_si(self, sim_len: float) -> float:
        return sim_len * self.length_unit_m

    def freq_to_sim(self, hz: float) -> float:
        return hz * self.length_unit_m / C0_SI

    def freq_to_si(self, sim_freq: float) -> float:
        return sim_freq * C0_SI / self.length_unit_m

    def time_to_sim(self, seconds: float) -> float:
        return seconds * C0_SI / self.length_unit_m

    def time_to_si(self, sim_time: float) -> float:
        return sim_time * self.length_unit_m / C0_SI


@dataclass(frozen=True)
class YeeGrid2D:
    """Structured 2D staggered Yee grid.

    For a grid of shape ``(nx, ny)``, the physical domain bounded by the outer
    tangential-E boundary spans:
        Lx = (nx - 1) * dx,   Ly = (ny - 1) * dy.
    """

    nx: int
    ny: int
    dx: float
    dy: float | None = None
    courant: float = 0.95
    npml_x: int = 12
    npml_y: int = 12

    def __post_init__(self) -> None:
        if self.nx < 5 or self.ny < 5:
            raise ValueError(f"Grid too small: ({self.nx}, {self.ny}). Minimum is (5, 5).")
        if self.dx <= 0:
            raise ValueError(f"dx must be positive, got {self.dx}.")
        if self.dy is None:
            object.__setattr__(self, "dy", self.dx)
        elif self.dy <= 0:
            raise ValueError(f"dy must be positive, got {self.dy}.")
        if not (0.0 < self.courant < 1.0):
            raise ValueError(f"courant must be in (0, 1), got {self.courant}.")
        if self.npml_x < 0 or 2 * self.npml_x >= self.nx - 2:
            raise ValueError(f"Invalid npml_x={self.npml_x} for nx={self.nx}.")
        if self.npml_y < 0 or 2 * self.npml_y >= self.ny - 2:
            raise ValueError(f"Invalid npml_y={self.npml_y} for ny={self.ny}.")

    @property
    def dt(self) -> float:
        """CFL-stable time step in normalized units (c0 = 1)."""
        assert self.dy is not None
        return self.courant / math.sqrt(1.0 / (self.dx**2) + 1.0 / (self.dy**2))

    @property
    def lx(self) -> float:
        """Physical x-extent between outer PEC boundaries."""
        return (self.nx - 1) * self.dx

    @property
    def ly(self) -> float:
        """Physical y-extent between outer PEC boundaries."""
        assert self.dy is not None
        return (self.ny - 1) * self.dy

    @property
    def has_pml(self) -> bool:
        return self.npml_x > 0 or self.npml_y > 0

    @property
    def n_cells(self) -> int:
        return self.nx * self.ny

    def interior_slice(self) -> tuple[slice, slice]:
        """Slice covering the non-PML physical interior region."""
        ix0 = max(1, self.npml_x)
        ix1 = min(self.nx - 1, self.nx - 1 - self.npml_x)
        iy0 = max(1, self.npml_y)
        iy1 = min(self.ny - 1, self.ny - 1 - self.npml_y)
        return slice(ix0, ix1), slice(iy0, iy1)
