"""Preserve the legacy examples' grid, device and units at the forward API boundary."""

from .simulation import Boundary, Grid, Material, Simulation


def time_domain(grid, eps, sources, *, sigma=0.0, monitors=(), length_unit_m=1e-6):
    import mlx.core as mx

    return Simulation(
        grid=Grid(grid.nx, grid.ny, grid.dx, grid.dy, length_unit_m),
        boundary=Boundary("cpml" if grid.has_pml else "pec", grid.npml_x, grid.npml_y),
        background=Material(eps_r=eps, sigma_e=sigma),
        courant=grid.courant,
        sources=sources,
        monitors=monitors,
        backend="mlx-metal" if mx.default_device() == mx.gpu else "mlx-cpu",
    )
