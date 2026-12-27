import matplotlib

matplotlib.use("Agg")
import numpy as np
from PIL import Image

from maxwell_mlx import plotting as p
from maxwell_mlx.core import ContinuousWave, PointProbe2D, PointSource2D
from maxwell_mlx.simulation import RHS, Boundary, Grid, Simulation


def test_maps(tmp_path):
    g = Grid(16, 15, 0.1)
    r = Simulation(
        grid=g,
        boundary=Boundary("pec", 0, 0),
        sources=[PointSource2D(6, 6, ContinuousWave(1))],
        monitors=[PointProbe2D("p", 6, 6)],
    ).run(n_steps=6, snapshot_every=2)
    fig = p.summary(r)
    assert [ax.images[0].cmap.name for ax in fig.axes[:2]] == ["Greys", "RdBu_r"]
    assert p.energy(r).images[0].cmap.name == "inferno"
    path = tmp_path / "trace.gif"
    p.animate(r, path)
    with Image.open(path) as im:
        assert im.n_frames == 3
    q = Simulation(
        grid=g,
        solver="fdfd",
        boundary=Boundary("pml", 2, 2),
        sources=[RHS(np.ones((16, 15)))],
    ).run(frequency=0.7)
    for view, cmap in [("magnitude", "viridis"), ("phase", "twilight")]:
        ax = p.field(q, view=view)
        assert ax.images[0].cmap.name == cmap and "f =" in ax.get_title()
    p.plt.close("all")
