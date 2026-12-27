# 01 · First pulse / 第一次仿真

Use the development checkout on Apple Silicon with Python 3.11+. Install from its root with `python -m pip install ".[dev]"` in a fresh virtual environment. Run the Python blocks in order in the same working directory. Each tutorial can start a new interpreter.

请先按[中文安装说明](../../README_zh.md)安装当前开发源码。依次复制三篇中的 Python 代码，在同一工作目录运行。每篇都可以重启解释器。输出目录已存在时换一个新工作目录。

A point source launches a pulse toward a dielectric slab. The point probe sits beyond it. Each grid step spans 0.04 µm. TMz means the electric field points out of the plane.

点源在左侧激发脉冲，探针在介质板右侧。网格间距为 0.04 微米，TMz 的电场垂直于平面。默认使用 MLX CPU，设置 backend="mlx-metal" 可选择 GPU。

```python
import numpy as np
from maxwell_mlx import io
from maxwell_mlx.core import GaussianPulse, PointProbe2D, PointSource2D
from maxwell_mlx.simulation import Grid, Material, Region, Simulation

mask = np.zeros((100, 80), dtype=bool)
mask[47:53, :] = True
sim = Simulation(
    grid=Grid(100, 80, 0.04),
    geometry=(Region(mask, Material(eps_r=4)),),
    sources=(PointSource2D(25, 40, GaussianPulse(1.0, 0.5)),),
    monitors=(PointProbe2D("out", 75, 40),),
)
r = sim.run(n_steps=400, snapshot_every=10)
signal = r.monitors["out"].values
peak = int(np.argmax(abs(signal)))
assert np.isfinite(signal).all() and abs(signal[peak]) > 0
print(f"Peak |Ez| beyond slab = {abs(signal[peak]):.6g} a.u. at sample {peak}")
io.save(r, "first-run", summary=True)
```

Open first-run/summary.png. A nonzero trace shows the field reached the far side. The peak time includes the source delay. Transmission requires a separate incident reference.

打开 first-run/summary.png。非零波形说明板后探针接收到了场。峰值时刻包含激励延迟，求透射率还需要入射参考。下一步 [Read the data / 解读数据](02_data.md)。
