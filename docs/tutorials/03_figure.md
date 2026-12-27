# 03 · Publication figure / 生成论文图片

Use [the saved run](01_first.md) to draw the final signed field and a probe spectrum. No solver runs here.

使用[首次仿真](01_first.md)保存的数据生成双栏图。全程无需重算。

```python
import matplotlib.pyplot as plt
from maxwell_mlx import io, plotting

r = io.load("first-run")
fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
plotting.field(r, component="Ez", ax=axes[0])
plotting.spectrum(r, "out", ax=axes[1])
axes[1].set_xlim(0, 2.5)
fig.savefig("slab.pdf")
fig.savefig("slab.png", dpi=300)
plt.close(fig)
plotting.animate(r, "slab.gif")
```

Caption guide: specify the 0.04 µm spacing, εᵣ = 4, field time, probe index (75, 40) and Hann window. The right panel shows only the band 0–2.5 in 1/T. The GIF uses a fixed symmetric scale.

建议图注注明网格间距、相对介电常数、末场时刻、探针位置和窗函数。横纵坐标以 L 为单位，L = 1 微米。右图只显示 0–2.5 /T 频段。动画使用全片统一的对称色标。保存配置和原始数组可供复核。
