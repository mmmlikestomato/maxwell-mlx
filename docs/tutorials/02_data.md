# 02 · Read the data / 解读物理数据

Start with [the first run](01_first.md). Loading reads the saved arrays. The last line checks a separate solve on the same backend.

先完成[首次仿真](01_first.md)。加载只读取数组，最后另行重算并比较相同后端下的结果。

```python
import numpy as np
from maxwell_mlx import analysis, io

r = io.load("first-run")
for key, field in r.fields.items():
    print(key, field.shape, field.dtype)
f, spectrum = analysis.spectrum(r, "out")
print("Strongest bin [1/T]", f[np.argmax(abs(spectrum))])
print("Frame times [T]", r.time[r.snapshot_steps[:3]])
again = io.rerun(r)
np.testing.assert_array_equal(again.monitors["out"].values, r.monitors["out"].values)
```

Ez has 100 × 80 nodes. Hx and Hy live on edges, each half a time step behind Ez. The default Hann spectrum reports peak amplitude with coherent gain correction. A short record limits frequency resolution.

Ez 在节点上，Hx 和 Hy 在相邻节点间，时间落后半步。频谱使用周期 Hann 窗并校正幅度。T 为一微米除以真空光速，频率乘以 299792458 / 1e-6 可换成 Hz。峰所在频格取决于记录长度。每十步保存一次的快照不足以配准末步能量，详见[采样约定](../architecture/data_model.md)。

Next / 下一步 [Publication figure / 论文图片](03_figure.md)。
