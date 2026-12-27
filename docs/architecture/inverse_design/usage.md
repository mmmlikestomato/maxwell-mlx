# 开发版逆向设计与频域扩展

使用当前源码及 dev 依赖。下面的示例优化一个标量，真实案例见[三案例脚本](../../../benchmarks/check_design.py)及[平板对照](../../../benchmarks/check_robust.py)。

```python
from maxwell_mlx import design as d

p = d.Problem("demo-v1", [0.4], lambda x: {"error": (x.item()-0.7)**2},
              [d.Goal("error")])
history = d.optimize(p, "ga", 24, seed=30)
best = min(history, key=d.rank)
print(best["x"], best["metrics"])
```

变量为一个有界数组，默认 [0,1]，binary=True 时必须全为 0 或 1。measure 返回具名标量，Goal(maximize=True) 对该量取负后除以 scale 乘 weight，多个目标相加。Limit 默认上界，lower=True 表示下界。rank 先按缩放后违反量之和，再按损失排序。pareto 取历史可行解中非支配子集，重复向量只保留首个。加权搜索不能保证覆盖整个前沿。

ga 使用最多八个精英。dbs 每步从最佳二值设计翻转一格。gd 使用 gradient(x) 给出的加权损失梯度，仅限盒约束。调用方在 MLX 内完成反传，显式梯度返回后才进入 NumPy。smooth_mask 对负内正外距离场做平滑投影。tiles 展开二值块。fabrication 仅筛查两轴短线段与间隙，并以设计域外为空生成一格形态扰动。conditions 返回状态、频率、留出标记和三维表，调用方须在优化前隔离留出数据。

checkpoint 指向新 JSON 文件，函数正常返回时写入全部轨迹。resume 指向可信旧文件，budget 包含已用次数。回调必须确定且无副作用，模型变化需更换问题名。没有进程崩溃自动恢复。历史内存随变量数和评价次数的乘积增长。

ports.port 输入全场、单截面相对介电率、归一频率、等距网格和起始面下标，返回正反向模幅。ports.scattering 对同一网格左入射返回 S11、S21。cell.debye、cell.operator 和 cell.solve 提供独立双周期频域计算，非共振条件使用。cell.slab 为法向一维约化。均采用正时间指数，频率与时间互为倒数。扩展尚未接入 Simulation 的配置归档。

## 复验

```bash
out=$(mktemp -d)
mkdir "$out/td"
cp docs/devlog/23_data/candidate.npy "$out/td/"
python -I benchmarks/check_examples.py > "$out/examples.json"
python -I examples/demux/diagnose.py "$out/td" validate
python -I benchmarks/check_design.py "$out" > "$out/result.json"
python -I benchmarks/check_robust.py > "$out/held.json"
python -I tools/verify.py cpu --report "$out/cpu.json"
python -I tools/verify.py gpu --report "$out/gpu.json"
```

解复用重算依赖真实 Metal 与本地实验数据。在[开发日志](../../devlog/30_inverse.md)中查看已保存的结果。
