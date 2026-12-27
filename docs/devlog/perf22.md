# PERF20–22 · 自适应提交与 Metal 缓冲复用

2026-12-18，Codex，12eb05c 加开发增量。各项按分段测量、窗口控制、缓冲复用和复验拆分，分别 4343433、4343443、4343443、4343433。基线为 PERF19 pipeline。沿用 5 轮各 40 对，每轮预热四对，至少 4 轮 P90 与 P90/P50 同时下降才判稳定改善。末场各分量相对 L2 <1e-4。独立进程正反序比较 macOS ru_maxrss，两轮同向才判断下降。

## 实现与范围

- PERF20 在 [求解器](../../src/maxwell_mlx/fdtd/solver2d.py) 和 [分块路径](../../src/maxwell_mlx/fdtd/tiled.py) 记录主机提交、显式等待、回传。FDTDResult2D.dispatch_stats 及 SimulationResult.performance["dispatch"] 可读。各阶段为主机墙钟，提交可与 GPU 执行重叠，等待时间不等于纯 GPU 耗时。
- PERF21 的 [原生队列](../../src/maxwell_mlx/fdtd/dispatch.m) 以 min(24, max(4, floor(6000000 / 网格点数))) 个时空块起步。串行队列最多两条命令缓冲在途，提交下一条后回收上一条。上一条 GPU 执行超过 12 ms 时窗口减半，低于 3 ms 时加倍，限制 4–128 块，尾块允许更短。只在一次求解内适配，不缓存其他工况的时延。
- PERF22 通过 [Python 接口](../../src/maxwell_mlx/fdtd/reuse.py) 复用原始 Metal 步进源码。七个状态各分配两份共享缓冲，交替读写直至结束。仅缓存最多八个编译上下文，材料、驱动和场缓冲不跨求解共享。最终版直接在主机打包短系数和驱动，避免原生计算前额外发起 MLX 乘法与堆叠。无可微接口变化。步数选用能整除总步数的最大融合深度，小网格上限四，大网格上限三。质数步数可能退回单步。
- 仅在 macOS 源码树构建，依赖 Apple 命令行工具。FDTD2D.run 或 Simulation 选择 `engine="reuse"`，限定编译型 Metal TMz、单个内部点源、无观测和快照。未构建时明确报错，默认 standard 和 auto 的选择规则不变。首次运行涉及着色器编译，未计入热态耗时。二进制仅本地生成。

## 测量方法

Apple M3 16 GB、Python 3.13.2、MLX 0.32.5、Float32，网格和激励见 [工作负载](../../benchmarks/perf.py)。PEC 和 CPML 为 192×160、384 步，MZI 为 1312×250、6144 步。以 [PERF19](perf19.md) 的 pipeline 为基线加上主机计时，使用 [同进程交替测量](../../benchmarks/perf22.py) 比较小网格。每轮预热四对，之后 40 对，五轮按 AB/BA 交替。含源准备和三分量回传，不含求解器构造与精度校验。独立进程按 pipeline 先和 reuse 先各跑一轮，小网格预热四次测 40 次，MZI 预热一次测五次。RSS 为 macOS 进程从启动至热测结束的历史峰值，含导入和预热。MLX 计数器看不到直接分配的 Metal 缓冲，分别记录，不能代替 RSS。

[试跑](perf22_data/trial/)使用初始窗口上限 24、400 万格点预算、2–8 ms 控制区间。[第一轮](perf22_data/first/)采用 48、600 万、3–12 ms，PEC 和 CPML 分别仅 1/5、3/5 轮通过。PEC 最大耗时 169.18 ms，其中显式等待 5.65 ms，无法将剩余时间归因于具体活动。最终版将初始上限调回 24，保留 600 万与 3–12 ms，并单列主机准备和上传。仅最终版本用于下表。三个阶段的历史数据均保留，不把不同轮次混合统计。

## 最终结果

[图表](perf22_data/comparison.png) · [PEC 逐次数据](perf22_data/pec-pipeline-reuse.json) · [CPML 逐次数据](perf22_data/pml-pipeline-reuse.json)

同一行均为 pipeline → reuse。小网格合并各 200 对，统计绝对耗时，稳定性通过数按轮单独判定。P99 只作补充观察，200 个样本的极端分位估计不稳定。

| 小网格 | P50 ms | P90 ms | P99 ms | 最大 ms | P90 与 P90/P50 同降 |
|---|---|---|---|---|---|
| PEC | 4.433 → 3.102 | 5.311 → 3.708 | 5.992 → 4.897 | 6.772 → 5.006 | 4/5，通过 |
| CPML | 5.021 → 3.540 | 5.486 → 3.915 | 7.933 → 7.996 | 10.079 → 9.301 | 3/5，未达标 |

| 中位耗时 ms | 提交 | 等待 | 回传 | reuse 准备 / 分配上传 |
|---|---|---|---|---|
| PEC | 1.416 → 0.066 | 2.627 → 2.797 | 0.010 → 0.045 | 0.029 / 0.098 |
| CPML | 1.454 → 0.069 | 3.178 → 3.225 | 0.009 → 0.047 | 0.043 / 0.108 |
| MZI 第一轮 | 55.54 → 4.50 | 471.81 → 609.20 | 0.411 → 0.318 | 0.213 / 0.665 |

小网格的主要收益来自减少主机提交。复用路径两个小网格通常发三条命令，每条 24–48 块。MZI 第一轮中位 114 条，14–18 块，等待增加抵消了提交收益。阶段中位数不可直接相加。第一轮异常长样本在最终版未复现，不能证明原因已消除。

| 进程峰值 RSS MiB | [先 pipeline](perf22_data/1/) | [先 reuse](perf22_data/2/) |
|---|---|---|
| PEC | 73.31 → 68.58 | 73.02 → 68.73 |
| CPML | 75.25 → 70.50 | 74.41 → 68.58 |
| MZI | 141.55 → 140.27 | 139.27 → 140.30 |

MZI 的 RSS 方向不一致，第一轮 P50 为 529.55 → 615.19 ms，第二轮 530.03 → 614.57 ms，均慢约 16%。不建议对 MZI 启用 reuse。PEC、CPML 及 MZI 复用路径的显式 Metal 分配分别约 1.25、1.51、13.80 MiB，不包括驱动或 MLX。三组 RSS 不宜按显式缓冲大小外推。

两条路径的 Ez、Hx、Hy 在 400 对小网格实验及两轮独立进程末场检查中逐元素相同，最大绝对差 0。独立进程的精度检查在 RSS 采样后各额外运行一次。共享步进方程，这一检查只验证实现一致性。新增测试覆盖单轴 CPML、非均匀有损介质、奇数步数、同形状切换材料、保存重跑和不支持组合。

## 复现

在源码根目录运行以下命令，报告目录须为新路径。JSON samples 的轴依次为轮、重复、路径和指标。指标依次为总 ms、MLX MiB、显式 Metal MiB、提交 ms、等待 ms、回传 ms、命令数、窗口最小块数、最大块数、主机准备 ms、分配上传 ms。后两列仅最终版本记录。不适用的阶段为 0，占位值不代表实测耗时。

```bash
sh tools/build_dispatch.sh
out=$(mktemp -d)
sh benchmarks/perf22.sh "$out/run"
.venv/bin/python benchmarks/perf22_plot.py "$out/run"
.venv/bin/python -I -m pip check
for d in cpu gpu; do
  .venv/bin/python -I tools/verify.py "$d" --report "$out/$d.json"
done
```

[串行脚本](../../benchmarks/perf22.sh) · [绘图脚本](../../benchmarks/perf22_plot.py) · [回归测试](../../tests/test_perf22.py)

沙箱导入报 No Metal device available，本机 GPU 求和为 523776。源码 0.1.1，安装元数据仍为 0.1.0.dev0，pip check 通过。最终 [CPU](perf22_data/cpu.json) 和 [Metal](perf22_data/gpu.json) 各 194 项通过，无跳过或失败。下一步用更多独立轮次分析 CPML P99 和 MZI GPU 等待，保留原始对照。
