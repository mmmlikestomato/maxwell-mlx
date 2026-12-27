# PERF29–31 · CPML 长时间重复求解

2026-12-18，Codex，12eb05c 加开发增量。分段剖析、GPU 调度、主机缓冲与持续复验各 4343443。基线是 PERF28 resident。主工况 192×160、双轴各 16 格 CPML、384 步，0、1、3 个额外 CPU 工作者。各档 10000 对交替运行，分五块各 2000 对。P99.9 用全档统计，每块另计方向。各档 P99.9 总体下降且至少四块下降才判稳定改善，P90 和 P90/P50 同降另按 4/5 评估。增加 P99.9/P50、最坏值、分阶段耗时和 RSS 采样，独立进程正反序均下降才认定峰值改善。三分量相对 L2 各 <1e-4，不删异常样本。

## 实现与调用

[PERF29 计时](../../src/maxwell_mlx/fdtd/dispatch.m) 对 resident 和准备路径记录同一套主机分段与 Metal 命令时间。gpu_s 累加命令缓冲的 GPUEndTime − GPUStartTime。wait_s 是主机等待命令完成的墙钟，包含调度、执行、完成通知与线程恢复的影响。两者可能重叠，不能相加或将差值全归因于排队。各阶段未覆盖的 Python 包装、线程停顿和对象构造包含在外层墙钟中。

PERF30 在 [双格点内核](../../src/maxwell_mlx/fdtd/_pair.py) 中将同一线程组从 32×32 个线程改为 32×16，每线程在寄存器中更新 x 方向的两个相邻格点。块的覆盖范围与重叠区保持不变。组内只交换每对格点的外侧 Ez、Hy，y 向靠 SIMD 相邻线程交换。共享场数组合计 4 KiB，原 resident 为 8 KiB。仅当四个更新系数数组分别处处相等时用标量系数与双格点路径，非均匀材料保留原始 resident 步进。GPU 需要 32 线程 SIMD 组。每个计划使用独立队列，同一计划的并发调用串行化。

[初次试跑](perf31_data/trial_depth.json) 和 [双格点试跑](perf31_data/pair_depth.json) 各预热四次、测 120 次。列为总时间、GPU、主机准备、等待的中位数和总时间 P99，单位 ms。试跑覆盖 2、3、4、6、8 步融合，主工况选 4。该试跑不参与验收。

PERF31 的 [准备计划](../../src/maxwell_mlx/fdtd/prepared.py) 冻结网格、步数、点源位置和材料。首次推进将材料、CPML 系数和空间步长上传到独占工作区，此后刷新波形并清空初始状态。可预分配输出并复用。默认不传 out 时每次返回独立数组。显式复用时旧结果指向同一缓冲，若需保留必须复制。每次 run 是独立零场起算；连续百万步另用一次 run 完成。材料变化要重新准备计划。

在 Apple Silicon 源码树运行 `sh tools/build_dispatch.sh` 后使用。需要编译型 Metal TMz、内部单点源、只取末场。保留现有 Simulation、auto、RSS 预算和伴随路径，计划不参与 PERF28 自动选核或预算筛选。

```python
import mlx.core as mx
from maxwell_mlx.core import ContinuousWave, PointSource2D, YeeGrid2D
from maxwell_mlx.fdtd import FDTD2D

mx.set_default_device(mx.gpu)
grid = YeeGrid2D(192, 160, 1.0, npml_x=16, npml_y=16)
solver = FDTD2D(grid)
point = PointSource2D(96, 80, ContinuousWave(0.045))
plan = solver.prepare_point(point, 384)
out = plan.allocate()
for f in (0.045, 0.050):
    result = plan.run(waveform=ContinuousWave(f), out=out)
    print(f, result.final_fields["Ez"].max(), result.dispatch_stats)
```

## 验收口径

Apple M3 16 GB、Python 3.13.2、MLX 0.32.5、二维 Float32。主测试使用 PERF28 的高斯包络点激励。每档独立进程，额外 CPU 工作者反复计算内存块哈希。0 表示未主动加压，不代表设备空闲。每档预热 20 对，之后交替先后次序运行 10000 对。计时含波形处理、提交、同步和三个末场回传，不含计划创建、校验及数据归档。每档约十个样本位于 P99.9 以上，分块统计更稀疏。相同负载内比较，不能用不同档位的绝对值推断负载因果关系。

[基准入口](../../benchmarks/perf31.py) · [串行脚本](../../benchmarks/perf31.sh) · [图表](perf31_data/comparison.png)。每个 JSON 记录列名、每 500 次进程峰值、分位数和最慢十次的索引与各阶段。对应 NPZ 的 ms 轴为样本、路径、时间列，依次为墙钟、准备、分配与上传、提交、等待、GPU、回传。所有列单位为 ms。

## 持续重复求解

以下各列为 resident → 预分配输出的准备计划。

| 额外 CPU 工作者 | P50 ms | P90 ms | P99 ms | P99.9 ms | 最大 ms | P99.9 下降块数 | P90 与 P90/P50 同降 |
|---|---|---|---|---|---|---|---|
| [0](perf31_data/pair-0.json) | 3.338 → 2.770 | 6.248 → 4.935 | 9.646 → 8.165 | 12.023 → 10.444 | 21.726 → 38.066 | 4/5 | 4/5 |
| [1](perf31_data/pair-1.json) | 2.930 → 2.490 | 4.301 → 3.801 | 5.294 → 4.073 | 6.091 → 4.595 | 10.707 → 42.977 | 4/5 | 1/5 |
| [3](perf31_data/pair-3.json) | 3.017 → 2.548 | 4.463 → 3.860 | 9.074 → 7.484 | 13.983 → 12.064 | 77.639 → 63.318 | 4/5 | 1/5 |

| 额外 CPU 工作者 | 主机准备中位 ms | GPU 中位 ms | 显式等待中位 ms | P90/P50 | P99.9/P50 |
|---|---|---|---|---|---|
| 0 | 0.0572 → 0.0123 | 2.6092 → 2.2460 | 3.0130 → 2.5808 | 1.8716 → 1.7818 | 3.6018 → 3.7707 |
| 1 | 0.0437 → 0.0086 | 2.5415 → 2.2002 | 2.7687 → 2.4202 | 1.4677 → 1.5266 | 2.0784 → 1.8455 |
| 3 | 0.0567 → 0.0113 | 2.5425 → 2.2009 | 2.7889 → 2.4401 | 1.4796 → 1.5147 | 4.6355 → 4.7339 |

三档均有 4/5 块 P99.9 下降，整档降幅 13.1%、24.6%、13.7%。P90 和 P90/P50 同降仅 6/15 块，只有无额外加压的工况达到 4/5。准备计划的总体最慢一次为 63.318 ms，显式等待 63.023 ms，GPU 命令执行 2.212 ms。另两档最大值均上升。不能据此推断延迟上界，也不能仅凭等待与 GPU 时间差断言是某个调度器造成。相对波动仍需单独治理。

## 真实进程内存与单次长传播

独立进程各预热 20 次、再连续调用 3000 次，无额外 CPU 工作者。macOS ru_maxrss 从进程启动累计至最后一次测量，含模块加载、计划创建、编译、预热与采样数组，不含之后的压缩归档。每 500 次记录一次峰值。

| 运行顺序 | resident 峰值 MiB | 准备计划峰值 MiB | P50 ms | P99.9 ms |
|---|---:|---:|---|---|
| [先 resident](perf31_data/1/) | 68.94 | 68.16 | 2.961 → 2.575 | 5.583 → 5.130 |
| [先准备计划](perf31_data/2/) | 69.02 | 67.80 | 2.970 → 2.619 | 7.233 → 9.992 |

两次 RSS 分别降低约 0.78 和 1.22 MiB。准备计划在 500 到 3000 次间采样的历史峰值保持不变，不等于证明不存在泄漏。第二组独立进程的 P99.9 反向升高，3000 次的该分位只有约三个更慢样本，不能代替配对测试。三档配对进程各自的 RSS 在 2000 到 10000 对之间未继续增加。

[主机分配剖析](../../benchmarks/perf31_host.py) 单独预热 10 次，再用 tracemalloc 记录 200 次热态调用。resident 的可追踪峰值 430064 字节，计划独立分配输出时 380622 字节，重用 out 时 21830 字节，后者比基线少 94.9%。[原始记录](perf31_data/host.json)。不含计时前已分配的计划、输出及未被追踪的 Metal 等原生内存。该数值不表示整个进程减少 94.9%。

[连续波实验](../../benchmarks/perf31_long.py) 从静止场分别运行到 4096、65536、1048576 步，周期 32 步、前 256 步线性增幅，均在相同激励相位检查末场。最长一次准备计划跨 2048 条命令缓冲，不在命令间清零。百万步末场全部有限，最大 |Ez| 从 0.131022736 到 0.131022677。相对 4096 步，65536 步和百万步 Ez 相对 L2 变化为 1.649e-5、1.658e-5，包含物理瞬态与舍入影响，不等于数值真误差。三组终点及 30000 对计时样本的 Ez、Hx、Hy 均与 resident 逐元素一致，最大绝对差 0。[连续波原始数据](perf31_data/long.json)。仅验证上述激励及终点，未采样所有中间步，未检验空间收敛。

## 复现

在 macOS 源码目录运行，要求 Apple 命令行工具。预分配结果和计划在计时前建立，基线同样预先构造 FDTD2D。单次任务不保证因建立计划而加速。

```bash
sh tools/build_dispatch.sh
out=$(mktemp -d)
sh benchmarks/perf31.sh "$out/run"
.venv/bin/python benchmarks/perf31_long.py "$out/run"
.venv/bin/python benchmarks/perf31_host.py "$out/run"
.venv/bin/python benchmarks/perf31_plot.py "$out/run"
.venv/bin/python -I -m pip check
for d in cpu gpu; do
  .venv/bin/python -I tools/verify.py "$d" --report "$out/$d.json"
done
```

[绘图与分位复算](../../benchmarks/perf31_plot.py) · [输出缓冲、波形、材料和边界测试](../../tests/test_perf31.py)

沙箱导入报 No Metal device available，在本机同一解释器选择 GPU 求和 523776。源码 0.1.1，安装元数据仍为 0.1.0.dev0，pip check 通过。报告示例已运行。含 API 教程的 [CPU](perf31_data/cpu.json) 和 [Metal](perf31_data/gpu.json) 各 220 项通过，无跳过或失败。下一步拆分提交后的排队、完成通知与主机唤醒时间，复验有额外工作者时的相对波动和最大值。
