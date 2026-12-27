# PERF11–15 · Metal 时间分块、伴随和 Simulation

2026-12-18，Codex，12eb05c 加开发增量。重评 11–15 各 4343443（65）。沿用 PERF10 五个工况和精度门槛，三分量末场相对 L2 各 <1e-4，梯度相对差 <1e-4、方向差分 <2%。同机每后端独立进程，首次、随后五次同步墙钟中位数及 MLX 峰值、RSS。单工况按原 FDTD2D.run 的 3 倍分别判断，另列对上一轮 Metal，四工况峰值要求低于上一轮。保留失败结果。

## PERF11–13 · 调度与空间、时间分块

Apple M3 16 GB、Python 3.13.2、MLX 0.32.5，二维 TMz、Float32。[上一轮](perf.md)的原始路径、两次 Metal 调度的 PointPlan 和[新 TilePlan](../../src/maxwell_mlx/fdtd/tiled.py)在同一材料、时间步、点电流下串行计时。每行一次新进程，先记录首次调用，随后五次取中位。含源传输、初态、推进、同步及三分量回传，不含导入和构建求解器。完整 API 另计 Simulation.run 墙钟，包含内部求解器构造与结果封装。首调含惰性编译和执行，未清系统缓存。MLX 峰值是六次重置计数后的最大值，另列 macOS 进程峰值 RSS。两者统计口径不同。

每步两次全域内核调度改为每三或四步一次调度。以更新核心区一个格点为单位，旧实现仅电磁场读写就包括两阶段共约 13 个 float 的逻辑访问（磁场更新读取三个不同 E 和两个 H，写两个 H，电场更新读四个 H 和一个 E，写一个 E）。新内核先读三个分量，最后写三个分量。忽略边缘、材料和 CPML，按 32² 线程、每侧 r 格重叠估算，每格每步为 12×[(32/(32−2r))²+1]/r 字节。r=4 约 8.33 字节，r=3 约 10.06 字节。此为代码访存模型，未采集硬件 DRAM 计数器。每个线程组使用 12 KiB 共享场存储，边界卷积记忆由线程局部持有，两次屏障分别保护读 E、读 H，越界线程也参加同步。只写回核心区，尾块按剩余时间步缩小重叠。

[分块扫描](perf15_data/sweep.json)在四组小中网格各比较六个设置，MZI 比较三个。选用 32×32，格数不超过 65536 时融合四步，大网格融合三步。每八块编译一组，四组后同步，批量缩短至每四块同步。空间配置缓存只保留编译形状，材料、边界系数和驱动始终作为输入传入。另试小网格异步排队，PEC 的 MLX 峰值升至 36.9 MiB，未采用。计时顺序和系统负载会影响短任务，未做全设备性能承诺。

- PEC 与 CPML 均为 192×160、384 步，后者每轴 16 格吸收层。四工况为同材料同点位四种载频，原路径串行，两个 Metal 计划均批量。
- EMC 为 321×321、640 步、0.25 mm、四缝理想导体掩膜，沿用基准脚本显式置零掩膜上的更新系数。MZI 为冻结初版 1312×250、6144 步、40 nm、1.5 µm 点源。仅对照传播性能，未重做稳态 SE、端口谱或设计优化。
- [编译缓存改动前的正序](perf15_data/final.json)与[反序](perf15_data/reverse.json)在相同分块策略下对照。反序时 PEC 仅 1.25 倍，CPML 3.35 倍，EMC 4.64 倍，MZI 4.99 倍。保留[固定调度复查](perf15_data/locked.json)。小网格 PEC 的 3 倍收益不稳定。

## PERF14 · 原生伴随

[实现](../../src/maxwell_mlx/fdtd/metal_adjoint.py)对 PEC 正方格、单位磁导率、无损介质和与材料无关的外加 Ez 增量，求终态 Ez 平方和对 εr 的一阶导数。正向与块内回放采用 MLX，每 32 步保存状态。两个原生 Metal 内核逆序计算电场和磁场更新的转置，按相邻贡献聚合，避免并发写入。首版电场旋度转置符号错误导致非有限梯度，已修正并重新测试。当前不支持 CPML、源导数、任意目标函数或二阶自动微分。原始伴随接口保留。

| 步数 | 全量 AD / MLX 分段 / Metal 分段 ms | 同序 MLX 峰值 MiB | Metal 梯度相对差 | 独立有限差分误差 |
|---|---|---|---:|---:|
| 256 | 49.03 / 61.46 / 32.43 | 31.1 / 10.9 / 12.9 | 1.81e-7 | 1.04e-7 |
| 1024 | 197.46 / 281.49 / 123.38 | 99.7 / 16.4 / 16.3 | 1.28e-7 | 1.21e-6 |

[原始计时及误差](perf15_data/final.json)中 grad 后缀 0、32、32metal 分别代表上述三种方法。使用 [NumPy float64 独立差分](perf15_data/fd.json)，128×96，dt=0.65、dx=1，固定随机方向与步长 1e-4。

## PERF15 · 统一接口

在 [Simulation](../../src/maxwell_mlx/simulation.py) 中显式选用 backend="mlx-metal" 和 engine="tiled"，默认 standard 保持不变。要求 compiled=True，限 TMz 时域。CPU、TEz、频域等不支持的组合明确拒绝。单点源可融合时间，带监测器时额外导出块内每步 Ez，按块收集探针和顺序累加 DFT；多源、线源与单向模源保留逐步注入并使用单步 Metal 核。保存配置支持加载和重算。无监测单点路径使用内核固定同步节奏，其余路径保留 eval_every。四工况的批量入口是 TilePlan，Simulation.run 仍按一次仿真返回。

```python
from maxwell_mlx.core import ContinuousWave, PointProbe2D, PointSource2D
from maxwell_mlx.simulation import Grid, Simulation

sim = Simulation(
    grid=Grid(192, 160, 1.0),
    backend="mlx-metal",
    engine="tiled",
    sources=(PointSource2D(96, 80, ContinuousWave(0.045)),),
    monitors=(PointProbe2D("p", 60, 70),),
)
result = sim.run(n_steps=384, snapshot_every=64)
assert len(result.snapshots) == 6 and len(result.monitors["p"].values) == 384
```

## 最终验收

[图表](perf15_data/comparison.png) · [最终前向](perf15_data/release.json) · [最终完整 API](perf15_data/interface.json)。按最终代码统一复算，前序调参或复验的最好用时不替换此表。每组均检查未归一化的末场和所有导出的观测值。

| 任务 | 原始 / PERF10 / 新版 ms | 对原始 / 对 PERF10 加速 | 同序 MLX 峰值 MiB |
|---|---:|---:|---:|
| PEC | 30.25 / 13.97 / 5.63 | 5.38× / 2.48× | 16.6 / 10.9 / 15.5 |
| CPML | 19.15 / 15.33 / 6.92 | 2.77× / 2.22× | 33.4 / 9.8 / 17.0 |
| EMC | 79.72 / 44.39 / 23.71 | 3.36× / 1.87× | 107.0 / 35.9 / 71.8 |
| MZI | 2446.22 / 1389.10 / 596.23 | 4.10× / 2.33× | 335.4 / 87.9 / 163.3 |
| 四工况 | 187.22 / 25.34 / 20.41 | 9.17× / 1.24× | 33.4 / 32.0 / 16.3 |

五组最终 Ez、Hx、Hy 均逐值相同。单例 3 倍目标部分通过，CPML 未达到，PEC 存在跨轮波动。相对 PERF10，四工况 MLX 峰值降低 49.1%，进程峰值 RSS 从 79.8 到 80.2 MiB。单工况 MLX 峰值高于 PERF10，低于原始路径。首次调用可能更慢，例如 EMC 原始 97 ms、新版 181 ms。时域结果相符不代表空间离散收敛。

| Simulation.run | 原始 / 新版 ms | 加速 | 原始 / 新版 MLX MiB |
|---|---:|---:|---:|
| PEC | 14.56 / 6.05 | 2.41× | 16.6 / 13.3 |
| CPML | 19.14 / 7.12 | 2.69× | 33.4 / 17.4 |
| MZI | 2968.53 / 620.10 | 4.79× | 335.4 / 217.9 |
| CPML 加监测 | 42.43 / 14.07 | 3.02× | 72.3 / 11.0 |

API 用内置 GaussianPulse（正弦调制），前向基准用预采样余弦，两表分别配对。完整接口中的单点 CPML 监测案例有一个点探针、两频率 40 点 DFT 和六帧快照，含复数实虚部、探针与逐帧对照，最大绝对差为零。此前[逐步调度](perf15_data/public.json)只得到 0.97 倍，[增加按块记录和采样](perf15_data/monitors.json)后复测达到 3.32 倍，最终整套复算为 3.02 倍。

## 复现及交接

```bash
py=.venv/bin/python
out=$(mktemp -d)
mkdir "$out/forward" "$out/api" "$out/grad"
for c in pec pml batch emc mzi; do
  for e in base metal tiled; do
    "$py" benchmarks/perf.py "$out/forward" "$c" "$e" gpu
  done
done
for c in pec pml mon mzi; do
  for e in standard tiled; do "$py" benchmarks/perf_api.py "$out/api" "$c" "$e"; done
done
for n in 256 1024; do
  for span in 0 32; do "$py" benchmarks/perf_grad.py "$out/grad" "$span" "$n"; done
  "$py" benchmarks/perf_grad.py "$out/grad" 32 "$n" --metal
done
for mode in forward api grad; do
  "$py" benchmarks/perf_report.py "$out/$mode" "$out/$mode.json"
done
"$py" benchmarks/perf_fd.py "$out/grad" --metal
"$py" -I tools/verify.py cpu --report "$out/cpu.json"
"$py" -I tools/verify.py gpu --report "$out/gpu.json"
```

[新增测试](../../tests/test_perf15.py)覆盖非方形、不同材料重用、单轴与薄 CPML、尾块、多源、点线探针、保存重跑和异质材料梯度。沙箱 MLX 导入报 No Metal device available；本机 GPU 求和 523776。[CPU](perf15_data/cpu.json) 和 [Metal](perf15_data/gpu.json) 各 182 通过，无跳过或失败。CPU 环境执行设备拒绝与配置校验，Metal 环境执行实际内核。Ruff、pip check 和本页示例通过。共享环境源码 0.1.1，安装元数据仍 0.1.0.dev0，未做新包验收。独立复核待办。下一项针对小网格 CPML、PEC 的调度波动与单例峰值，保留 EMC09 和 M63i 路线。
