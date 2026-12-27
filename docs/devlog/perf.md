# PERF01–10 · 二维 TMz 性能与精度

2026-12-18 Codex，12eb05c 加开发增量。01–03 各 3232322，04–08 各 4343443，09–10 各 4343433，均 ≤65。保持原求解器默认行为。以下为实验入口的预设验证条件。

同机单进程独占计时，float32，记录冷启动、一次预热后五次同步墙钟中位数、MLX 峰值与进程 RSS。比较三分量末场拼接相对 L2，小于 1e-4，逐项检查有限性。逆向检查目标和梯度，重算与直接自动微分相对差 <1e-4，中心差分方向导数相对差 <2%。沿用建议目标，正向 3 倍、批量 3 倍、梯度内存减半，未达到分别报告。原代码基线为 FDTD2D.run 默认 compiled=True、eval_every=32。跨设备只列实测，不能据此比较框架优劣。

## PERF01、09 · 源码对照与 JAX 实测

- [BeamZ 72c8e11](https://github.com/beamzorg/beamz/blob/72c8e11dea34b3d9fd1458d8dfb9e7622f5536af/beamz/simulation/execute.py#L685) 以 scan 推进状态，分段 checkpoint 重放。[边界实现](https://github.com/beamzorg/beamz/blob/72c8e11dea34b3d9fd1458d8dfb9e7622f5536af/beamz/simulation/kernels.py#L208)按有效厚度压缩卷积记忆。
- [FDTDX a5131a0](https://github.com/ymahlau/fdtdx/blob/a5131a05681a82d91c5650d0852eb5a892efc9d1/src/fdtdx/fdtd/fdtd.py)提供可逆和检查点路径。[旋度实现](https://github.com/ymahlau/fdtdx/blob/a5131a05681a82d91c5650d0852eb5a892efc9d1/src/fdtdx/core/physics/curl.py#L227)先算全域旋度，再按边界对象切片校正。这里独立实现两个 Metal 阶段，将边界校正并入更新，每个方向只存两侧条带。现有 ReverseAdjointFDTD2D 保留。
- [统一测试](../../benchmarks/perf_jax.py)在临时环境用两仓库源码的旋度函数。JAX 0.12.1 CPU，jit + lax.scan，192×160，384 步，PEC，dx=dy=1，Courant 0.95，真空点电流，三分量末场回主机。BeamZ 使用转置后的二维 TM，FDTDX 用单层 z、补零和分量抽取，包含适配开销。JAX 用常量真空系数，MLX 保留空间系数数组。仅比较这个问题，不代表完整程序或 CUDA 性能。

| CPU 路径 | 首次 ms | 稳态中位 ms | 进程峰值 RSS MiB | 相对原 MLX GPU 末场 |
|---|---:|---:|---:|---:|
| MLX 原始 | 3113.59 | 24.15 | 70.0 | 0 |
| MLX 八步 | 48.58 | 22.96 | 70.3 | 0 |
| JAX 直接差分 | 215.97 | 10.98 | 193.2 | 8.57e-7 |
| BeamZ 旋度 | 144.70 | 33.94 | 282.8 | 8.57e-7 |
| FDTDX 旋度 | 140.82 | 45.04 | 457.2 | 8.57e-7 |

## PERF02–06、10 · 前向

[首轮数据](perf_data/initial.json)包括未通过的 Metal 版本和 MLX 多步消融。[最终数据](perf_data/final.json)只用精度修正后同轮的配对测试。[图表](perf_data/comparison.png)中加速比为原时间除以新时间，内存按 MLX 分配器峰值计算，非系统总占用。

Apple M3 16 GB、Python 3.13.2、MLX 0.32.5，原 solver2d.py SHA256 为 168de44f80e5ca95c207595392ef75a513d06487831d24a4ab6d83ad9ed09782。每组一个新进程，按顺序启动。计时从准备好的材料、网格、激励数组开始，含源数据传输、初态、推进、同步与取回 NumPy 三分量。排除导入、材料和计划构造、文件写入。首次调用含惰性编译与执行，磁盘缓存未清空，不能当作纯编译时间。其后五次取中位。MLX 每次清峰值再取六次最大值。RSS 使用 macOS ru_maxrss，包含导入和缓存。单机单轮结果会受温度及调度影响。

| 工况 | 原 ms | Metal ms | 加速 | 原→新 MLX MiB | 原→新 RSS MiB |
|---|---:|---:|---:|---:|---:|
| PEC | 24.50 | 13.99 | 1.75× | 16.6→10.6 | 75.4→71.5 |
| CPML | 20.85 | 13.68 | 1.52× | 30.3→11.8 | 75.5→71.4 |
| 四频独立激励 | 133.99 | 23.99 | 5.58× | 33.4→38.3 | 84.2→80.2 |
| EMC 四缝 | 81.85 | 45.27 | 1.81× | 107.0→38.5 | 97.4→90.5 |
| MZI 初版 | 2454.91 | 1350.38 | 1.82× | 335.4→144.4 | 162.5→152.4 |

五组 Ez、Hx、Hy 与本轮基线逐值一致。单工况未达到 3 倍，批量达到 3 倍但 MLX 峰值增加 14.7%。首轮单纯 mx.compile 八步展开使 PEC 从 24.78 降至 11.05 ms，CPML 从 18.04 升至 22.15 ms，MZI 从 3288 升至 3814 ms。时间步展开不能单独解决大网格开销。首版自定义 Metal 乘加融合在 CPML 和批量的衰减末场分别产生 1.633e-4、1.629e-4 差异。禁用乘加收缩后复测为零。最终 Metal 每次编译八步，每两块同步以限制峰值。纯 MLX 展开和自定义 Metal 均为显式可选路径。

CPML 和批量沿用 PEC 网格，边界 16 格。批量共享材料及点位，四种载频分别为基频的 1、1.1、1.2、1.3 倍，基线串行四次。EMC 用上轮四缝 PEC 掩膜，两条路径都置零金属节点的电场更新系数，321×321、640 步、0.25 mm、7.495 GHz。MZI 用冻结原版 40 nm、1312×250、三起伏、6144 步、1.5 µm 点激励。二者只复验时域推进末场，未重算稳态 SE、端口谱或实际优化循环。

## PERF07–08 · 分段反向传播

[实现](../../src/maxwell_mlx/fdtd/fast.py)对 PEC、单位磁导率、均匀方格、外加 Ez 增量，以最终 Ez 平方和为目标。128×96，εr=1.5，dx=1，dt=0.65。对照为相同方程直接 mx.value_and_grad。每 32 步保存状态，倒序重放块内 VJP 并累加材料梯度。该实验不替代已有的 CPML 边界重建伴随。

| 步数 | 直接→重算 ms | MLX MiB | 梯度相对差 | 独立方向差分相对误差 |
|---|---:|---:|---:|---:|
| 256 | 45.97→61.48 | 29.0→13.0 | 1.20e-7 | 5.84e-8 |
| 1024 | 191.38→275.61 | 99.0→15.8 | 7.82e-8 | 1.26e-6 |

[独立 NumPy float64 差分](perf_data/fd.json)用种子 42 的固定方向、步长 1e-4。每行依次为步数、差分、梯度内积、相对差。1024 步峰值降低 84.0%，耗时增加 44.0%，该证据限于测试步长和目标。

## 使用

原接口保持不变。以下为实验性单点 TMz 快速路径。输入为每步 Ez 增量，物理电流需先乘负的局部更新系数。Metal 仅正向，批量维为独立波形。多源、监测器、快照和 TEz 用原接口。

```python
import mlx.core as mx
from maxwell_mlx.core import YeeGrid2D
from maxwell_mlx.fdtd import FDTD2D
from maxwell_mlx.fdtd.fast import PointPlan

mx.set_default_device(mx.gpu)
sim = FDTD2D(YeeGrid2D(192, 160, 1.0, npml_x=16, npml_y=16))
plan = PointPlan(sim, (96, 80), engine="metal")
drive = mx.sin(mx.arange(384, dtype=mx.float32)[:, None] * 0.2)
ez, hx, hy = plan(drive)
mx.eval(ez, hx, hy)
```

## 复现步骤

开发版根目录，分别使用新目录。运行前核对 [BeamZ](https://github.com/beamzorg/beamz/tree/72c8e11dea34b3d9fd1458d8dfb9e7622f5536af) 与 [FDTDX](https://github.com/ymahlau/fdtdx/tree/a5131a05681a82d91c5650d0852eb5a892efc9d1) 源码版本，将 BEAMZ 和 FDTDX 指向各自仓库根目录。JAX 只用于可选对照，依赖快照针对本次 macOS arm64 环境。

```bash
py=.venv/bin/python
out=$(mktemp -d)
for c in pec pml batch emc mzi; do
  for e in base metal; do "$py" benchmarks/perf.py "$out" "$c" "$e" gpu; done
  if [ "$c" != batch ]; then "$py" benchmarks/perf.py "$out" "$c" mlx gpu; fi
done
for e in base mlx; do "$py" benchmarks/perf.py "$out" pec "$e" cpu; done
for n in 256 1024; do
  for span in 0 32; do "$py" benchmarks/perf_grad.py "$out" "$span" "$n"; done
done
"$py" benchmarks/perf_fd.py "$out"
"$py" -m venv "$out/jax"
"$out/jax/bin/python" -m pip install -r docs/devlog/perf_data/jax-requirements.txt
for e in jax beamz fdtdx; do
  PYTHONPATH="$BEAMZ:$FDTDX/src" "$out/jax/bin/python" benchmarks/perf_jax.py "$out" "$e"
done
"$py" benchmarks/perf_report.py "$out" "$out/../$(basename "$out")-report.json"
"$py" -I tools/verify.py cpu --report "$out/cpu-report.json"
"$py" -I tools/verify.py gpu --report "$out/gpu-report.json"
```

[测试](../../tests/test_perf.py)覆盖非方形、单轴吸收、薄层、异质有损材料、批量与非整块尾步。沙箱导入报 No Metal device available，本机 GPU 求和 523776。[CPU](perf_data/cpu.json)、[Metal](perf_data/gpu.json)各 174 通过，无跳过。pip check、Ruff 通过。开发源码 0.1.1，安装元数据 0.1.0.dev0，未做新包验收。首次 JAX 安装因沙箱 DNS 失败，本机在独立环境补齐。外部源码和临时环境不入库。下一项先诊断单工况吞吐和批量峰值，保留 EMC09 与 M63i 后续计划。
