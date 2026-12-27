# PERF26–28 · RSS 预算、网格覆盖和 CPML 跨负载复验

2026-12-18，Codex，12eb05c 加开发增量。预算校验、独立进程校准、输入缓冲复用和跨负载复验各 4343443。基线为冻结的 PERF25 自动选择，未覆盖规格走 pipeline。预算为历史峰值 RSS 筛选，非系统强制上限。CPML 在不加负载和额外 1、3 个 CPU 计算进程下各 5 轮、每轮 200 对，P99 总体下降且至少 4 轮下降才判稳定改善，另列 P90 与 P90/P50 同降轮数。进程峰值按正反序两轮均下降才认定改善。要求三分量相对 L2 各 <1e-4。

## 设计

- **PERF26** 在 [选核策略](../../src/maxwell_mlx/policy.py) 中加入 `memory_budget_mib`。FDTD2D.run 与 Simulation 只接受 auto 的正有限 MiB 值。对本机匹配的候选按校准进程 RSS × 1.05 筛选，再取评分最低者。5% 为本次设定的经验余量。预算过低抛出 MemoryError，缺匹配校准、旧配置仅有速度结论、后端或观测条件不支持时抛出 ValueError。无预算继续支持 PERF25 配置及未命中回退。保存与重跑保留预算，重跑重新选核。
- 限定编译型 Metal TMz、内部单点源、末场、至少 32 步。键包括设备、平台、MLX、网格、双轴吸收层、步数与源位置。RSS 是独立 FDTD2D 进程的历史峰值，含导入和预热。用户进程已有内存、其他网格缓存、Simulation 封装及未来分配均可能影响实际 RSS。该参数不能保证进程硬上限，也不控制整机统一内存或 GPU 驱动峰值。
- **PERF27** 将 [校准](../../benchmarks/perf28.py) 从三个规格扩至七个。新增 96×80、128×128、256×192、320×256 四组 CPML，双轴厚度各为 8、12、16、20。除 MZI 外均为中心点源、384 步。原 PEC 和 CPML 均为 192×160，CPML 厚度 16。MZI 1312×250、厚度 24、6144 步、源位置 (40,60)。各候选独立启动，最多 65536 格比较 pipeline、stream、reuse、resident，更大网格不校准 resident。小网格按 25% P50 加 75% P99，较大网格按 80% P50 加 20% 等待中位数。[评分脚本](../../benchmarks/perf28_profile.py) 对主 CPML 取三档负载中的最高评分，不在生产求解中启动负载进程。其余网格只测不额外加压的情况。
- **PERF28** 在 [原生队列](../../src/maxwell_mlx/fdtd/dispatch.m) 复用状态和输入缓冲，材料、边界及激励每次重写，长度不同时重新分配。每个编译上下文独占借出，最多保留一套输入，单个输入缓存上限 1 MiB。首版只复用缓冲，在三档负载下 P99 下降轮数为 2、4、3，均未同时达到总体下降与轮数门槛。[中间版本](perf28_data/simd/) 测试 SIMD 相邻线程直接交换 y 向数据，减少一块共享数组。最终版在 [步进源码](../../src/maxwell_mlx/fdtd/tiled.py) 中同时预取 CPML 系数，内部使用恒等系数以减少循环分支。只在 resident 上开启，要求 32 线程 SIMD 组。最终重新校准五个变化的候选，其他候选沿用本轮初次独立进程样本。历史试验和新样本分开保留。

## 复验方法

Apple M3 16 GB、Python 3.13.2、MLX 0.32.5，二维 Float32。[旧配置](perf28_data/before.json) 与 [冻结配置](perf28_data/profile.json) 分离。[负载测试](../../benchmarks/perf28_check.py) 将 PERF25 stream 与 75 MiB 下的 auto 配对，交替先后次序。每档预热每轮四对、计时每轮 200 对，含源准备、推进和三分量回传。额外 CPU 工作者各循环计算 256 KiB 内存块的 SHA-256，结束时关闭管道并等待退出。0 表示不主动加压，不代表设备空闲。负载按进程数定义，未控制系统背景负载、频率或温度。只能在同一档内比较路径，不用档间绝对差推断 CPU 负载的因果关系。

[进程复验](../../benchmarks/perf28_check.sh) 正反序分别启动新进程。192×160 CPML 预热四次测 200 次，MZI 预热一次测五次，其他预热四次测 50 次。独立进程数字包括不同时间点的系统变化，尾延迟结论以配对数据为主。校准和复验的 loads 数组两列为总时间、显式等待时间（毫秒）。以 macOS ru_maxrss / 2²⁰ 记录当前进程在计时结束时的历史峰值，额外 CPU 工作者不计入。

## 七组独立进程实测

[校准数据](perf28_data/cal/) · [先测旧版](perf28_data/1/) · [先测新版](perf28_data/2/) · [图表](perf28_data/comparison.png)

| 网格 | 引擎，预算 MiB | 第一轮中位 ms | 第二轮中位 ms | 第一轮峰值 MiB | 第二轮峰值 MiB |
|---|---|---|---|---|---|
| 96×80 | pipeline → resident，75 | 3.540 → 1.586 | 3.512 → 1.390 | 68.73 → 66.39 | 69.02 → 66.34 |
| 128×128 | pipeline → stream，75 | 5.013 → 3.273 | 5.411 → 2.764 | 70.28 → 67.61 | 71.09 → 67.84 |
| 192×160 PEC | stream → resident，75 | 3.226 → 3.075 | 3.235 → 2.880 | 69.22 → 68.39 | 69.12 → 68.41 |
| 192×160 CPML | stream → resident，75 | 3.495 → 3.388 | 3.737 → 2.993 | 71.83 → 69.66 | 69.19 → 68.97 |
| 256×192 | pipeline → resident，75 | 5.885 → 4.533 | 5.719 → 5.093 | 79.31 → 70.89 | 79.84 → 70.94 |
| 320×256 | pipeline → reuse，82 | 9.777 → 10.061 | 8.905 → 9.432 | 90.11 → 75.56 | 80.97 → 75.52 |
| 1312×250 MZI | pipeline → pipeline，160 | 611.52 → 562.17 | 585.50 → 561.08 | 159.00 → 139.84 | 151.61 → 143.55 |

新路径 14 次独立进程测量均在指定预算内。预算为本次实验设置，未设为全局默认值。320×256 的 pipeline 估算需 95.17 MiB，reuse 需 79.28 MiB，受 82 MiB 筛选后选择后者，实测代价为慢 2.9% 和 5.9%。256×192 在不限制预算时选 reuse，预算 75 MiB 下改选 resident。MZI 两轮使用相同引擎，差异不应视作内核改进。独立进程中第一轮 192×160 CPML 的 200 次 P99 从 5.62 增至 14.22 ms，显示短测和不同时段仍可能出现尖峰。

## 跨负载配对

第一版仅复用输入的样本见 [首轮](perf28_data/first/)。最终版按 0、1、3 额外进程顺序运行，另以反序重新验证。以下均为 ms，前后数字为同轮同负载的两条路径。

| 顺序与额外进程 | P50 | P90 | P99 | 最大值 | P99 下降 | P90 与 P90/P50 同降 |
|---|---|---|---|---|---|---|
| [正序 +0](perf28_data/load-0.json) | 7.307 → 6.392 | 11.514 → 10.070 | 15.320 → 13.785 | 18.463 → 14.605 | 5/5 | 4/5 |
| [正序 +1](perf28_data/load-1.json) | 3.501 → 2.998 | 4.583 → 4.057 | 5.981 → 5.361 | 30.207 → 6.244 | 5/5 | 2/5 |
| [正序 +3](perf28_data/load-3.json) | 4.346 → 3.785 | 5.979 → 5.221 | 9.128 → 7.653 | 12.735 → 10.165 | 5/5 | 1/5 |
| [反序 +3](perf28_data/reverse/load-3.json) | 3.990 → 3.376 | 5.412 → 4.713 | 7.938 → 6.801 | 16.634 → 28.890 | 4/5 | 2/5 |
| [反序 +1](perf28_data/reverse/load-1.json) | 3.746 → 3.226 | 4.477 → 4.004 | 5.213 → 4.581 | 15.168 → 50.595 | 5/5 | 1/5 |
| [反序 +0](perf28_data/reverse/load-0.json) | 3.477 → 2.997 | 4.308 → 3.846 | 5.109 → 4.366 | 7.150 → 5.042 | 5/5 | 0/5 |

三档两种顺序的 P99 均达到总体下降及至少 4/5 轮下降的预设门槛，合计 29/30 轮下降。P90 和相对波动同时下降为 10/30 轮，未稳定达标。反序 +1 工作者的一次最大耗时升至 50.60 ms，不能将 P99 改善外推为最坏情况保障。图表上行为正序，下行为两次独立进程测量。

## 正确性与复现

最终 6000 对计时样本及预热对照的 Ez、Hx、Hy 逐元素一致。七组正反序独立进程分别核对最后一次末场，三分量最大绝对差 0。更换材料、波形、步数、缓冲重用、预算过低、无校准和保存重跑见 [新增测试](../../tests/test_perf28.py)。不据此推断连续方程或网格误差。沙箱内导入报 No Metal device available，本机 GPU 求和 523776。源码 0.1.1，安装元数据仍为 0.1.0.dev0，pip check 通过。含 API 教程的 [CPU](perf28_data/cpu.json) 和 [Metal](perf28_data/gpu.json) 各 212 通过，无跳过或失败。

从源码根目录运行，可为本机重新生成配置。重新校准会改变评分与候选，校准所需预算高于本机实验设定时需另设测试预算。旧配置仅适用于匹配的机器，跨设备复验应先在该设备执行 PERF25 校准。

```bash
sh tools/build_dispatch.sh
out=$(mktemp -d)
cp docs/devlog/perf28_data/before.json "$out/before.json"
sh benchmarks/perf28_cal.sh "$out/cal"
.venv/bin/python benchmarks/perf28_profile.py "$out"
export MAXWELL_MLX_PROFILE="$out/profile.json"
sh benchmarks/perf28_check.sh "$out"
mkdir "$out/reverse"
.venv/bin/python benchmarks/perf28_check.py "$out/reverse" --reverse
MPLBACKEND=Agg .venv/bin/python benchmarks/perf28_plot.py "$out"
.venv/bin/python -I -m pip check
for d in cpu gpu; do
  .venv/bin/python -I tools/verify.py "$d" --report "$out/$d.json"
done
```

[校准脚本](../../benchmarks/perf28_cal.sh) · [绘图脚本](../../benchmarks/perf28_plot.py)。本机已将最终 profile.json 放到忽略的源码目录，可直接使用 `engine="auto", memory_budget_mib=75` 运行匹配的主 CPML 工况。下一步记录 P99.9 尖峰的分阶段时间，单独处理系统调度、GPU 等待和主机分配波动。
