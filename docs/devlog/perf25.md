# PERF23–25 · CPML 尾延迟、MZI 等待与实测选核

2026-12-18，Codex，12eb05c 加开发增量。各项按窗口实验、等待对照、校准选择与独立验收拆分，各 4343443。以 PERF22 reuse 为优化前，pipeline 为原自动策略。先校准再冻结选择。CPML 五轮各 200 对，P99 总体下降且至少四轮下降才判稳定改善，另保留 P90 与 P90/P50 同降 4/5 门槛。MZI 同时看等待和总时间。正反序独立进程两轮 RSS 同降才认定改善。各分量相对 L2 <1e-4。

## 设计与测量

Apple M3 16 GB、macOS 27.2、Python 3.13.2、MLX 0.32.5、二维 TMz Float32。复用 [PERF22](perf22.md) 的工作负载和计时字段。校准、配对验证和进程内存测量分开串行执行。[对比图](perf25_data/comparison.png) 以 PERF22 的显式 reuse 为基线，同时保留原 auto 选中的 pipeline 数据。

- PERF23 在 [Metal 队列](../../src/maxwell_mlx/fdtd/dispatch.m) 增加 stream。小网格共享同一编译上下文时，成功结束后归还两组状态缓冲区，下次独占取用、清零输入状态、使用新的材料和波形。并发取不到空闲组时单独分配。每个上下文最多保留一组双缓冲，编译缓存上限八个。192×160、384 步将 96 个融合块一次提交，减少主机唤醒。更长任务仍按 GPU 时间调整窗口。
- PERF24 在 [原生入口](../../src/maxwell_mlx/fdtd/reuse.py) 比较四步融合及 1200 万格点的初始窗口预算。MZI 上 stream 没有稳定胜过 pipeline，因此按实测分流。显式等待是主机阻塞墙钟，包含调度影响，不等于 GPU 纯执行时间。
- PERF25 使用 [离线校准](../../benchmarks/perf25.py) 选择热态速度。每个候选预热两次并核对三分量。轮换三条路径的次序。小网格每路径 300 次，以 25% P50 加 75% P99 评分。MZI 每路径六次，以 80% 总时间中位数加 20% 等待中位数评分。取最小值，不用 RSS 评分。第一次校准脚本预热引用未初始化，修复后重新运行，未采用失败数据。
- [自动选核](../../src/maxwell_mlx/policy.py) 按设备、平台、MLX 版本、配置版本、网格长宽、双轴吸收层厚度、步数和点源位置匹配。仅对编译型 Metal TMz、至少 32 步、单点无观测的 auto 请求使用。未匹配、缺库或配置无效时沿用 pipeline。多源、监测器、CPU 和显式引擎保留原规则。材料与波形不参与性能键，按每次实际输入重新计算。配置不随发行包分发，升级后应重新构建及校准。

[PEC 校准](perf25_data/cal-pec.json)、[CPML 校准](perf25_data/cal-pml.json) 选中 stream，[MZI 校准](perf25_data/cal-mzi.json) 选中 pipeline。[冻结配置](perf25_data/profile.json) 已在本机源码树启用。校准仅包含这三种规格，其他规格不在第一次调用时隐式计时。

## CPML 独立配对结果

192×160、双轴各 16 格 CPML、384 步。每条基线单独运行五轮，每轮四对预热、200 对交替实测。下表均为毫秒。每个分位数按同组 1000 对计算。两行运行时段不同。

| 基线 → auto | P50 | P90 | P99 | 最大值 | P99 下降轮数 | P90 与 P90/P50 同降 |
|---|---|---|---|---|---|---|
| [reuse](perf25_data/pml-reuse-auto.json) | 3.643 → 3.554 | 5.011 → 4.738 | 6.727 → 6.297 | 7.945 → 7.651 | 4/5 | 2/5 |
| [pipeline](perf25_data/pml-pipeline-auto.json) | 5.282 → 3.599 | 7.918 → 5.022 | 13.608 → 7.753 | 27.951 → 11.455 | 5/5 | 3/5 |

相对 reuse，P99 下降 6.4%，达到预设 P99 门槛。第五轮从 5.624 增到 6.195 ms。原相对波动门槛未达标。相对旧 auto，另一组 P99 下降 43.0%。这些数据不保证不同系统负载下的最坏延迟。

## MZI 速度与真实内存

1312×250、6144 步、双轴各 24 格 CPML。各进程预热一次后测七次。下表列出总耗时与显式等待的中位数，单位 ms。独立进程中先测 stream，再按 [第一轮](perf25_data/1/) reuse、pipeline、auto 和 [第二轮](perf25_data/2/) auto、pipeline、reuse 运行。

| 路径 | 第一轮总耗时 / 等待 | 第二轮总耗时 / 等待 |
|---|---|---|
| reuse | 630.07 / 623.94 | 685.46 / 674.79 |
| stream | 602.80 / 596.55 | 687.40 / 667.28 |
| pipeline | 584.59 / 416.16 | 623.18 / 434.04 |
| auto | 577.34 / 381.11 | 580.29 / 430.89 |

相对 reuse，自动分流后等待下降 38.9% 和 36.1%，总耗时下降 8.4% 和 15.3%。auto 和 pipeline 在该工况执行相同的步进，二者的时间差不能归为新内核加速。

macOS ru_maxrss 从进程启动记录至计时结束，含导入和预热。PEC、CPML 独立进程各预热四次、测 200 次。以下为 MiB，不与 MLX 分配计数相加。

| 工况 | 第一轮 reuse / pipeline / auto | 第二轮 reuse / pipeline / auto |
|---|---|---|
| PEC | 70.19 / 74.66 / 68.91 | 68.45 / 74.77 / 68.97 |
| CPML | 68.63 / 75.47 / 69.05 | 73.64 / 75.09 / 69.02 |
| MZI | 139.92 / 152.02 / 143.09 | 143.81 / 158.19 / 150.77 |

小网格相对旧自动路径两轮 RSS 都下降，相对 reuse 方向不一致。MZI 相对 reuse 增加 3.17 和 6.95 MiB。内存优先时可显式选 reuse。

## 精度与复现

所有 2000 对 CPML 实测及预热逐元素核对 Ez、Hx、Hy。独立进程在 RSS 采样后各追加一次末场核对，同组首路径为参考。三分量最大绝对差均为 0。该比较检验同一物理离散下的实现一致性，不验证网格收敛。JSON 逐次指标沿用 PERF22，校准数组两列为总 ms、等待 ms。

```bash
sh tools/build_dispatch.sh
out=$(mktemp -d)
.venv/bin/python benchmarks/perf25.py "$out"
export MAXWELL_MLX_PROFILE="$out/profile.json"
sh benchmarks/perf25.sh "$out"
.venv/bin/python benchmarks/perf25_plot.py "$out"
.venv/bin/python -I -m pip check
for d in cpu gpu; do
  .venv/bin/python -I tools/verify.py "$d" --report "$out/$d.json"
done
```

[串行复验](../../benchmarks/perf25.sh) · [计时入口](../../benchmarks/perf25_check.py) · [新增测试](../../tests/test_perf25.py) · [绘图脚本](../../benchmarks/perf25_plot.py)

沙箱内导入报 No Metal device available，在本机同解释器选择 GPU 求和 523776。源码 0.1.1，安装元数据仍为 0.1.0.dev0，pip check 通过。含 API 教程的 [CPU](perf25_data/cpu.json) 和 [Metal](perf25_data/gpu.json) 各 204 通过，零跳过和失败。下一步增加内存预算选项，验证更多网格及不同负载下的 CPML 相对波动。
