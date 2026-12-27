# PERF16–18 · 自动调度与 CPML 伴随

2026-12-18，Codex，12eb05c 加开发增量。16、17 各 4343433，18 分正反向与独立校验各 4343443，均 ≤65。预设末场和梯度相对 L2 各 <1e-4，独立中心差分方向导数相对差 <2%。沿用 PERF15 任务。小网格分别报告预热后的中位数、P90、P90/P50 和峰值，P90/P50 下降才认定相对波动改善。比较原求解器、PERF10、PERF15 与新策略，保留退化。调参与最终验收分开。

## PERF16–17 · 前向调度

在 Apple M3 16 GB、Python 3.13.2、MLX 0.32.5 上重算二维 Float32 TMz。使用 [自动选择规则](../../src/maxwell_mlx/policy.py)，默认仍为 standard。Simulation 与 FDTD2D.run 可传 `engine="auto"`。CPU、未编译、TEz 或少于 32 步走 standard。其余编译型 Metal TMz 在无观测的单点源上走 pipeline，有观测或其他源时沿用 tiled。32 步是保守经验阈值，未拟合所有芯片。Simulation 的 config 同时保留 engine 和 resolved_engine，重跑时重新选择。

PERF15 的单工况每组八块，每四组同步一次。新路径沿用 32×32 空间块、每块三或四步，每四块异步提交，提交后等待前一组，最多两组在途，末场同步后返回。该限制只作用于单工况，批量与观测路径保持原策略。预实验中单纯缩短同步间隔会增加等待时间。

[实测图](perf18_data/comparison.png) · [原始数据](perf18_data/) · [前向计时脚本](../../benchmarks/perf18.py)

每行每路径独立进程，场源、材料、网格沿用 [PERF10](../../benchmarks/perf.py)。base、tiled-api、auto 计 FDTD2D.run 含初态、源、推进、同步及三分量回传，不含构造求解器。PERF10 metal 使用预建 PointPlan。小网格和 EMC 预热三次后测 30 次，MZI 预热一次后测五次。MLX 峰值取逐次重置后的最大值，另列全进程 macOS RSS，两者不可相加。精度按 Ez、Hx、Hy 各自相对原始 standard 末场 L2 误差的最大值。

| 工况 | P50 ms 原版 / PERF10 / PERF15 / auto | P90 ms 15→auto | P90/P50 | MLX MiB | RSS MiB | 最大误差 |
|---|---|---|---|---|---|---|
| pec 首测 | 13.461 / 12.372 / 4.454 / 4.250 | 5.295 → 4.594 | 1.189 → 1.081 | 13.254 → 7.253 | 81.875 → 74.562 | 0.0 |
| pml 首测 | 34.683 / 13.936 / 5.166 / 4.856 | 6.088 → 5.216 | 1.178 → 1.074 | 17.831 → 8.644 | 79.969 → 71.656 | 0.0 |
| emc 首测 | 641.067 / 230.633 / 97.526 / 81.778 | 350.050 → 403.422 | 3.589 → 4.933 | 122.800 → 34.300 | 118.047 → 106.922 | 0.0 |
| pec 复测 | — / — / 4.397 / 4.086 | 4.447 → 4.469 | 1.011 → 1.094 | 13.254 → 6.128 | 81.406 → 72.641 | 0.0 |
| pml 复测 | — / — / 5.100 / 4.666 | 5.151 → 4.762 | 1.010 → 1.021 | 17.394 → 8.863 | 81.609 → 74.203 | 0.0 |
| emc 复测 | 114.751 / 43.658 / 20.849 / 19.002 | 20.901 → 19.932 | 1.002 → 1.049 | 63.800 → 33.987 | 121.516 → 106.562 | 0.0 |
| mzi 复测 | 3166.049 / 1237.156 / 582.384 / 578.600 | 610.216 → 615.824 | 1.048 → 1.064 | 152.790 → 83.040 | 158.797 → 166.109 | 0.0 |

PEC 和 CPML 均为 192×160、384 步，后者双轴各 16 格吸收层。首轮相对 PERF15 的 P90/P50 下降，交换顺序后两者均上升，PEC 反序 P90 增加约 0.02 ms。两轮中位数及 MLX 峰值均下降，波动改善未稳定复现。首测对原始 standard 加速 3.17、7.14 倍。末场误差 0 表示同精度实现一致，未检验空间离散误差。

EMC 为 321×321、640 步 PEC 掩膜，MZI 为 1312×250、6144 步点源传播。首轮 EMC 后系统负载异常升高，暂停未完成的 MZI，随后在独立目录调整顺序重测。EMC 两次相对波动均变大。MZI 中位数差不到 1%，P90 及 RSS 增加，MLX 分配峰值下降 45.7%。仅报告观测值，不据此判断整机内存或宣称普遍提速。未重算屏蔽效能与分波谱。

## PERF18 · CPML 离散伴随

[原生转置](../../src/maxwell_mlx/fdtd/cpml_adjoint.py)用两个 Metal 内核先转置电场更新，再转置磁场更新，包含四个卷积记忆变量。ReverseAdjointFDTD2D 的 engine 可设 metal 强制使用 GPU，auto 随设备选择，standard 保留 MLX VJP。仅替换反向步进，沿用无损非 PML 设计区的内部重建和材料梯度，未将整个伴随流程改成单个内核。

[梯度基准](../../benchmarks/perf18_grad.py)使用 128×96 网格、双轴 CPML 12/10、32×32 随机介质、双频复模式重叠，每 128 步检查点。每路径一进程，预热一次后取五次中位，峰值取五次最大值。JSON samples 和 median_s 四列依次为总秒数、前向秒数、反向秒数、MLX MiB。NumPy float64 独立推进共用 CPML 系数生成，随机方向中心差分 h=1e-4。

| 步数 | 反向 ms 标准→Metal | 全程 ms | MLX MiB | 梯度相对 L2 | 方向导数相对差 |
|---|---|---|---|---|---|
| 256 | 66.06 → 20.29 | 89.06 → 43.85 | 16.68 → 12.38 | 1.53e-7 | 8.79e-7 |
| 1024 | 199.00 → 80.22 | 281.07 → 166.79 | 17.90 → 13.83 | 2.00e-7 | 3.95e-7 |

## 复验

沙箱导入报 No Metal device available，在本机同一解释器选 GPU 求和 523776。源码 0.1.1，安装元数据仍为 0.1.0.dev0，pip check 通过。含 API 教程的 [CPU](perf18_data/cpu.json) 和 [Metal](perf18_data/gpu.json) 各 188 通过，零跳过。新增测试包括非均匀材料七状态转置、单轴吸收层、短步回退、快照和保存重跑。下一步配对交替多轮计时，重点检查 PEC 尾延迟、MZI 的 RSS 和异步队列深度。

```bash
py=.venv/bin/python
out=$(mktemp -d)
mkdir "$out/recheck"
for c in pec pml emc; do
  for e in base metal tiled-api auto; do "$py" benchmarks/perf18.py "$out" "$c" "$e"; done
done
for c in emc mzi; do
  for e in base auto tiled-api metal; do "$py" benchmarks/perf18.py "$out/recheck" "$c" "$e"; done
done
for c in pec pml; do
  cp "$out/$c-gpu-base.npz" "$out/recheck/"
  for e in auto tiled-api; do "$py" benchmarks/perf18.py "$out/recheck" "$c" "$e"; done
done
for n in 256 1024; do
  for e in standard metal; do "$py" benchmarks/perf18_grad.py "$out" "$e" "$n"; done
done
"$py" benchmarks/perf18_plot.py "$out"
"$py" -I -m pip check
for d in cpu gpu; do "$py" -I tools/verify.py "$d" --report "$out/$d.json"; done
```

[PERF19 配对复验与 MZI 独立进程数据](perf19.md)
