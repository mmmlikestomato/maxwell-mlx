# GUI16–20 · 监测、扫描与导出

2026-12-18 · Codex · 12eb05c 加开发增量。Apple M3 16 GB、Python 3.13.2、MLX 0.32.5、PySide6 Essentials 6.12.1。沿用 [GUI15 启动方法](gui15.md) 和独立 Metal 进程。

## 操作与交付

1. Open 打开[三柱工程](gui20_data/project.mxsim)。Probe 单击放置 P，A 和 B 单击放置两个法向为 +x 的截面。坐标保存为网格索引。重置监测器可恢复随网格自动定位。工程仍可读取旧版无监测器配置。
2. Run Metal 运行工程波长。底部切换时域与频域、功率与扫描。运行中每个时间步采样，按显示帧成批送达。时域图显示最近 1500 点，FFT 使用全部已到达样本。拖动回放只改变场图。修改参数前导出，编辑将清空结果。
3. 在右栏向下滚动，设置起止波长和点数（2–31）。Run λ sweep 先运行主波长，再按等间隔波长计算结构与匹配空域。场图、探针和功率时序始终对应主波长，扫描图逐点更新。Last 标记最后一个扫描点。暂停在下一次进程回执处生效。
4. Export data 选择父目录，程序在新目录写入工程、原始曲线和报告。停止后可导出已有样本，未完成的数据不能视为完整扫描。扫描当前只支持改变源波长。

[运行窗口](gui20_data/live.png) · [扫描窗口](gui20_data/sweep.png) · [图表 PNG](gui20_data/analysis.png) · [矢量 PDF](gui20_data/analysis.pdf)

[探针](gui20_data/probe.csv) · [频谱](gui20_data/fft.csv) · [截面功率](gui20_data/flux.csv) · [扫描功率和比值](gui20_data/ports.csv) · [数值核对](gui20_data/check.json)

## 采样和参考

- GUI16–17。P 采样 Ez(kΔt)，Δt 按工程长度单位 µm 转 fs。周期 Hann 窗单边 rFFT 除窗和，成对频点乘 2，DC 和偶数长度的 Nyquist 不翻倍。图中为峰值幅度，完整频率轴以 THz 写入 CSV。实时窗口为 1100 点，终图为 1400 点，频率分辨率随记录长度变化。
- GUI18。截面在 x=(i+½)Δx，剔除 CPML 与边缘节点。非磁性 TMz 用上一步 Ez 的 x 差分逐步重建 Hy，Ez 在相邻两点和相邻两步做四点平均，与 Hy 对齐至 (k−½)Δt。瞬时功率为 −Δy Σ Ez Hy。功率单位为归一化二维通量。后半程周期 Hann 加权提取源频复振幅，平均功率 P=−Δy Re Σ(Ez Hy*)/2。
- A 处先将结构与空域的复场相减，再取反向功率。R=−P差场,A / P空域,A。T_over_A=P结构,B / P空域,A。图中 T(air)=P结构,B / P空域,B。有限截面、点源扩散及侧向散射使这三项不满足简单的能量闭合关系。不可由 1−R−T 推断吸收，也不能直接解读为模式 S 参数。仅连续波、CPML、源在 A 左侧、物体在两截面之间且满足初步步数与采样检查时输出比值。其他工况仍可查看波形、FFT 和瞬时功率。
- GUI19–20。321×201、40 nm、16 格 CPML、三个 n=1.8 圆柱。P=(207,100)，A=102，B=225。1.00–1.40 µm 步长 0.05 µm。主波长 1.20 µm，1400 步仅抽取 140 帧，保留 1400 个探针样本和两路功率。FFT 主频 247.1 THz，理论源频 249.83 THz，频点间距约 7.97 THz。采样九点中 1.20 µm 的 T(air) 最高，不能定位连续极值。

## 验证

用 Qt 鼠标操作放置 P、A、B，运行扫描并抓取窗口。独立走标准 FDTD 全步快照，探针全序列相对 L2 为 0，末步两个截面与直接读取原生 Hy 的功率相对 L2 为 1.12e−7，均低于预设 1e−4。空域对自身 R=0、T(air)=1，直接 B/A 约 0.419。1.20 µm 的 1400 步 R=12.07%、T(air)=74.95%，2800 步分别为 11.75%、74.24%。仅单点时长敏感性检查，未复验网格收敛或全扫描稳态。长时记录、大网格刷新率及导出时 GUI 响应未作保证。

```sh
out=$(mktemp -d)
python3 benchmarks/check_analysis_gui.py "$out/capture"
python3 -I tools/verify.py cpu --report "$out/cpu.json"
python3 -I tools/verify.py gpu --report "$out/gpu.json"
```

[CPU](gui20_data/cpu.json) 和 [GPU](gui20_data/gpu.json) 各 243 通过，无跳过。新增测试覆盖奇偶长度 FFT、已知复场反射透射和监测器位置检查。重跑 `python3 benchmarks/check_studio.py "$out/regression"`，三柱、直导、PEC [回归数据](gui20_data/replay.json) 共 346 帧误差 0，恢复后接收速率 35.4、37.8、32.5 帧/s。macOS 启动时打印 IMKCFRunLoopWakeUpReliable 消息，未阻塞交互。下一项 GUI21 可编辑设计区。
