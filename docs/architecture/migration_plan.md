# 迁移与 T08 基线

编号沿用[清单](current_state.md)。先交付[输入和输出适配器](api_design.md)，按[数据模型](data_model.md)锁定轴和精度。T04–06 完成后 T07 先做 00 真空对照（去掉圆柱）、00 原介质与 05，再做 06、04、F、02、01、03。所有旧入口、命令行和历史资产保留。

## 比较规则

同版本、设备、精度和参数下，纯包装前后用 array_equal 比较每个原始数组，形状、dtype、步号、名称和缺失项严格一致。保存加载也执行此规则。跨后端或独立参考用下表旧测试阈值，百分数差按百分点。记录最大绝对误差及相对二范数，参考为零只报绝对误差。无历史阈值的新比较先固定参考和预算，再跑候选。失败保留输入和日志，禁止事后改阈值。

|入口|去向、风险与验收|
|---|---|
|B、G、S、D|Simulation → from_fdtd。test_smoke.py、test_fdtd2d.py 加矩形网格两极化、首末步、二维 DFT 与直接求和、越界和 CFL 失败。检查设备恢复及无 MLX 的旧 CPU 导入路径。|
|F|Simulation → from_fdfd。单源与多列分别对照原 LU，逐列验证 C 序，防止右端轴与频率轴混淆。|
|A、O|保留 value_and_grad 和 MLX 滤波。test_adjoint2d.py 对全带梯度相对误差 <1e-5，内部源方向差分 <5e-4。另测密度投影链方向差分，防止提前转数组。|
|P|保留 engine 和 DBS，test_pngf.py 对照全解并验证试算不污染状态。|
|Q|保留拟合和显式 VJP。test_extrap.py 核对极点、解析尾项、有限差分与失败回退。|
|V、00|T04 接管场和动画。真空对照旧解，圆柱核对 42 帧与末场，检查转置和固定色标。保留版图导出。|
|01|仅包装参考前向和显示。100 轮、1050 步，硬二值 98.64±0.1%，重建存储按 check_examples.py 字节公式。|
|02|包装全解，保留搜索。最差透射 15.50、87.04 各容差 0.1 点，全解相对误差 <1e-9，SVG 精确、GDS 排除时间戳。|
|03|包装探针。九窗口梯度误差 <0.001，三种陷波 −3.86、−0.41、−0.44 dB 各 ±0.05 dB。|
|04|区域监测器接新接口，保留空气基准与自绘。test_wifi_monitor.py 快照对在线谱相对误差 <1e-5。|
|05|包装 MLX，保留空场相减和峰规则。test_radar_echo.py 两路径相对误差 <1e-3，核查双峰合并。|
|06|包装每角 MLX，保留波束形成和重绘。test_phased_array_radar.py 重放 19×1830×16，三峰距离误差 ≤0.11 m，历史后端记录相对差 <2e-6。共享步进不能独立证明物理正确。|
|M、N|原脚本隔离副本运行。独占同一芯片，固定网格、步数、精度、后端和计时范围，预热一次、同步求值、各重复五次，列中位数、范围、峰值和理论字节。超基线波动先调查。|
|C|保留 [Meep/Ceviche 协议](../../benchmarks/comparison/README.md)，test_solver_comparison.py 检查收敛趋势。封闭边界证据不外推至 CPML 或生产伴随。|
|W、14、15|保留脚本及 test_weak_mode_windows.py，按 [14](../devlog/14_weak_mode_windows.md) 和 [15](../devlog/15_weak_mode_factorial.md) 隔离复跑。同环境 cmp，跨环境分列秩、回退、拟合差分和无噪声物理误差。2% 仅是研究分组，嵌套窗口一致性不得用作通过条件。|
|edges.py、cavity_check.py、weak_probe.py|保留历史脚本，隔离重放固定频点、独立转置和弱模噪声诊断，勿替换独立参考。|

## 分开保存历史证据

- [v0.1.1](https://github.com/mmmlikestomato/maxwell-mlx/releases/tag/v0.1.1) 12eb05c，M3、Python 3.13.2、MLX 0.32.5，源码包 CPU 和 Metal 各 58 项含教程，无跳过。00–06 已运行，04 未复跑动画与可选审计。00–03 阈值取自 [check_examples.py](../../benchmarks/check_examples.py)。W 为 64 组。
- 同一 HEAD 的本地增量含 weak_mode_study.py 改动、14/15 脚本、测试、数据和清单文档。历史 CPU/GPU 日志分别为 14 各 60 通过，15 各 62 通过。14 有 151/768 降秩、25 回退，15 有 39/1152 降秩、28 回退。两组尚未独立复核，不计入发行包。
- 后续阶段用独立环境核对源码与安装版本，显式 GPU 求和 523776 后执行以下命令。04–06 按[示例说明](../../examples/README.md)分开标记重放与重算。T05 后增加新进程加载、断开求解器重绘、重跑比较。保留每项通过、失败与跳过原因。

```bash
out=$(mktemp -d)
python -I -m pip check
python -I tools/verify.py cpu --report "$out/cpu.json"
python -I tools/verify.py gpu --report "$out/gpu.json"
python -I benchmarks/check_examples.py > "$out/examples.json"
```
