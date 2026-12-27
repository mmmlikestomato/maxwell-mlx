# v0.2 接口决议

Simulation 和 SimulationResult 已在开发源码中实现，T04–T06 已提供下述后处理接口。现有调用见[清单](current_state.md)。两个前向适配器只调用原内核。逆向设计和实验性尾部拟合保留专用入口。

## 已验证的前向调用

```python
import numpy as np
from maxwell_mlx.simulation import Simulation, Grid, Material, Region, Boundary, RHS
from maxwell_mlx.core import PointSource2D, GaussianPulse, PointProbe2D

g = Grid(nx=80, ny=64, dx=0.04)
mask = np.zeros((80, 64), dtype=bool)
mask[38:42, :] = True
slab = Region(mask, Material(eps_r=4))
td = Simulation(grid=g, geometry=(slab,), boundary=Boundary("cpml", 10, 10),
                sources=(PointSource2D(20, 32, GaussianPulse(1.0, 0.3)),),
                monitors=(PointProbe2D("p", 56, 32),))
r = td.run(n_steps=300, snapshot_every=10)
trace = r.monitors["p"].values
b = np.zeros(mask.shape, complex)
b[20, 32] = 1
fd = Simulation(grid=g, solver="fdfd", geometry=(slab,),
                boundary=Boundary("pml", 10, 10), sources=(RHS(b),))
ez = fd.run(frequency=1.0).fields["Ez"]
```

## T02 拥有 simulation.py 和 tests/test_simulation.py

- Grid(nx, ny, dx, dy=None, length_unit_m=1e-6) 含吸收层，dy 默认 dx。Material(eps_r=1, mu_r=1, sigma_e=0) 接受标量或节点图。Simulation 的 background 默认真空，geometry 默认空元组，Region(mask, material) 按顺序覆盖，布尔掩膜同节点形状，区域材料用标量。复制并冻结配置，拒绝非有限值、非正实 ε/μ 或负电导。复 ε 先走旧 FDFD。
- solver 默认 fdtd，polarization 默认 TMz。Boundary(kind, npml_x, npml_y) 每轴两端对称，默认时域 cpml、频域 pml，各 12 格。pec 为两轴零厚度（时域），频域无拉伸用 pml 和零厚度。验证剩余内部尺寸并调用原网格校验。默认使用原 CPMLParams 或频域三阶、目标反射 1e-8。
- backend 和 precision 默认按求解器解析。时域 mlx-cpu 或 mlx-metal，默认 mlx-cpu、float32，compiled=True、eval_every=32、source_mode="current"。明确选择并恢复原设备，Metal 不可用时报错。频域仅 scipy-cpu、complex128、TMz、μ=1、σ=0。拒绝静默降级。
- 时域 courant 默认 0.95，严格在 (0,1)，dt=courant/sqrt(dx⁻²+dy⁻²)。额外保守要求 courant² < min(ε) min(μ)，不接受独立 dt。sources、monitors 默认空元组，复用旧点/线源和 TMz 单向模源、PointProbe2D 和 LineDFTMonitor2D。按主场验证位置、切片、模剖面和 TMz 内点，拒绝重复名、空选择和超 Nyquist 频点。
- run(*, n_steps=None, snapshot_every=None, frequency=None) 每次从零开始。时域要求正整数步数，可选正整数快照间隔，禁止 frequency。频域仅接受正有限 frequency 和一个 RHS(values)，形状见[数据契约](data_model.md)，禁止时域选项及监测器。非法值或组合抛 ValueError，指出参数与允许范围。设备或分解失败保留原异常链并抛 RuntimeError。

## T03 拥有 result.py 和 tests/test_result.py

T02 的 run 在调用时局部导入 result.from_fdtd(raw, *, config, materials) 或 result.from_fdfd(raw, *, config, materials)，均返回 SimulationResult。raw 分别为 FDTDResult2D 和原复场数组。config 为只读映射，materials 为节点图映射，键见数据契约。T03 不导入 simulation。两种极化及频域单、多右端均由 tests/test_result.py 与旧解逐项对照。暂不修改根包导出。

T06 的 analysis.spectrum(r, name="p") 返回独立频率和复谱，analysis.energy(r) 须验证时空配准，缺样时报错。T04 的 plotting.field(r, component="Ez", view="real") 返回 Axes，plotting.animate(r, path) 需要快照。T05 的 io.save(r, path) 写新目录，io.load(path) 返回同一数据契约，缺数组时报明原因。分析、绘图、保存均显式调用，不修改原场。验收见[迁移计划](migration_plan.md)。

## 读取结果

上例中 trace 记录每步更新后的 Ez，横轴用 r.time，时间单位为 length_unit_m / c₀ 秒。r.snapshot_steps 对应第 0、10、…、290 步，用 r.time[r.snapshot_steps] 取帧时间。r.coordinates["Ez"] 依次为从左下角沿 +x、+y 递增的节点坐标。频域 ez 是复数，取 np.abs(ez) 看幅值。两例的源归一化不同，不能直接比较幅值。

当前统一入口支持 GaussianPulse 和 ContinuousWave。自定义波形继续使用 FDTD2D。切片使用非负下标与正步长。使用 backend="mlx-metal" 显式请求 GPU，运行时临时切换 MLX 默认设备并在退出时恢复，避免与其他线程并发切换。数组以只读视图交付。可微设计继续通过专用伴随、滤波和 VJP 入口完成。

## 分析、重绘与重算

接续上面的 td 和 r，输出目录必须尚不存在。

```python
from maxwell_mlx import analysis, io, plotting

f, amplitude = analysis.spectrum(r, "p")
path = io.save(r, "slab-run", summary=True, animation=True, report=True,
               metrics={"probe_peak": float(abs(trace).max())})
saved = io.load(path)
plotting.summary(saved).savefig("redrawn.png")
again = io.rerun(saved)
np.testing.assert_array_equal(again.fields["Ez"], saved.fields["Ez"])
```

- summary 默认展示材料、末场和首个可用探针的信号与单边幅度谱。structure、field、probe、spectrum、energy 接受 ax。复场 view 可选 real、imag、magnitude、phase，rhs 默认第 0 列。animate 使用全部帧的绝对峰值固定色标。
- 归档 1.0 总是保存材料、输入数组、末场与已有快照。监测器按需保存。metrics.json 和图文产物独立于原始结果。load 不执行仿真，rerun 使用归档中的最终材料分布、设备和参数重新求解。
- analysis.energy 和 power_flow 对无色散实场插值到单元中心及末次磁场时刻。TMz 要求保存倒数第二步 Ez，例如 td.run(n_steps=300, snapshot_every=2)。TEz 需传 previous_e，取同一配置少跑一步的 fields。界面附近为算术插值估计，积分时排除吸收层。单独的频域 Ez 不足以计算功率。phasor_flow 接受同位置的峰值复相量。
- spectrum 使用周期 Hann 或 boxcar，按窗和校正幅度。与在线 DFT 的时间积分量分开使用。reflection_transmission 输入已分离的非负功率，decibels 指明 power 或 amplitude。resonance 适合零基底单峰功率谱，sensitivity 使用中心差分，需另行检查步长收敛。
