# T01 现状清单

基准 12eb05c 加本地增量。下表编号对应[迁移验收](migration_plan.md)。脚本名相对 examples 或 benchmarks。库函数默认无绘图，脚本产生的图或汇总不能代替完整场记录。

|编号与入口（src/maxwell_mlx 下）|输入 → 原始结果|后处理、重复与兼容点|
|---|---|---|
|G core/grid.py、core/cpml.py、core/_tmz.py|UnitScale、YeeGrid2D、CPMLParams → dt、交错系数、step_tmz_cpml 的三场和四记忆量|05、06 和 MLX 共用方程，保留不同 pad 和精度|
|S core/sources.py、core/modes.py、core/monitors.py|GaussianPulse 或 ContinuousWave、点/线/单向模源、横截面 → 波形、模场与有效折射率、探针索引和 DFT 相位表|保留模方向、profile、二维切片及负指数|
|D fdtd/solver2d.py FDTD2D.run|网格、ε、μ、电导、源、步数 → FDTDResult2D 末场、探针、DFT、快照、耗时|TMz/TEz，PEC/CPML，保留 current/additive 与步号|
|A fdtd/adjoint2d.py ReverseAdjointFDTD2D.value_and_grad|TMz、双向 CPML、设计框、ModeOverlapObjective、ε、步数 → final_ez、overlaps、transmissions、grad_eps_design|边界重建、目标值与存储字节，源处理与 D 有重叠|
|O opt/filters.py density_to_eps|密度、锥核、投影阈值 → MLX 介电图|保留滤波投影梯度，binarization_metric 单独统计|
|F pngf/fdfd2d.py solve_tmz_fdfd|FDFDGrid2D、频率、ε、rhs → SciPy LU 复 Ez|保留稀疏算子复用、C 顺序和多右端|
|P pngf/engine.py、pngf/optimizers.py|DesignTileMap、背景、激励、读出、评分 → PNGFEngine2D 更新响应、output_gradients、run_pngf_dbs 的 DBSResult|保留试算与提交分离、刻蚀变体、搜索历史、全场复算|
|Q extrap/matrix_pencil.py|多通道序列、dt、频点、窗口 → extrapolate_dft 的极点、残量、直接与尾部 DFT|保留 extrapolate_dft_vjp、delayed_convergence_theory、秩和回退原因|
|V viz/fields.py、viz/export.py|场、材料、帧、掩膜 → plot_field_2d、save_wave_gif、SVG/GDS|保留坐标转置、色标、版图单位与层号|
|B _device.py 与各级 __init__.py|默认设备 → get_default_device、device_summary|保留现有导入路径和延迟导入|

|编号与脚本|输入 → 原始数据|分析与展示，需保留的差异|
|---|---|---|
|00_wave_scattering_demo.py|连续线源、介质圆柱 → 420 步 Ez、每 10 步快照|散射末场 PNG、GIF，无独立真空基准|
|01_waveguide_bend_fdtd.py|弯道密度、直导参考 → 模重叠、梯度、设计迭代|硬二值透射、重建内存 JSON、自绘优化 GIF 和总结图|
|02_splitter_pngf_robust.py|分束器背景、二值块 → 三种刻蚀响应与全解|最差透射、JSON、PNG、SVG/GDS，保留两套搜索|
|03_highq_cavity_extrap.py|有损 PEC 腔点脉冲、双极点模型 → 探针与合成信号|窗口梯度差分、陷波深度 JSON 和灵敏度图，保留两部分|
|04_wifi_apartment.py|户型、发射位、门状态 → 区域复 DFT 与可选帧|空气参考、相对 dB、选址和细化、JSON、平面图、动画和报告|
|05_radar_echo.py|脉冲、目标与空场 → 接收序列和帧|背景相减、峰距、材料对照、JSON 与帧图集，保留 NumPy 分支|
|06_phased_array_radar.py|阵列、延时、目标 → 分角记录、接收 NPZ、正向帧|延时求和、匹配滤波、峰表 JSON，tools/plot_phased_array_radar.py 重绘 PNG/GIF，保留断点|
|M bench_fdtd_m3.py|网格与步数 → NumPy/MLX 计时与物理误差|phase1_m3_fdtd.json，单独 NumPy 基准|
|N bench_adjoint_memory.py|网格、设计区、步数 → 全带与重建时间、内存|phase2_memory_wall.json，区分峰值与理论存储|
|C solver_comparison.py|封闭问题 → Meep、Ceviche 与本库对照数据|comparison 下误差与收敛记录，保留独立环境|
|W weak_mode_study.py|双模噪声、阈值 → 64 组导数|10_data/weak_mode.json，分别统计局部和物理误差|
|14 weak_mode_windows.py（本地）|配对种子、三窗口 → 768 行|14_data/windows.json，区分全体和四阶子集|
|15 weak_mode_factorial.py（本地）|起点 × 长度、新种子 → 1152 行|15_data/factorial.json，保留误放与漏掉计数|

历史复核脚本在 docs/devlog。07_data/edges.py 扫描阻尼、间隔与噪声，比较固定频率导数。08_data/cavity_check.py 从 99 格设计扰动独立计算 PEC 转置和频域参考。08_data/weak_probe.py 从弱信号和噪声统计 VJP 误差。三者保留 JSON 输出，无统一画图要求。check_examples.py 校验临时副本的指标和资产。tools/verify.py 与 tools/check_joss.py 属于验证和发行工具。

重复集中在网格掩膜、源与采样设置、DFT 归一化、计时和脚本自绘。先统一元数据和读取方式，保留应用的参考场、检测与评分定义。见[接口](api_design.md)和[数据](data_model.md)。
