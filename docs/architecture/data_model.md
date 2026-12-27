# SimulationResult 数据契约 1.0

配合[接口](api_design.md)。坐标与时间轴为 float64，长度单位 L=length_unit_m 米，时间单位 T=L/c₀ 秒，频率单位 1/T，角频率另乘 2π。相对 ε、μ 无量纲，电导使用归一化系数（σ dt/ε 无量纲），场为任意单位。原点在左下节点，x 向右、y 向上，数组按 x,y 排列，显示时转置。X=nx，Y=ny，范围到 (X−1)dx、(Y−1)dy，含吸收层。

## 原始数组

fields 为分量名到数组的只读映射。coordinates 同键，每项为 (x,y) 两个一维向量，以 (i+偏移)dx、(j+偏移)dy 构造。时域仅返回本极化的三个末场，均 float32。

|极化|分量|形状|偏移（格）|
|---|---|---|---|
|TMz|Ez|X,Y|0,0|
|TMz|Hx|X,Y−1|0,½|
|TMz|Hy|X−1,Y|½,0|
|TEz|Hz|X−1,Y−1|½,½|
|TEz|Ex|X−1,Y|½,0|
|TEz|Ey|X,Y−1|0,½|

- 时域 time[k]=k dt，k=0…N−1，N=n_steps。沿用更新和注入后读取主场的旧步号与相位原点，首个样本不是初始零场。metadata.field_time_offsets 以步为单位，主场 0，TMz 的 H 为 −½，TEz 的 E 为 +½。末场时间为 time[-1] 加偏移乘 dt。不得直接相乘计算瞬时功率。
- frequency 在时域为 None。monitors[name] 有 kind、component、selection、values、frequency。probe 使用整数对，values 为 (N,) float64，frequency=None。dft 的 selection 为两轴索引，整数消轴，切片保轴，values 为 (F,*选区形状) complex128，frequency 为独立 (F,) 向量。累积为 Σu[k] exp(−2πif k dt) dt，单位场乘 T，无窗或幅值修正。旧探针和 DFT 输出扩宽不增加内部 float32 精度。
- snapshots 为主场二维数组序列，snapshot_steps 为 int64 (S,)，从 0 每隔指定步数采样，时间用 time[snapshot_steps]。默认两者为空。空间成本为末场 O(XY)、快照 O(SXY)、每探针 O(N)、每 DFT O(F×选区大小)，另计相位表 O(NF)。避免重复堆叠和默认存储全场历史。
- 频域 time=None，frequency=[f]，仅 Ez，偏移 (0,0)，complex128。rhs 为 (X,Y) 或 (XY,) 时结果 (X,Y)，(XY,R) 时为 (X,Y,R)，最后一轴为右端编号。展平 iY+j。保留原算子相位，不自动转换为时域幅值。monitors 为空。
- 不适用标量用 None，空集合表示未请求，缺少分量不补零。材料 materials 以 eps_r、mu_r、sigma_e 映射到 (X,Y) float64 节点图。config 固定键 grid（nx,ny,dx,dy,length_unit_m）、solver、polarization、boundary（kind,npml_x,npml_y）、backend、precision、sources、monitors、courant、compiled、eval_every、source_mode、n_steps、snapshot_every、frequency、dt，均用解析值，不适用置 None。源与监测器为带 type 和原参数名的记录序列，切片编码 start/stop/step，材料图保存覆盖后的值。
- metadata 记录 format_version、软件/Git/Python/MLX 版本、设备、实际后端、种子、field_time_offsets、单位和采样约定。performance 的 wall_time_s 和 throughput_mcells_s 取自旧时域结果（末次同步后结束），频域无记录则 None。分析谱、能量和应用峰表另存。A 的设计区梯度、P 的复响应、Q 的残量 (极点,通道) 和完成谱 (频点,通道) 沿用专用结果。MLX 链内部禁止转 NumPy，旧显式梯度和 VJP 在原边界交接，普通前向结果不承诺自动求导。
- T05 在 config.json 与 metadata.json 写 format_version="1.0"。fields.npz 保存材料、源数组、坐标、场和选存帧，monitors.npz 保存探针及复谱。JSON 清单列出数组键、轴、dtype、单位和缺失原因，禁止 pickle。可选 metrics.json、summary.png、animation.gif、report.md。主版本不兼容拒读，次版本忽略新增可选键。仅有摘要时禁用缺数据的重绘和重算。
