# Maxwell Studio 0.2.0rc1 操作说明

[English](studio.md) · 内部预览候选，未公开发行。需要 Apple Silicon Mac、Metal、图形桌面和 Python 3.11 或以上。验证环境为 macOS 27.2 和 Python 3.13。当前为 Python 桌面程序，尚无签名的独立安装器。

## 安装和启动

在解压的源码根目录执行以下命令。使用新目录创建环境，避免改动已有项目。

```sh
python3 -m venv .studio-env
source .studio-env/bin/activate
python -m pip install ".[studio]"
python -m pip check
maxwell-studio
```

仅需要计算核心时安装 `python -m pip install .`。安装 Studio 后也可执行 `python -m maxwell_mlx.studio`。从 wheel 安装时用 `python -m pip install "./maxwell_mlx-0.2.0rc1-py3-none-any.whl[studio]"`。再次启动前激活同一环境。发行包不依赖开发目录 tmp 或预编译的本地动态库。

## 第一次运行

1. 在 Project → Templates 选择模板。Weak guide 为 8.16 µm 弱导平板，Layered 为 0.56 µm 分层波导，Straight waveguide 使用点源，Scattering 用三根圆柱做波长扫描，PEC cavity 使用脉冲和反射边界。
2. 选择 Layered，保留 Slab mode +x，点击 Run Metal。应看到电场从左向右传播。Pause 暂停，Resume 继续。Stop 终止任务。完成后可拖动时间轴，Replay 回放，Export GIF 导出动画。
3. Design 用于编辑，Simulate 同屏看场和曲线，Analyze 展开四张图。Light / Dark 切换主题。滚轮缩放，右键平移，Fit 复位。右侧检查器可滚动。
4. Box、Disk 拖出几何，Select 拖动对象，后添加材料覆盖前项。坐标和宽高以格为单位，Pitch 与波长为 µm，折射率为 n。PML cells 为 0 选择 PEC。遇到 Check grid 请先修正 Preflight 提示。
5. Probe 单击放置 P，A/B 放置输入和输出截面。使用 Scattering 模板，在 Sweep 设置起止波长和点数，点击 Run λ sweep。R 用 A 处空域参考，T/air 用 B 处空域参考，两者不能相加推断吸收。导模项目只显示截面通量。所有模板为二维 TMz 近似。
6. Export data 在所选目录下新建结果目录，保存工程、CSV、PNG 和 PDF。曲线属于主波长，扫描图汇总各波长。固定 Ez 色限只影响显示。

## 保存和异常恢复

⌘S 选择路径保存 .mxsim，⌘O 打开，⌘N 新建。工程只含模型、源、监测器及计算参数。修改参数会清空旧结果，请先导出。确认修改后自动写入当前用户设置目录的 Recovery 子目录，单窗口单草稿，独立于手工文件。没有提交的输入框文字不受保护。正常保存或明确放弃修改后清除本窗口的草稿。

异常退出后重新启动，Yes 恢复为未保存工程，Cancel 留待下次，Discard 丢弃该草稿。恢复后请另存并重新运行。不会恢复进行中的 GPU 状态或回放。损坏的草稿保留并报告路径。若出现 Autosave failed，请立即另存并检查可写权限与磁盘容量。退出时取消保存会留在原窗口。

## 排障

缺少 PySide6 时检查是否激活正确环境和安装 studio 依赖。Metal 不可用时在可访问 GPU 的本机桌面终端启动。回放超出 128 MiB 时增大 Frame stride，探针仍逐步采样。旧版 v0.1.1 不含此桌面入口。

## 开发版 · 参数化建模（GUI21–35）

仅更新后的源码支持，原 0.2.0rc1 安装包不含此功能。打开 Project → Parametric layers。新层叠在旧网格图元上方，按表格从上到下执行。Apply 提交整个对话框并触发工程草稿，Cancel 放弃本轮修改。含参数层的工程保存为 v2，请另存副本。旧版无法读取 v2。v1 工程仍按格计算。

- 参数区按行定义，例如 `width=480nm`、`r=1.6um`、`lead=6.4-r`。引用前面定义的名字，支持括号和加减乘除。长度默认 µm，可用 nm、µm、um、mm 数字后缀。只做数值换算，不做量纲分析。角度用度。调整 Pitch 后参数层物理尺寸不变，需自行同步域大小、旧图元、光源与监测点。
- Box 和 Region 用中心、宽高及逆时针角度。Region 只标记设计区，不改变材料或运行优化。Disk 用 Width 表示直径。Arc 用 Width 表示中心线直径、Height 表示厚度、Angle 表示从 +x 起的起始角，Points 填有符号扫角。Polygon 在 Points 填相对原点的顶点，如 `0,0;1,0;0,1`，也可勾选 Trace polygon 点选至少三个点，再取消勾选闭合。使用简单无自交轮廓。
- 点击行号多选后可组合、复制、沿计算域竖直中线镜像或锁定。点击预览把选择中的首行原点放至十字线位置，其他选中层同步移动。Snap 吸附至最近网格节点。横向滚动可见 Count、Step X/Y、Group、Points、Show 和 Lock。Show=0 从材料与求解中排除。锁定限制行编辑，全局参数变化仍会传递。
- Index 接受常数、参数或内置折射率近似值，均无色散。Union 写入材料并覆盖交叠处，Cut 挖为空气，Intersect 只保留已有材料在本行阵列并集内的部分。预览显示求解器实际离散节点。越界部分裁剪，完全错过网格时禁止提交。每工程至多 128 行、256 个实例。
- [S 弯示例](devlog/gui35_data/bend.mxsim)可直接打开。修改 r 后检查结构及探针位置，再运行 Metal。修改弯曲半径也会移动两端口的中心高度。

## 开发版 · 光子端口 GUI36–45

1. 用更新后的源码启动，在 Open 打开[原始 S 弯](devlog/gui45_data/original.mxsim)。右侧 Inspector 点击 Modes & S parameters。频域扫描使用独立 CPU 进程，主窗口 Run Metal 负责时域传播。
2. 输入模式序号 M（0 为基模），点击 Solve modes 查看工程波长下的两个截面场和有效折射率。仅支持二维无损、无色散 TMz 和沿 x 传播的均匀直引线。源和 A 截面之间、B 截面和镜像右源之间须留出直段，两端直导延伸穿过 PML。若模式截止、非约束或采样不充分，先调整几何或网格。
3. 坐标用 µm，Pitch 用 nm。Auto pitch 按工程波长、最大折射率和每波长节点数估算间距，向下取整到 nm。仅纯参数层工程可改间距。Apply mode & grid 将源、探针、A/B、边界厚度和时长映射到最近网格并开启该阶导模。主面板旧 Pitch 仍直接修改格距。检查实际位置与时间采样，自动估算不保证收敛。
4. 扫描 1.50–1.60 µm，Samples 设 5。Scan only 计算当前结构。优化示例选择 S bend °，输入 75,60,50,45，再点 Run sweep。该预设专用于上述 12.8 × 8 µm 工程，固定端点 y=2.4 和 5.6 µm。可改选参数名并输入最多 16 个逗号分隔的数值，长度值按 µm。每个波长双向激励，最多 31 个波长、30 万个网格节点。Close 可中止。
5. 曲线比较原结构和波段最低透射率最高的候选。表格为胜出结构的复 S 矩阵，A、B 为参考面，第一下标为输出端。Export CSV 导出全部候选和实虚部，Apply best 才会更新工程。导模扫描与原空域参考扫描相互独立。仅计算同阶两端口，其他模式和辐射未计入 T。详见[结果和局限](devlog/gui45.md)。

## 开发版 · 能量流与侧向泄漏

从[优化工程](devlog/gui45_data/optimized.mxsim)打开 Inspector → Energy & leakage。程序独立求解工程波长下的连续波稳态，按所选模式从左侧入射，使用均匀直引线和无损介质。此视图不读取回放帧或脉冲时序。

上方为电场实部和周期平均能量密度，下方左图用颜色表示平均功率流大小，白色等长箭头只标方向。右侧两条热图采样 A、B 虚线间的上、下边界，红色表示向外，蓝色表示向内。曲线峰值标出穿过边界的位置，不能据此直接确定辐射产生的位置。每个窗口独立缩放色标，跨工程比较请看数值或[统一色标图](devlog/flow_data/comparison.png)。

Side outflow 为上下边界净流出。End residual 包括左右端面未被投影导模解释的通量和投影误差。Closure 为四面有符号通量和除以输入模功率。Export data 在所选目录新建文件夹，保存 balance.json、fields.npz、side.csv 和 energy.png。详见[实测记录](devlog/flow.md)。
