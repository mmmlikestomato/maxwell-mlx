# GUI01–15 · Maxwell Studio

2026-12-18 · 12eb05c 加开发增量。Apple M3、macOS 27.2、Python 3.13.2、MLX 0.32.5、PySide6 Essentials 6.12.1。仅二维实验版。

## 使用

在 Apple Silicon 带桌面的会话中，用单独的虚拟环境执行以下命令。

```sh
python3 -m pip install -e '.[studio]'
python3 -m maxwell_mlx.studio
```

仓库内的 MaxwellStudio.command 使用根目录 .venv，优先使用本地隔离安装的 Qt。无需手工编译 PERF34 库。GUI01–05 使用 PySide6 主窗口、统一深色样式、模型列表和属性表。⌘N 新建、⌘O 打开、⌘S 保存、⌘Z 撤销、⇧⌘Z 重做。工程是版本 1 的 JSON，扩展名 .mxsim，仅保存模型和配置。编辑清空回放，关闭不会自动保存。

GUI06–10 用 Box 或 Disk 拖出几何。圆直径取水平跨度。Select 选择后拖动，松开时吸附到网格。右键平移、滚轮缩放、Fit 复位。坐标原点在左下，尺寸及中心按网格间隔输入，轴标为 µm。Grid 在放大时逐格显示。调整折射率 n 后按 εr = n² 栅格化，真空背景，边界取等号，后添加者覆盖先添加者。Copy 复制，Array ×3 沿 x 增加两个副本，中心超出右侧时绕回。几何外延裁到计算域。

GUI11–15 用 Source 单击放置一个点电流源，波长以 µm 输入，默认连续波，脉冲频宽为中心频率的 40%。PML 为 0 选择 PEC，正值至少 2，源必须在吸收层内缘以内。正方形网格，Courant 小于 1，预检给出时间步、最短材料波长采样数、回放上限。点击 Run Metal，Pause 暂停，Resume 恢复，Stop 停止。运行期间锁定模型。完成后可拖动时间轴、Replay 或 Export GIF。场值为求解器归一化 Ez，暖色为正，冷色为负。左下输入固定对称色限，超出色限的颜色饱和，读数仍为原值。

## 实现与限制

子进程 spawn 创建 MLX Metal TilePlan，保留 Yee 场和四组 CPML 记忆量。每隔 stride 步及最后一步写共享内存，管道回执后才覆盖。暂停时最多预计算下一帧，恢复后顺序显示。单槽背压将计算节奏绑定到显示，适合实时观察。Qt 在主机上着色，25 ms 定时器，回放原始数组限制 128 MiB，导出另占内存。未验证大网格帧率、可视化开销 ≤5% 或内存目标。暂不支持多源、磁场切换、材料色散、多边形、断点续算和原生 Metal 纹理显示。

## 复验

```sh
out=$(mktemp -d)
python3 benchmarks/check_studio.py "$out/capture"
python3 -I tools/verify.py cpu --report "$out/cpu.json"
python3 -I tools/verify.py gpu --report "$out/gpu.json"
```

[建模窗口](gui15_data/editor.png) · [散射工程](gui15_data/rods.mxsim) · [波导工程](gui15_data/guide.mxsim) · [PEC 脉冲](gui15_data/pec.mxsim)

[散射窗口](gui15_data/rods.png) · [散射 GIF](gui15_data/rods.gif) · [波导窗口](gui15_data/guide.png) · [波导 GIF](gui15_data/guide.gif)

[逐帧对照](gui15_data/result.json) · [CPU](gui15_data/cpu.json) · [GPU](gui15_data/gpu.json)

三组均为 321×201、40 nm、λ₀ 1.2 µm、步长系数 0.95。三柱和直导各 800 步，双轴 16 格 CPML，折射率 1.8。直导为点源激励，伴随自由空间辐射。PEC 为 127 步高斯调制脉冲。标准 FDTD 每步保存 Ez，在相同步号逐帧对照，预设最大相对 L2 < 1e-4。160、160、26 帧误差均为 0。仅证明实现一致性。两份 GIF 各解码 160 帧。测试涵盖鼠标绘矩形、复制阵列、撤销重做、文件往返、暂停恢复、回放、停止回收。CPU、GPU 各 240 项通过，零跳过。

本机独立 Qt 目录通过 pip install --target 安装，未改共享环境。首次 33 ms 定时器两个长案例仅 28.8、29.0 帧/s。第二轮悬停读取 QPoint 与 QPointF 混用导致重绘异常，已统一坐标并将 Qt 回调异常纳入检查。第三轮 25 ms 定时器，恢复后至任务完成含窗口抓图的接收速率分别为 37.3、37.4、32.5 帧/s，单次实测，不代表屏幕实际刷新或无节流吞吐。测试时 macOS 曾打印 IMKCFRunLoopWakeUpReliable 消息，未见阻塞。下一步为 GUI16 探针与截面监测器。
