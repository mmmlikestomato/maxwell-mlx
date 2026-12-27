# Maxwell Studio · Pro Glass

2026-12-18 · UI01 · Codex，12eb05c 加开发增量。基于 [GUI20](gui20.md) 的实际 PySide6 主窗口。仅调整桌面展示，不改工程格式、求解内核、取样和导出数据定义。

- 顶部太阳 Light 切到浅色，月亮 Dark 切回深色。首次默认深色，QSettings 单独保存当前用户偏好。画布保持深色，场值色限与 Ez 映射不随主题改变。
- Design 隐藏曲线扩大画布。Simulate 同时显示参数与双图。Analyze 把检查器换成四图列，查看探针、FFT、功率和扫描。回到 Simulate 可再次设置参数。
- 工具栏和回放条采用 Qt 渐变、透明边缘及阴影，不依赖系统玻璃材质。悬停图标可查看功能。左下指标对应最后已完成的扫描波长，场图仍是主波长。小屏可滚动右侧检查器。

[设计](proglass_data/design.png) · [深色](proglass_data/dark.png) · [浅色](proglass_data/light.png) · [分析](proglass_data/analysis.png)

## 本地验证

Apple M3、PySide6 Essentials 6.12.1、MLX 0.32.5。在具备 Studio 依赖和桌面的环境运行。主题测试把偏好重定向到新建的测试目录，避免修改用户设置。

```sh
out=$(mktemp -d)
python3 benchmarks/check_theme.py "$out/theme"
python3 benchmarks/check_studio.py "$out/regression"
python3 -m pytest tests/test_studio.py tests/test_studio_analysis.py
```

[双主题检查](proglass_data/check.json) 在 Metal 扫描中暂停并切换，核对进程、场、步号与工程不变，恢复后 1400 个探针样本及九波长端口结果与 GUI20 一致。使用新窗口验证浅色和深色恢复。首轮四图布局的 Qt 枚举引用失败，改用 Direction 后重跑通过。macOS 报 IMKCFRunLoopWakeUpReliable 消息，未阻塞交互。

[建模和动画回归](proglass_data/result.json) 346 帧 Ez 相对差 0，三柱、直导、PEC 暂停恢复后接收速率 34.6、37.6、31.8 帧/s。Studio 相关单测 12 项通过，Ruff 通过。本次未重跑完整 CPU/GPU 套件，未跨设备复验。
