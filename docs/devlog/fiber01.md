# Fiber01 · 直光纤二维纵截面

2026-12-19，Codex，12eb05c 加开发增量。截图未包含完整工程或光纤规格，保留原工程。Studio 的 Open 加载下列文件后用 Run Metal 运行。下列几何为二维 TMz 平板近似，宽度按 Box 高度 × 网格间距，栅格边界取等号。

- [分层模型](fiber01_data/layered.mxsim) 保留截图中的三档折射率，覆盖顺序从包层到芯层。n=1.5 覆盖全域，中间层 n=1.8 全宽 1.68 µm，中心 n=2.0 全宽 0.56 µm，长度 12.8 µm。1500 步，[窗口](fiber01_data/layered.png)、[动画](fiber01_data/layered.gif)。
- [弱导模型](fiber01_data/weak.mxsim) 假设 n=1.450/1.444，芯宽 8.16 µm，计算窗口 48×36 µm，包层截断至 CPML，3600 步。[窗口](fiber01_data/weak.png)。

均为 1.55 µm 连续波，24 格 CPML。勾选 Slab mode +x 后自动使用源截面一维本征基模，峰值驱动 0.00055。沿用成对电磁流及 Yee 错位，沿 +x 发射。A/B 为截面瞬时通量，不使用点源空域参考。当前不计算圆柱光纤 HE11、模式 S 参数或衰减系数。

在 B 的左侧 Ez 网格列，对回放后半段所有帧求芯内 Ez² 总和除以该列 Ez² 总和。[分层](fiber01_data/layered.json) 72.8%，[弱导](fiber01_data/weak.json) 91.9%。弱导点源对照 24.3%。不同激励可产生不同的模态叠加，不能据此推算透射率。mean_A_B 为后半段逐步截面平均功率，未做稳态认证。

Apple M3 实机窗口验证两工程，python -m pytest -q tests/test_studio*.py 共 14 项通过，包含两模型 203 步与标准 FDTD 的末场相对 L2 < 1e-4。未复验网格收敛。
