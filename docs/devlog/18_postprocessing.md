# 18 · 可视化、归档和物理分析

2026-12-17 · Codex · 12eb05c 加本地增量。见[使用示例](../architecture/api_design.md)。

- T04 [绘图](../../src/maxwell_mlx/plotting.py) 与 [测试](../../tests/test_plotting.py)。检查介质板组合图、复场三种视图、能量密度、固定色标 30 帧 GIF 的标题、单位、轴、材料轮廓和色条。
- T05 [归档](../../src/maxwell_mlx/io.py) 与 [测试](../../tests/test_io.py)。两种求解器在新进程加载并重绘，在原进程重算，场、监测值与快照逐元素相等。初次演示手动抽帧导致配置不一致，补充写入前拒绝检查并按原生步距重新生成。
- T06 [物理分析](../../src/maxwell_mlx/analysis.py) 与 [测试](../../tests/test_analysis.py)。用线性场核查两种极化半格与半步插值，用复相量、奇偶长度单频信号、已知功率比、洛伦兹峰和正弦导数验证。能量只适用于有相邻电场样本的无色散实场。

独立环境 Python 3.13.2、MLX 0.32.5、Apple M3，pip check 和 Ruff 通过。按[复验命令](../architecture/migration_plan.md)运行 tools/verify.py，CPU 与 Metal 各 102 通过，无跳过或失败。benchmarks/check_examples.py 重算 00–03 通过。04–06 仅执行自动测试，含记录重放，未重算完整扫描。性能与峰值内存留 T08。下一项 T07。
