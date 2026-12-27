# 17 · 统一前向仿真与结果

2026-12-17 · Codex · 12eb05c 加本地增量。T02 [输入](../../src/maxwell_mlx/simulation.py) 与 T03 [输出](../../src/maxwell_mlx/result.py) 沿用原求解器。见[可运行示例](../architecture/api_design.md)和[采样说明](../architecture/data_model.md)。

独立可编辑安装，源码和元数据均为 0.1.1，Python 3.13.2、MLX 0.32.5。pip check 通过，显式 GPU 求和 523776。按[验证命令](../architecture/migration_plan.md)运行 tools/verify.py，CPU、Metal 各 91 通过，零跳过、零失败，含旧伴随、外推、API 教程和本地实验测试。新增 [24 项输入测试](../../tests/test_simulation.py) 与 [5 项结果测试](../../tests/test_result.py)，Ruff 检查通过。

矩形网格 TMz、TEz 末场、探针、快照与在线复谱逐元素等于旧结果。21 步直接 DFT 对在线谱相对二范数小于 1e-5。三种 RHS 形状逐元素匹配旧 LU。文档例得到 300 点探针和 80 × 64 复场。

benchmarks/check_examples.py 在隔离目录复跑 00–03 通过，散射动画 42 帧。04–06 仅运行测试，含归档重放，未执行完整扫描。未测封装开销或峰值内存。T08 后续继续验证性能、保存加载与重绘。下一组 T04–06。
