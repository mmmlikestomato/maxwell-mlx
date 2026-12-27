# 16 · T01 架构审计与 T08 基线

2026-12-17，Codex，基于 12eb05c 和未提交实验 14、15。交付[清单](../architecture/current_state.md)、[接口](../architecture/api_design.md)、[数组与格式](../architecture/data_model.md)、[迁移和验证](../architecture/migration_plan.md)。

用 git ls-files --cached --others --exclude-standard '*.py' 核对 53 个路径（源码 23、示例 7、基准 7、历史脚本 3、工具 3、测试 10）。Python pathlib 检查相对链接，ast.parse 检查示例语法。逐项复核两种极化的更新顺序、监测相位、频域多右端、适配器参数及模块依赖。cmp 核对历史 64、768、1152 组 JSON 与各自归档。文档阶段未执行仿真或新接口，历史通过数不代表本次复跑。

T02 与 T03 可按约定分开实施，合并后运行端到端用例。T08 随实现继续，实验增量仍待独立复核。
