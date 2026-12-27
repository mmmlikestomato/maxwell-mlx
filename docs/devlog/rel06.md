# REL01–06 · Maxwell Studio 0.2.0rc1 · 2026-12-19

Codex 在 12eb05c 加本地工作树增量上构建内部候选。未打标签或发布。按[路线](../roadmap.md)七维顺序记录评分，均在 70 分以内。

| 项目 | 评分向量 | 交付与验证 |
|---|---|---|
| REL01 版本与构建 | 1222122 | 同步包版本、引用元数据、变更记录和 maxwell-studio 入口。从工作树独立副本构建 wheel 和 sdist。[包审计](rel06_data/audit.json)核对五个模板、双语说明、历史测试输入与本地文件排除规则。 |
| REL02 安装 | 1222222 | 两套不继承系统包的 venv 分别安装[核心](rel06_data/core-freeze.txt)和 [Studio 加开发依赖](rel06_data/studio-freeze.txt)。两者 pip check 通过。核心无 Qt，Metal 求和 523776，61×51 网格运行 20 步。 |
| REL03 工程保护 | 1323123 | QSaveFile 原子写入，每窗口独立草稿和文件锁。子进程保存后继续编辑并强制退出，重启恢复，原文件保持不变。覆盖取消、放弃、损坏草稿、并发窗口和另存。仅恢复已提交的工程参数，未提交文本、场历史和求解进程不恢复。 |
| REL04 模板库 | 1222222 | [安装版实测](rel06_data/recovery.log.txt)弱导、分层、直波导、散射、PEC 分别完成 3600、1500、800、1400、127 步。仅验证运行和采样条数，未做新物理标定。 |
| REL05 用户文档 | 1112112 | [中文](../studio_zh.md)与[英文](../studio.md)说明安装、首次运行、监测分析、工程恢复与导出。 |
| REL06 验收与清理 | 1222222 | 保留[校验和](rel06_data/SHA256SUMS)、回归报告和实际运行截图。清理本轮专用环境和构建副本，保留共享环境、启动器 Qt、原始实验数据及既有归档。 |

![分层波导完成 1500 步](rel06_data/studio.png)

## 复验方法

Apple M3，macOS 27.2，Python 3.13.2，MLX 0.33.0。沙箱无法访问 Metal，改在本机运行。分别在空环境安装 wheel 和带 [studio,dev] 的 wheel，使用本地依赖缓存，检查安装路径及版本。修正测试后在两套环境中强制重装最终 wheel。以下命令使用 Studio 环境，在解压的源码包根目录执行，Python 隔离模式导入安装包。

```sh
out=$(mktemp -d)
python -I -m pip check
python -I benchmarks/check_recovery.py "$out/recovery"
python -I tools/verify.py cpu --report "$out/cpu.json"
python -I tools/verify.py gpu --report "$out/gpu.json"
```

[首轮 CPU](rel06_data/initial-cpu.json) 和 [首轮 GPU](rel06_data/initial-gpu.json) 各有一项新测试失败。PEC 的第一内点 x=1 合法，原负例误判，改用外边界 nx−1，并增加同一位置在 PEC 与 CPML 下的对照。未改求解器或放宽容差。Qt 启动有 IMK 提示，未阻塞恢复与仿真。

当前仅验证单机 Python 包和 MLX Metal，不含本地私有动态库、签名、公证或独立应用验收。构建包含未提交文件，正式发布前仍需干净检出复建和第二台设备复核。共享开发环境旧安装元数据未改动。

最终安装版 [CPU](rel06_data/cpu.json) 和 [Metal](rel06_data/gpu.json) 各 253 项通过，均无失败及跳过。本轮删除的临时目录占 2,090,912 KiB（du -sk），不计入此前清理量。下一步建议 REL07 独立 macOS 打包验证。
