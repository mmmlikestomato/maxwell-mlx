# CPC02 · 仓库整理、一键 Test Run 与发行清单收口

2026-12-27 · Antigravity · 基线 `12eb05c` 加本地工作树增量。

## 1. 仓库盘点与根目录清理

- **空间分布**：`tmp/` 3.4 GiB（其中 `tmp/m63movie` 1.8 GiB、`tmp/cpc01` 469 MiB 含隔离 `ext-venv`、`tmp/gui15` 363 MiB）、`.venv/` 481 MiB、`.git/` 167 MiB、`docs/` 159 MiB、`dist/` 43 MiB、`src/` 1.4 MiB。
- **已执行无损整理**：将仓库根目录 3 个游离演示 GIF（`scan.gif`、`scanphasegroup.gif`、`phased-array-radar-scan.gif`，共 12.4 MiB）移至 `tmp/archive_root_gifs/`，根目录恢复整洁且可随时恢复。
- **保留规则**：未擅自删除 `tmp/` 历史存档与 `dist/` 旧候选包；待维护者确认后再清理可重建的临时目录（如 `tmp/m63movie`、`tmp/cpc01/ext-venv` 等）。

## 2. CPC Program Library 一键 Test Run

新增 [cpc_test_run.py](../../benchmarks/cpc_test_run.py) 与参考输出 [test_run_ref.json](cpc02_data/test_run_ref.json)，并已纳入 [MANIFEST.in](../../MANIFEST.in)。

```sh
.venv/bin/python -I benchmarks/cpc_test_run.py --device gpu --check-ref docs/devlog/cpc02_data/test_run_ref.json
```

Apple M3（`Device(gpu, 0)`，Python 3.13.2，MLX 0.32.5）实测耗时 **0.69 s**：

| 模块 | 检验内容 | 实测指标 |
|---|---|---|
| `fdtd` | PEC TM11 腔体本征频率 | 相对误差 `1.714 × 10⁻⁴`（0.017%） |
| `fdtd.tiled` | CPML `TilePlan` Metal 核一致性 | 相对 `L2` = **`0.0`**（逐元素一致） |
| `adjoint` | 边界重构伴随梯度 vs 中心有限差分 | 方向导数误差 `3.292 × 10⁻³`，内存压缩 **175.97×** |
| `pngf` | Woodbury 秩-8 试算 vs 全量稀疏 FDFD | 相对 `L2` = **`6.90 × 10⁻¹⁶`**（机器精度） |
| `extrap` | Matrix Pencil 晚时外推 vs 解析无穷级数 | 截断误差 `67.03%` → 外推 **`1.28 × 10⁻¹⁴`**（`retained_rank=2`） |

## 3. 全量双后端回归

运行 `tools/verify.py`（日志 `tmp/cpc02/{cpu,gpu}.json`）：
- **CPU**：`277 passed in 63.18s`，0 跳过，0 失败。
- **Metal GPU**：`277 passed in 25.85s`，0 跳过，0 失败。

（提示：共享 `.venv` 的安装元数据仍为 `0.1.0.dev0`，导入源码为 `0.2.0rc1`；最终打 `v0.2.0` 标签前需从独立干净环境重装构建包复验。）

## 4. 下一步

- 经作者确认后可清理冗余 `tmp/` 目录并切出干净 `v0.2.0` 源码归档包（不含无关实验截图/GIF）。
- 进入 **`CPC03`**：按 CPC 官方 `elsarticle` LaTeX 模板重构主论文与 ≥300 dpi 图表（纳入 `CPC01` 开放边界+伴随对照、`metal_tiled` 4.15 Gcells/s 扩展曲线及实验 14–15 弱模态灵敏度洞察）。
