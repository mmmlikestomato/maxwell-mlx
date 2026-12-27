# CPC03 · CPC `elsarticle` LaTeX 主论文与出版级图表

2026-12-27 · Antigravity · 基线 `12eb05c` 加本地工作树增量。

## 1. 临时空间清理

核验 `docs/devlog/63_grid_data/{pulse,original,adjusted}.gif` 已完整归档后，删除可重建的 `tmp/m63movie`（`tmp/` 从 **3.4 GiB 降至 1.6 GiB**，释放 **1.8 GiB**）。

## 2. CPC 主论文草稿（`paper/cpc/`）

- [manuscript.tex](../../paper/cpc/manuscript.tex)：基于官方 `elsarticle` (`preprint,12pt,3p`) 结构编写的 *Computer Physics Communications* (Computer Programs in Physics) 完整稿件，含：
  - `Abstract`、`Keywords`、**`Program Summary`** 强制元数据块
  - 求解器能力对比表（vs Meep / Ceviche / FDTDX / FDTDMEX）
  - 核心算法：`TilePlan` 空间-时间分块 Metal 核、边界重构反向伴随、`PNGFEngine2D` + Woodbury 鲁棒 DBS + GDSII、ROC 安全预处理解析 Hessian 隐式 Matrix Pencil
  - 跨求解器验证：Meep 1.36.0 + Ceviche 0.1.3 封闭腔对照、`CPC01` 开放域 CPML + 196 格伴随梯度对照（`cos = 0.99999894`、`rel L2 = 0.21%`、`306.87×` 内存压缩）
  - 弱模态灵敏度失真发现（实验 14–15：768 + 1,152 配对试验）
  - Apple M3 统一口径 `128²–1024²` 性能与内存扩展曲线（`4,152.9 Mcells/s` PEC / `3,635.3 Mcells/s` CPML）
  - 3 个完全收敛的代表性器件案例（90° 弯道、±50 nm 鲁棒分束器、高 Q 腔体外推），**已剔除未收敛的 1×4 解复用器与 MZI**
  - `CRediT`、`Competing Interest`、Elsevier 必备 **`Declaration of generative AI...`**、`Data and Code Availability`、`Acknowledgements`
- [references.bib](../../paper/cpc/references.bib)：复用已核验的 `paper/paper.bib`。

## 3. 出版级图表（矢量 PDF + 300 dpi PNG）

生成脚本：[cpc_figures.py](../../benchmarks/cpc_figures.py) · 输出目录：`paper/cpc/figures/`

- `fig1_perf_scaling.{pdf,png}`：Apple M3 `128²–1024²` PEC/CPML 吞吐扩展与 CPML MLX 峰值内存（共享顶部图例，无遮挡）
- `fig2_cross_validation.{pdf,png}`：Ceviche 0.1.3 开放边界 CPML vs SC-PML 误差柱状图 + 196 格伴随梯度散点图（`cos = 0.99999894`）
- `fig3_weak_mode_sensitivity.{pdf,png}`：窗口截断对真实物理误差的影响 + 嵌套窗口一致性筛选失败对比

全部 3 张 PNG 已通过人工/视觉检查，无标签拥挤与图例遮挡。

## 4. 下一步（`CPC04`）

- 本机暂无 `pdflatex`/`xelatex`：建议用 Overleaf、GitHub Actions LaTeX 工作流或安装轻量化 `tectonic` 编译预览 `paper/cpc/manuscript.tex`。
- 作者本人逐项复核公式、引文、AI 声明与致谢（移除稿件内两处 `[Draft note: ...]`），并授权切出干净 `v0.2.0` 标签、确认远端 CI 全绿后打包提交 Editorial Manager。
