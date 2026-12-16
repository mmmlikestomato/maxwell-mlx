# `maxwell-mlx`

**首个面向 Apple Silicon（MLX / Metal）原生构建的可微计算电磁学与亚毫秒级逆向设计开源框架。**

[English README](README.md) | 中文文档

---

## 项目亮点

现有开源可微电磁仿真库几乎全部以 CUDA / JAX 为中心，在 Apple Silicon（M1–M4）上体验欠佳。`maxwell-mlx` 原生基于 **Apple MLX + Metal 统一内存** 构建（采用“Metal GPU `float32` 场步进 + M3 CPU Accelerate `float64` 稀疏/谱线性代数”异构协同），在一台 **16 GB 内存的 Apple M3 轻薄本** 上即可本地复现并拓展三项 2026 前沿电磁算法：

1. **无内存墙可微 2D FDTD（`fdtd`）**：Yee 网格 2D TM/TE + CPML + 边界带记录的**反向场重建伴随法**（对标 *arXiv:2609.30039*），梯度显存从 $O(N_t \cdot N_{\text{cell}})$ 降至 $O(N_{\text{cell}})$。
2. **PNGF 亚毫秒级鲁棒逆向设计（`pngf`）**：2D FDFD **预计算数值格林函数** + Woodbury 低秩更新（对标 *arXiv:2610.02821*），拓展**名义 / 过刻 / 欠刻 Min-Max 制造公差联合优化**。
3. **高 Q 谐振器灵敏度延迟收敛修复（`extrap`）**：复现并解决 *arXiv:2610.28496* 揭示的高 Q 器件 FDTD 梯度延迟收敛陷阱，实现可稳定嵌入优化循环的**隐式微分 Matrix Pencil 外推**。

---

## 快速开始（Apple Silicon macOS）

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

---

## 阶段实测成果（Apple M3 · 16 GB）

- **Phase 1（2D FDTD + CPML）**：`mx.compile` 算子融合峰值达 **903.7 Mcells/s**（`256×256`，较 NumPy CPU **4.03×**；`1024×1024` 达 **681.9 Mcells/s / 3.28×**）；CPML 吸收反射低至 **-102.65 dB（TMz）/ -102.53 dB（TEz）**；PEC 腔体 $\text{TM}_{11}$ 误差 **0.124%**；离散 Yee 辛能量漂移 **$2.05 \times 10^{-7}$**。
- **Phase 2（反向场重建伴随 + 自由拓扑逆向设计）**：`256×256` 网格从 100 步扩至 1600 步峰值 MLX 显存压平在 **88.2 → 93.0 MiB**（实测较全历史 AD `838.19 MiB` 省 **9.02×**）；梯度与独立双精度差分误差 **$3.1\times 10^{-7}\text{–}3.6\times 10^{-7}$**（支持框外与框内软源）；**30.0 秒**在 M3 上跑完 100 轮 1.50–1.60 μm 宽带 90° 硅光波导弯头优化，**硬二值化传输率 98.64%**（独立双精度求解器 12,600 步 201 波长复核 **98.41%–98.89%**，3× 细网格 **98.59%**）。
- **Phase 3（PNGF 亚毫秒级引擎 + ±50 nm 公差鲁棒 Min-Max 优化 + GDSII）**：预计算仅 **0.86 秒**（工作集 **39.1 MB** / 含重置快照 **78.2 MB**），单次秩-8 试算 **0.0149 ms**，较全量 2D FDFD 单次求解提速 **2,041×**，复算精度 **$1.5 \times 10^{-14}$**；50:50 硅光功分器经 7.94 秒鲁棒 Min-Max 优化后，设计区内 ±50 nm 四邻域刻蚀最差传输率从 **15.5% 跃升至 87.0%（+71.5%）**，并直接导出零像素偏差的二进制 `.gds` 与 `.svg` 版图。
- **Phase 4（高 Q 灵敏度延迟收敛 + 隐式微分 Matrix Pencil 闭环外推）**：在 M3 MLX 2D 高 Q 腔体（$Q=160$）上仅跑 $T=0.6\tau$（较 $6.6\tau$ 缩短 **11×**）即将灵敏度误差从 **90.75% 压至 0.02%**；含噪弱信号上精确隐式微分 VJP 误差 **$9\times 10^{-7}\text{–}3.2\times 10^{-6}$**，较 1 项冻结导数领先 **> 100,000×**；双极点滤波器 $1.0\tau$ 闭环优化彻底消除 **-3.86 dB** 过耦合通带塌陷（对齐至 **-0.41 dB**，提速 **6.6×**）。

---

## 开发进度与留档

- 总体方案与验收标准：[PLAN.md](PLAN.md)
- 数学推导与架构设计：[docs/design/](docs/design/)（已更新 [01_yee_cpml_mlx.md](docs/design/01_yee_cpml_mlx.md)、[02_reverse_reconstruction_adjoint.md](docs/design/02_reverse_reconstruction_adjoint.md)、[03_pngf_woodbury_robust.md](docs/design/03_pngf_woodbury_robust.md)、[04_implicit_matrix_pencil_sensitivity.md](docs/design/04_implicit_matrix_pencil_sensitivity.md)）
- 分阶段研发日志与踩坑记录：[docs/devlog/](docs/devlog/)（已更新 [00_setup.md](docs/devlog/00_setup.md)、[01_fdtd_mlx.md](docs/devlog/01_fdtd_mlx.md)、[02_reverse_adjoint.md](docs/devlog/02_reverse_adjoint.md)、[03_pngf_engine.md](docs/devlog/03_pngf_engine.md)、[04_highq_sensitivity.md](docs/devlog/04_highq_sensitivity.md)、[05_peer_review_fixes.md](docs/devlog/05_peer_review_fixes.md)）
- M3 实测性能基准：[benchmarks/](benchmarks/)（已更新 [phase1_m3_fdtd.json](benchmarks/phase1_m3_fdtd.json)、[phase2_memory_wall.json](benchmarks/phase2_memory_wall.json)、[phase2_waveguide_bend.json](benchmarks/phase2_waveguide_bend.json)、[phase3_pngf_splitter.json](benchmarks/phase3_pngf_splitter.json)、[phase4_highq_extrap.json](benchmarks/phase4_highq_extrap.json)）
