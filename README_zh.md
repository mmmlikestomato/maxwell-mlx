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

---

## 开发进度与留档

- 总体方案与验收标准：[PLAN.md](PLAN.md)
- 数学推导与架构设计：[docs/design/](docs/design/)（已更新 [01_yee_cpml_mlx.md](docs/design/01_yee_cpml_mlx.md)）
- 分阶段研发日志与踩坑记录：[docs/devlog/](docs/devlog/)（已更新 [00_setup.md](docs/devlog/00_setup.md)、[01_fdtd_mlx.md](docs/devlog/01_fdtd_mlx.md)）
- M3 实测性能基准：[benchmarks/](benchmarks/)（已更新 [phase1_m3_fdtd.json](benchmarks/phase1_m3_fdtd.json)）
