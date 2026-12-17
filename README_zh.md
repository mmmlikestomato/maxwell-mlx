# `maxwell-mlx`

**基于 Apple Silicon（MLX / Metal）的二维可微电磁仿真与光子器件逆向设计。**

[English README](README.md) | 中文文档

**从 Wi-Fi 实验开始。** [比较六个路由器位置](examples/README.md#wifi)，观察关门后的变化，查看[覆盖热力图](docs/assets/wifi_apartment.png)和[实测性能与模型限制](docs/devlog/11_wifi_apartment.md)。

![路由器从客厅角落移到两扇卧室门之间，再关上左卧室的门，观察信号分布变化](docs/assets/wifi_overview.gif)

打开[交互演示文件](docs/wifi-demo.html)，点击 **Download raw file**，再用浏览器打开下载的文件。无需安装 Python，就能切换频段、比较摆位或回放电波传播。图中显示仿真的相对场强，无法据此预测网速。

## 两个雷达实验

**05 · 回波能告诉我们目标有多远吗？** 打开[离线实验](docs/radar-demo.html)，点击 **Download raw file**，再用浏览器打开下载的文件。20 个场景可比较距离、材质和形状的影响。选择「双目标」，把距离差设为 48 厘米，从短脉冲切到长脉冲，观察两个回波峰如何合成一个。[实验结果](docs/devlog/12_radar_echo.md) · [复现步骤](examples/README.md#radar)

**06 · 回波来自哪个方向？** 16 阵元相控阵从 −36° 扫到 +36°，共扫描 19 个方向。三个圆柱都位于扫描角上，NumPy 和 MLX Metal 检测到的距离和方位一致。[静态成像图](docs/assets/phased_array_radar.png) · [结果与局限](docs/devlog/13_phased_array_radar.md) · [复现步骤](examples/README.md#phased-array)

![相控阵逐角扫描，距离–方位图上依次出现三个回波峰](docs/assets/phased_array_radar_scan.gif)

---

## 项目亮点

在 Apple Silicon Mac 上模拟电磁波传播、优化二维器件或计算谐振灵敏度。MLX 可在 Metal 或 CPU 上执行单精度时域步进，NumPy 和 SciPy 在 CPU 上执行双精度谱拟合和稀疏求解。

1. **可微 2D FDTD（`fdtd`）**。支持 Yee 网格 TM/TE 步进与 CPML，TM 模式提供反向场重建伴随法（参考 *arXiv:2609.30039*）。默认关闭周期检查点，保存框内末态场和每一步的四条边界磁场。若框内有 $N_{\text{box}}$ 个网格单元，周长为 $P$ 个网格间距，则重建数据占用为 $O(N_{\text{box}} + N_t P)$。
2. **PNGF 低秩更新与鲁棒逆向设计（`pngf`）**：2D FDFD **预计算数值格林函数** + Woodbury 低秩更新（对标 *arXiv:2610.02821*），拓展**名义 / 过刻 / 欠刻 最差工况与均值加权优化**。
3. **高 Q 灵敏度估计（`extrap`）**。用 Matrix Pencil 拟合衰减模态，对外推频谱求导，同时报告保留的极点数、窗口衰减量和回退原因。

---

## 快速开始（Apple Silicon macOS）

使用 Python 3.11 或以上版本。旧标签 v0.1.0 的依赖配置有误，无法构建。请使用 [v0.1.1](https://github.com/mmmlikestomato/maxwell-mlx/releases/tag/v0.1.1)，详见[更新日志](CHANGELOG.md)。

[可执行 API 指南](docs/api.md) · [示例](examples/README.md) · [研究复现实验](docs/research.md) · [Meep 和 Ceviche 独立对照](benchmarks/comparison/README.md) · [反馈和支持](CONTRIBUTING.md) · [引用](CITATION.cff)

```bash
git clone --branch v0.1.1 https://github.com/mmmlikestomato/maxwell-mlx.git
cd maxwell-mlx
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python tools/verify.py cpu
```

---

## 阶段实测成果（Apple M3 · 16 GB）

- **Phase 1（2D FDTD + CPML）**：`mx.compile` 算子融合峰值达 **903.7 Mcells/s**（`256×256`，较 NumPy CPU **4.03×**；`1024×1024` 达 **681.9 Mcells/s / 3.28×**）；CPML 吸收反射低至 **-102.65 dB（TMz）/ -102.53 dB（TEz）**；PEC 腔体 $\text{TM}_{11}$ 误差 **0.124%**；离散 Yee 辛能量漂移 **$2.05 \times 10^{-7}$**。
- **Phase 2（反向场重建伴随 + 自由拓扑逆向设计）**：`256×256` 网格从 100 步扩至 1600 步实测 MLX 峰值内存为 **88.2 → 93.0 MiB**（实测较全历史 AD `838.19 MiB` 省 **9.02×**）；梯度与独立双精度差分误差 **$3.1\times 10^{-7}\text{–}3.6\times 10^{-7}$**（支持框外与框内软源）；**30.0 秒**在 M3 上跑完 100 轮 1.50–1.60 μm 宽带 90° 硅光波导弯头优化，**硬二值化传输率 98.64%**（独立双精度求解器 12,600 步 201 波长复核 **98.41%–98.89%**，3× 细网格 **98.59%**）。
- **Phase 3（PNGF 低秩更新 + ±50 nm 公差鲁棒加权优化 + GDSII）**：预计算仅 **0.86 秒**（工作集 **39.1 MiB** / 含重置快照 **78.3 MiB**），单次秩-8 试算 **0.0149 ms**，较全量 2D FDFD 单次求解提速 **2,041×**，复算精度 **$1.5 \times 10^{-14}$**；50:50 硅光功分器经 7.94 秒鲁棒加权优化后，设计区内 ±50 nm 四邻域刻蚀最差传输率从 **15.5% 跃升至 87.0%（提高 71.5 个百分点）**，并直接导出零像素偏差的二进制 `.gds` 与 `.svg` 版图。

### Phase 4 · 高 Q 灵敏度与可微频谱外推

[示例 03](examples/03_highq_cavity_extrap.py) 分别验证了二维腔体和合成双极点滤波器。

- **MLX 腔体，Q ≈ 160。** 取 2,459 步（$0.6\tau$）时，直接计算的灵敏度与 45,000 步参考结果相差 90.75%，外推后相差 **0.02%**。两者都用 $\Delta\varepsilon=0.002$ 的中心差分。示例另用前 12,000 个基线采样点估计谐振频率。
- **同拟合梯度对照。** 两种反传共用相同的精修极点和留数。固定种子、三个扰动方向、差分步长 `1e-5` 时，冻结近似的平均相对误差约为隐式 VJP 的 **1,151 倍**。[更新前的复核](docs/devlog/07_release_review.md)约为 2,500 倍。该比值随差分步长变化。
- **合成双极点滤波器，Q = 400。** 每轮短窗取 2,546 点，长窗取 16,807 点，**6.6 倍**指采样数之比。循环使用解析模型，未测量端到端 FDTD 耗时。45 轮 Adam 后，短窗方案的通带中点凹陷由 −3.86 dB 改善至 **−0.41 dB**，长窗直接法为 −0.44 dB。

使用外推频谱前，先检查 `used_extrapolation` 和 `fallback_reason`。模态难以分辨时，建议改变窗口长度和 SVD 阈值，比较保留极点数及梯度的稳定性。


---

## 开发进度与留档

- 总体方案与验收标准：[PLAN.md](PLAN.md)
- 数学推导与架构设计：[docs/design/](docs/design/)（已更新 [01_yee_cpml_mlx.md](docs/design/01_yee_cpml_mlx.md)、[02_reverse_reconstruction_adjoint.md](docs/design/02_reverse_reconstruction_adjoint.md)、[03_pngf_woodbury_robust.md](docs/design/03_pngf_woodbury_robust.md)、[04_implicit_matrix_pencil_sensitivity.md](docs/design/04_implicit_matrix_pencil_sensitivity.md)）
- 分阶段研发日志与踩坑记录：[docs/devlog/](docs/devlog/)（已更新 [00_setup.md](docs/devlog/00_setup.md)、[01_fdtd_mlx.md](docs/devlog/01_fdtd_mlx.md)、[02_reverse_adjoint.md](docs/devlog/02_reverse_adjoint.md)、[03_pngf_engine.md](docs/devlog/03_pngf_engine.md)、[04_highq_sensitivity.md](docs/devlog/04_highq_sensitivity.md)、[05_peer_review_fixes.md](docs/devlog/05_peer_review_fixes.md)、[06_cpu_metal.md](docs/devlog/06_cpu_metal.md)、[07_release_review.md](docs/devlog/07_release_review.md)、[08_phase4_hardening.md](docs/devlog/08_phase4_hardening.md)、[09_clean_install.md](docs/devlog/09_clean_install.md)）
- M3 实测性能基准：[benchmarks/](benchmarks/)（已更新 [phase1_m3_fdtd.json](benchmarks/phase1_m3_fdtd.json)、[phase2_memory_wall.json](benchmarks/phase2_memory_wall.json)、[phase2_waveguide_bend.json](benchmarks/phase2_waveguide_bend.json)、[phase3_pngf_splitter.json](benchmarks/phase3_pngf_splitter.json)、[phase4_highq_extrap.json](benchmarks/phase4_highq_extrap.json)）
