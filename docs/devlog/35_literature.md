# 35 · 双间隙公差
2026-12-17 · Codex · 12eb05c 加本地增量。先查论文，再对照 34。独立复验另交。

论文雷达双源检索，核对 arXiv 摘要。引用数为 OpenAlex 检索快照。

- [Dapogny 等，JCP 2026](https://arxiv.org/abs/2507.21574)，7 引。Optimize against uncertain probability laws. 用有限样本构造名义分布，再考虑分布不确定性。当前没有测量分布，暂用有限集合最坏值。
- [Arrieta 等，SMO 2026](https://arxiv.org/abs/2507.16108)，6 引。Derive filter parameters from the target length scale. 从制造尺度推导滤波参数。分层问题直接约束最小格数，滤波方法留给二维解复用器。
- [Azimi 等，SMO 2026](https://arxiv.org/abs/2603.11505)，4 引。Model geometry-dependent fabrication variation. 制造误差随局部形状变化。分别扰动两间隙，避免单一偏差遗漏同向变化。

术语：distributional robustness 分布鲁棒性、nominal law 名义分布、minimum length scale 最小特征尺度、binarization 二值化、over-etching 过刻蚀。

工程假设（未复现论文算法）：固体不随间隙补偿，左右各偏移 −1/0/+1 格，叠加外层反向偏差。实际总长 30–80 格，名义间隙 2–8 格。频率 0.9–1.1 每 0.005 采样，保留原宽度及损耗。沿用 R≤5%、T≥85%。

## 设计结果

参考 [Meep 多频最坏值设计](https://meep.readthedocs.io/en/latest/Python_Tutorials/Adjoint_Solver/)。本项目用整数差分进化，每轮追加反射最高和透射最低的工况，重复出现时停止。运行 `python benchmarks/gap_match.py`，使用 NumPy 与 SciPy。条件顺序为宽度、频率、Debye 增量、外层偏差、左间隙偏差、右间隙偏差。

- 34 原结构在扩展集 8856/8856，Rmax 4.66963%，Tmin 85.49458%。
- 新结构 [13,8,36,8,13]，外层与中心高频介电率 2.602662387144934、3.9999991987183527，8856/8856，Rmax 4.52686%，Tmin 85.47314%。两项最小余量由 0.33037 增至 0.47314 个百分点。
- 最差反射对应 [0.8,0.9,0.1,-1,-1,-1]，最差透射对应 [0.8,1.1,0.175,1,1,-1]。两个瓶颈不同。未证明连续带宽、全局最优或固定总长下的公差。下一步考虑间隙变化由中心层补偿。
