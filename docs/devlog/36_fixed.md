# 36 · 固定总长的双间隙补偿

2026-12-17 · Codex · 12eb05c 加本地增量。论文雷达 arXiv + OpenAlex，以下为 OpenAlex 摘要与引用快照。采用相关误差建模思路，未模拟沉积监控。

- [Inverse Problems in Science and Engineering 2017](https://doi.org/10.1080/17415977.2017.1395424)，25 引。Broadband monitoring correlates thickness errors. 在线光谱监控会使层厚误差相关。
- [Optics Express 2018](https://doi.org/10.1364/OE.26.024964)，19 引。Compensation depends on coating design. 数值制造实验可识别自补偿强的设计。
- [Coatings 2019](https://doi.org/10.3390/coatings9120809)，20 引。Compare error magnitude and compensation jointly. 需同时考察误差大小和相关性带来的利弊。

术语包括 thickness error 层厚误差、correlation 相关性、self-compensation 自补偿、broadband monitoring 宽带监控、deposition 沉积。

## 实现和结果

运行 [python benchmarks/fixed_match.py](../../benchmarks/fixed_match.py)，NumPy/SciPy。沿用 [35](35_literature.md) 的 8856 点。左右间隙变化 l、r 时，中心方案调整中心层 −l−r，外层方案分别调整同侧外层 −l、−r。原外层反向偏差保留。两者总长均为 78 格，dx=0.005。只守恒几何长度，材料不同导致传播相位变化。

固定间隙名义值 8、中心高频介电率 4。枚举外层 3–29 格，在 [1.5,4] 搜索外层高频介电率，每轮加入反射和透射最差点。保留全设计集最小余量最大的候选。

|补偿与设计|最大 R|最小 T|达标数|
|---|---:|---:|---:|
|中心，35 原参数|5.46869%|84.10200%|8832|
|中心，17/8/28/8/17，ε∞=2.5056894410（外层）|4.75617%|85.24379%|8856|
|外层，35 原参数|5.80553%|84.46077%|8838|
|外层，17/8/28/8/17，ε∞=2.5223225066（外层）|5.25026%|84.74980%|8846|

中心候选最差反射在宽度 0.8、频率 0.9、两隙均增一格。最低透射在宽度 0.8、频率 1.1、两隙反向偏移。要求中心厚度可按间隙总偏差调整到 26–30 格。未证明全局最优或连续带宽，未独立复验。下一步针对中心不可调的情况放开名义间隙和中心材料参数。
