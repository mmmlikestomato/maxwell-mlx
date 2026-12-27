# 21 · T08 总复验

2026-12-17 · Codex · Apple M3 16 GB、Python 3.13.2、MLX 0.32.5。基线 v0.1.1 12eb05c 与当前工作区增量。报告中的 checkout 只标识基线，未提交增量包括统一接口及本轮版本缓存。pip check 通过，显式 GPU 求和 523776。

[CPU](21_data/cpu-final.json) 和 [Metal](21_data/gpu-final.json) 初次各 104 通过，修复后各 105 通过，无跳过或失败。包括伴随梯度、频域全解、谱灵敏度、物理参考、归档重算与新进程重绘。示例 00–03 在修复前重算通过，弯道 98.64%。修复后复算真空、圆柱、空场和金属板，旧接口逐元素相等。雷达 4 m 测得 4.0351 m，对 NumPy 回波相对误差 3.145e-6。04–06 全场景沿用 [T07](19_migration.md)，本轮未重扫阵列。

## 成本

[脚本](../../benchmarks/check_forward_cost.py)串行启动独立进程。240 × 200 TMz，16 格 CPML，float32，420 步，单点源、单探针，无快照。每组预热一次，测五次。总计时从配置到返回，含末次同步和数组导出。循环使用原求解器计时。MLX 每次重置峰值，RSS 是含导入和预热的进程高水位，两者不能相加。

|后端与路径|总耗时中位数及范围 ms|循环中位数 ms|MLX 峰值 MiB|RSS MiB|
|---|---|---:|---:|---:|
|CPU 标签|116.24 (115.92–116.48)|115.43|85.89|156.19|
|CPU 旧接口|115.05 (114.71–115.34)|114.36|85.89|156.20|
|CPU 统一|117.18 (116.51–117.72)|115.87|85.89|158.06|
|Metal 标签|32.33 (30.63–34.13)|30.58|121.89|83.50|
|Metal 旧接口|33.60 (31.91–35.16)|32.40|117.95|83.58|
|Metal 统一|34.99 (32.75–38.50)|32.78|115.70|85.45|

[首轮](21_data/cost.json)统一接口 CPU 和 Metal 为 131.17、53.10 ms。单独测五次 git rev-parse HEAD 为 11.36–14.10 ms。现在每个进程首次构建结果时记录版本并缓存。切换提交后应重启解释器。首次调用仍有查询成本。[复测](21_data/final.json)中，同后端三个路径与两轮结果的三分量和探针哈希一致。相对当前旧接口，统一路径总耗时多 2.13 和 1.39 ms，包含额外的输入复制、校验、坐标和元数据构建。Metal 时间范围重叠，不据此推断普遍加速。原求解器文件与标签相同。

[独立脚本复跑](21_data/phase1_m3_fdtd.json)得到 PEC TM11 误差 0.124%，能量相对漂移 2.05e-7。[伴随内存](21_data/phase2_memory_wall.json)在 800 步实测全带 446.9 MiB、重建 90.7 MiB。1600 步全带仅为外推。未重新运行外部 Meep 和 Ceviche。

复用[阶段命令](../architecture/migration_plan.md)，两个历史 bench 脚本复制到临时目录的 benchmarks 下运行，预建同级 docs/assets。额外对照如下。

```bash
out=$(mktemp -d)
git archive v0.1.1 src | tar -x -C "$out"
python -I benchmarks/check_forward_cost.py "$out/src" > "$out/forward.json"
python -I benchmarks/check_migration.py --out "$out/verified"
```

下一项 T10 仅准备候选和论文材料，尚未进行发行或投稿。
