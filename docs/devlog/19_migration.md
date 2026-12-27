# 19 · T07 示例迁移

2026-12-17 · Codex · 12eb05c 加本地增量。示例 00–06 的前向计算使用 Simulation。保留原脚本、应用图、伴随、PNGF 搜索、尾部拟合和雷达 NumPy 对照。05 的距离仍使用 ((k+1)dt−脉冲峰值时间)/2。04–06 长度单位为米。新增[迁移检查](../../benchmarks/check_migration.py)和[自动测试](../../tests/test_migration.py)，源码包清单加入测试需要的 02。

## 重算与归档对照

按[预设容差](../architecture/migration_plan.md)验收。Apple M3、Python 3.13.2、MLX 0.32.5，CPU、Metal 各 104 项通过，无跳过和失败。示例和部分测试同时运行，不引用本轮计时作性能证据。

|案例|实测与参考|
|---|---|
|00|240 × 200，420 步，真空与圆柱末场绝对峰值 0.020876、0.031616。各自对照旧内核，三分量、42 帧及步号逐元素一致。|
|05|空场与金属板的接收记录、末场和帧与旧解相同。4 m 测得 4.0351 m，允许 0.05 m。回波对 NumPy 相对二范数 3.145e-6，限 1e-3。全部 20 组距离和已舍入峰值与历史 JSON 一致。|
|06|重算 19 × 1830 × 16 接收记录，与历史 Metal 逐元素一致，对历史 NumPy 相对二范数 1.587e-6，限 2e-6。−20°、4°、24° 对应 5.70、6.60、7.40 m，最大偏差 0.10 m，限 0.11 m。两后端共享步进。|
|04|重算空场、六点和关门，全部七个评分与原记录差为零，C 点胜出。未重做动画及可选审计。|
|02|稳健最差透射 87.04%，与归档相差 0 点，允许 0.1 点。全解相对差 1.214e-14，限 1e-9。|
|01|100 轮，硬二值透射 98.64%，偏差 0 点，允许 0.1 点。|
|03|九窗口梯度误差最大 0.0002，限 0.001。三种陷波 −3.86、−0.41、−0.44 dB，均匹配至两位小数，限 0.05 dB。|

## 从仓库根目录复验

使用已安装当前源码与测试依赖的环境。check_examples 在新目录复制脚本。测试中的历史雷达重放独立于下列完整扫描。

```bash
out=$(mktemp -d)
python -I benchmarks/check_migration.py --out "$out/verified"
python -I examples/05_radar_echo.py --backend mlx --out "$out/radar"
python -I examples/06_phased_array_radar.py --backend mlx --out "$out/scan/result.json"
python -I examples/04_wifi_apartment.py --out "$out/wifi" --no-animation
python -I benchmarks/check_examples.py --out "$out/legacy" > "$out/examples.json"
python -I tools/verify.py cpu --report "$out/cpu.json"
python -I tools/verify.py gpu --report "$out/gpu.json"
```

下一项 T09。T08 持续复验，性能和峰值内存需独占设备另测。
