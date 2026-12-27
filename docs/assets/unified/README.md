# Seven experiments · 七个实验

Each animation uses a fixed scale. Signed fields share one absolute peak within each movie. The progress bar counts recorded frames. 横轴和纵轴保留物理单位，进度条表示帧序。

|Experiment / 实验|What changes / 变化量|
|---|---|
|[00 Scattering · 介质散射](00_scattering.gif)|Vacuum and cylinder, same time · 真空与圆柱同步传播|
|[01 Bend · 波导弯道](01_bend.gif)|Optimization iteration · 每个设计均取第 460 步，最后显示二值设计|
|[02 Splitter · 分束器](02_splitter.gif)|Robust objective and layout · 每十次接受更新取样，末帧为最终布局|
|[03 Cavity · 高 Q 腔](03_cavity.gif)|Record length in decay times · 九个记录长度对应的相对误差|
|[04 Wi-Fi · 室内覆盖](04_wifi.gif)|Six positions, then door closed · 六个位置与最佳位置关门对照，色标 −30 至 5 dB|
|[05 Echo · 脉冲雷达](05_echo.gif)|Plate minus air · 约 13–40 ns 的散射场，橙点标出收发位置|
|[06 Array · 相控阵](06_array.gif)|19 steering angles · 逐角累积，白色区域尚未扫描，色标 −40 至 0 dB|

Follow the [migration commands](../../devlog/19_migration.md) first. With the same shell variable `out`, run the following from the repository root. 先按迁移说明生成数据，再执行以下命令。两次输出使用新目录。

```bash
python -I tools/animation_data.py "$out/optimization"
python -I tools/animate_examples.py "$out" "$out/optimization" "$out/movies"
```
