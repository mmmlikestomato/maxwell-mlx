# PERF19 · 尾延迟和进程内存复验

2026-12-18，Codex，12eb05c 加开发增量。沿用 PERF18 的 M3、Float32、原网格与门槛。小网格各 5 轮，每轮 40 对，单双交替先后，至少 4 轮 P90/P50 和 P90 同时下降才判稳定改善。MZI 两组反序独立进程，分别预热一次、实测五次，检查 RSS 是否同向变化。保留所有结果。

[配对脚本](../../benchmarks/perf19.py)每轮先预热四对，再交替测量。计时包括 FDTD2D.run 到三分量回传，不含断言和外层堆叠，与 [PERF18](perf18.md) 的墙钟统计范围略有差异。每对逐元素核对 Ez、Hx、Hy。各轮 P50、P90、比值及逐次毫秒与 MLX MiB 保存在 [PEC](perf19_data/pec.json) 和 [CPML](perf19_data/pml.json)。MZI 复用 PERF18 的原始 standard 末场作精度参照，仅重新计时 tiled-api 和 auto。各进程单独记录 RSS，不将 MLX 分配计数解释成整机内存。

```bash
out=$(mktemp -d)
py=.venv/bin/python
"$py" benchmarks/perf19.py "$out"
"$py" benchmarks/perf18.py "$out" mzi base
for i in 1 2; do
  mkdir "$out/$i"
  cp "$out/mzi-gpu-base.npz" "$out/$i/"
  if [ "$i" = 1 ]; then order="tiled-api auto"; else order="auto tiled-api"; fi
  for e in $order; do "$py" benchmarks/perf18.py "$out/$i" mzi "$e"; done
done
```

以上复现命令使用 Bash，在新目录重新生成 MZI 参考。

## 结果

下表均为 tiled → auto，小网格汇总 200 对，峰值取测量段最大值。MZI 的 [第一组](perf19_data/1/) 先测 tiled，[第二组](perf19_data/2/) 先测 auto。

| 算例 | 中位 ms | P90 ms | MLX MiB | RSS MiB |
|---|---|---|---|---|
| PEC | 4.97 → 4.33 | 6.54 → 6.35 | 22.88 → 7.25 | 同进程 |
| CPML | 9.43 → 7.92 | 12.93 → 12.26 | 28.27 → 9.39 | 同进程 |
| MZI 1 | 746.30 → 600.12 | 791.91 → 667.44 | 292.29 → 83.04 | 124.19 → 158.52 |
| MZI 2 | 716.40 → 619.15 | 783.90 → 632.75 | 292.29 → 83.04 | 165.59 → 160.05 |

400 对小网格末场逐元素相同，MZI 三分量相对差均为零。两组小网格的绝对 P90 均下降，但每种只有 3/5 轮同时降低 P90 和 P90/P50，低于 4/5 门槛。MZI 的 MLX 峰值两轮均下降，RSS 变化方向相反。保留按需启用策略。下一步拆分提交、等待和主机回传耗时，按窗口深度分析尾延迟。仅新增计时脚本，数值代码与 PERF18 全套回归时相同。
