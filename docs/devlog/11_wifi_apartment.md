# Devlog 11 — Where should the Wi-Fi router go?

2026-12-17 · maxwell-mlx 0.1.1 local candidate · Apple M3, 16 GB · Python 3.13.2 · MLX 0.32.5

[Run the example](../../examples/README.md) · [Source](../../examples/04_wifi_apartment.py) · [Measurements](../../benchmarks/wifi_apartment.json) · [Four maps](../assets/wifi_apartment.png)

## 一句话结论

在这套假想户型里，开门时六个选项中首选 C。路由器放在客厅靠近两扇卧室门的位置，相比客厅左下角 A，全屋弱区得分提高 **1.65 dB**。右卧室的 5 GHz 弱区改善了 3.71 dB，左卧室的 5 GHz 弱区却下降了约 2.05 dB。若只关心某个房间，最佳选择可能不同。

## What the simulation measures

A 6.0 × 4.8 m synthetic floor plan has two bedrooms, a living area and a kitchen. Coordinates start at the lower left. Each position emits one broadband Gaussian-modulated pulse. The existing TMz solver updates the electric and magnetic fields and accumulates the complex DFT at 2.4 and 5.0 GHz in one traversal. A strided two-axis monitor samples 300 × 240 points at 2 cm intervals. The field is a two-dimensional line-source solution.

Walls are 8 cm thick. The assumed relative permittivity and normalized conductivity are 2.25 and 16 for walls, 2 and 9 for the door. These are illustrative parameters. The length unit is one metre and frequencies in the solver are cycles per normalized time unit. Absorbing layers surround the plan. There are no floors, ceilings, people, furniture, antenna patterns, link budgets, channel interference or network traffic. Neither absolute received power nor throughput can be inferred.

At each frequency we normalize squared electric-field magnitude by the average in an empty-space annulus at 1.00 ± 0.02 m. The floor map uses a 7 × 7 moving average of linear squared magnitude before conversion to dB. Scoring excludes walls and an 8 cm guard around their rectangles and the optional door panel, leaving the same 58,432 samples for every placement. P10 is the tenth percentile across those samples. A higher P10 means stronger coverage near the lower end of the distribution. Rank by the lower of the two band-specific P10 values. Each frequency uses its own air calibration, so comparisons describe changes in normalized coverage, not absolute differences in antenna output between bands.

| Position | x, y (m) | P10 at 2.4 GHz (dB) | P10 at 5 GHz (dB) | Score (dB) |
|---|---|---:|---:|---:|
| C · living area near both doors | 3.00, 1.96 | −11.20 | −10.08 | −11.20 |
| B · living area | 2.20, 1.20 | −11.96 | −12.38 | −12.38 |
| A · corner | 0.60, 0.60 | −12.85 | −12.72 | −12.85 |
| E · right bedroom | 4.48, 3.60 | −11.70 | −13.01 | −13.01 |
| D · left bedroom | 1.52, 3.60 | −12.89 | −14.29 | −14.29 |
| F · kitchen | 5.20, 1.20 | −15.68 | −15.99 | −15.99 |

At C, closing only the left bedroom door changes the left room's median from −7.34 to −8.12 dB at 2.4 GHz and from −6.10 to −7.36 dB at 5 GHz. At the same time the left room's P10 rises at both frequencies. A room median and its weak spots need not move together. Only C was tested with this door closed.

## What maxwell-mlx made practical on the M3

- **Two frequencies in one run.** One shared calibration plus six open-door simulations took 50.55 s on Metal including setup, scoring and calibration. The closed-door simulation, timing study, animation, validation and rendering are separate. No separate single-band timing baseline was measured.
- **Streaming frequency extraction.** Storing 3,573 real float32 samples at every one of the 72,000 receiver points would require 981.35 MiB. The two complex running sums use four float32 planes (1.10 MiB) plus about 0.055 MiB of phase tables. This is a storage calculation for the monitor only. It excludes solver state, work buffers, output conversion, animations and runtime overhead. It is not a measurement of peak memory.
- **Measured device comparison.** The same compiled MLX solver, geometry C, sources, two DFT frequencies, 1,264 × 1,024 grid and 3,573 steps were used on both devices. Each timed solve followed a 71-step warm-up. Device order was Metal/CPU, CPU/Metal, Metal/CPU. Elapsed time spans the full call to `FDTD2D.run`, including final synchronization and returned arrays. Solver construction and figure generation are excluded.

| Device | Trial 1 (s) | Trial 2 (s) | Trial 3 (s) | Median (s) |
|---|---:|---:|---:|---:|
| MLX CPU | 24.56 | 27.40 | 27.83 | 27.40 |
| MLX Metal | 6.38 | 6.85 | 7.01 | 6.85 |

The ratio of median times is **4.00×** on this workload. Across all three pairs and both frequencies the maximum relative L2 difference between the complex field maps was **1.42e−6** with the CPU result as reference. This checks backend agreement. It does not establish accuracy against a measured apartment, a different solver or a commercial product.

## Checks and boundaries

- At a 4 mm mesh with fresh air calibration, C still leads the six positions. Its gain over A is 1.65 dB. A and E exchange ranks. The small gap between them is not robust.
- Extending the simulation from about 40 ns to 60 ns at 5 mm gives a C–A gain of 1.64 dB. Only those two positions were repeated. Neither sensitivity check proves pointwise convergence of the interference pattern.
- The [monitor regression](../../tests/test_wifi_monitor.py) compares both streaming complex maps with a direct transform of all saved fields on a small lossy grid. The limit is a relative L2 difference below 1e−5 per frequency. Full local checks including the executable API guide passed on CPU and Metal (48/48 each).
- The animation shows 73 subsampled snapshots of the broadband pulse, with 4 × 4 block maxima of absolute electric field and a fixed log brightness scale. The coverage plots show the separate spectral measurements. Neither depicts measured network traffic.

Run `python -I examples/04_wifi_apartment.py --audit --out /tmp/wifi-audit` from the checkout with the development extra installed. The output path must be new. The report, charts, fields, timing trials and refinement results stay in that directory. The repository retains the comparison figure and numerical summary. All results are internal benchmarks.

## Public demo check · 2026-12-17

The [offline comparison](../wifi-demo.html) and [README animation](../assets/wifi_overview.gif) use the saved results above. For display, the interactive maps average 2 × 2 samples of smoothed linear power and quantize the range −20 to +8 dB. The room readouts use the original sample statistics. The pulse replay uses 73 frames at 100 × 80 pixels with log-scaled peak magnitudes. Switching views does not run the solver.

The public checkout based on `6275699` excludes the local submission work and its extra API guide test. All 47 tests passed on the M3 with MLX explicitly set to CPU (6.22 s) and then Metal (8.93 s). Browser checks covered changing bands, selecting a different router, closing the door at C and playing and pausing the pulse. At 5 GHz, A → C raises whole-home P10 by 2.65 dB using unrounded values. The 1.65 dB placement gain uses the weaker of the two bands.
