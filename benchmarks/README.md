# Benchmarks

Reproducible Apple M3 16 GB performance, memory, and accuracy benchmarks (added in Phases 1–4).

- [Isolated example replay](../examples/README.md) runs examples 00–03 in a new directory.
- [Solver comparisons](comparison/README.md) check cavity frequencies against Meep and complex fields and a dielectric sensitivity against Ceviche.
- [Weak-mode study](../docs/research.md) compares matched-fit derivatives to both local finite differences and a noise-free analytical reference.
- [Verification and feedback](../docs/feedback.md) explains how to report successes and discrepancies.

## Radar experiments

- [Pulse radar](radar_echo.json) records the echo delays, ranges and peak amplitudes for [20 scenes](../docs/devlog/12_radar_echo.md). The [offline lab](../docs/radar-demo.html) includes the waveforms and field animations.
- [Phased array](../docs/devlog/13_phased_array_radar.md) includes complete [NumPy](phased_array_radar.json) and [MLX Metal](phased_array_radar_metal.json) scans. Each JSON stores 19 × 1,830 × 16 receiver samples, the range–bearing map and detections. Use the [NumPy broadside frames](phased_array_field_frames.npz) to [regenerate the figures](../examples/README.md#phased-array).
