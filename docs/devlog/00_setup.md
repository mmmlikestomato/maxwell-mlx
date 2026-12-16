# Devlog 00 — Phase 0: Repository Setup & Apple M3 MLX Baseline

- **Date**: 2026-12-16
- **Phase**: Phase 0 (Scaffolding, Environment & Smoke Verification)

## 1. Hardware & Runtime Baseline (Measured)

| Metric | Measured Value |
| :--- | :--- |
| Host Machine | Apple M3 (`arm64`, 8 cores: 4P + 4E) |
| Unified Memory | 16.0 GB (MLX recommended working set: **11.84 GB**) |
| OS / Python | macOS 27.2 (`Darwin 27.2.0`) · Python 3.13.2 |
| Core Stack | `mlx 0.32.5` (`mlx-metal 0.32.5`), `numpy 2.5.5`, `scipy 1.18.1`, `matplotlib 3.11.2`, `pytest 9.2.0` |
| MLX Default Device | `Device(gpu, 0)` (`metal_available = True`) |
| `.venv` Disk Footprint | **481 MB** (well below the 1.5 GB guardrail) |

## 2. Architecture & Design Decisions

1. **Why Apple MLX?**
   - GitHub survey (`gh-radar` + direct searches for `"FDTD mlx"`, `"electromagnetic mlx"`, `"maxwell mlx"`) showed **zero** existing MLX differentiable electromagnetic solvers, whereas CUDA/JAX-first solvers (`fdtdx`, `beamz`, `rfx`) dominate Linux/NVIDIA.
   - Adopting a **heterogeneous precision split** plays directly to Apple Silicon unified memory:
     - **Metal GPU (`float32`)**: MLX Yee-grid FDTD time-stepping & boundary-recorded reverse-reconstruction adjoint (*arXiv:2609.30039*).
     - **M3 CPU Accelerate (`float64`)**: SciPy sparse LU precomputation for PNGF (*arXiv:2610.02821*) and SVD-based implicit-differentiation Matrix Pencil for high-Q sensitivity extrapolation (*arXiv:2610.28496*).

2. **Pitfalls Caught Early**
   - `mx.metal.device_info()` is deprecated in MLX `0.32.5` in favor of `mx.device_info()`; updated `_device.py` with backward-compatible fallback so runtime output stays warning-free.
   - Virtualized/headless macOS runners (such as GitHub Actions `macos-15`) do not expose Metal GPU passthrough; configured `MLX_DEFAULT_DEVICE=cpu` in `.github/workflows/ci.yml` so CI runs cleanly on push while local Apple Silicon runs natively on `Device(gpu, 0)`.

## 3. Verification Results

- `pytest tests/test_smoke.py`: **2 passed in 0.92s** (verified `device_summary()` and `mx.value_and_grad()` on M3 Metal GPU).

## 4. Next Up — Phase 1

Build `maxwell_mlx.core` + `maxwell_mlx.fdtd`:
- Vectorized 2D TMz / TEz Yee grid in MLX (`float32` + `mx.compile`)
- Stretched-coordinate CPML (target reflection < -60 dB)
- Gaussian/CW/Mode source + DFT/S-parameter monitors
- Analytical PEC cavity eigenfrequency check (< 0.5% error) + M3 Metal GPU vs NumPy CPU throughput benchmark + wave propagation GIF.
