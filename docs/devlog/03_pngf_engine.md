# Devlog 03 — Phase 3: PNGF Sub-Millisecond Engine, ±50 nm Robust 50:50 Splitter & GDSII Export

- **Date**: 2026-12-16
- **Phase**: Phase 3 (`pngf/fdfd2d.py`, `pngf/engine.py`, `pngf/optimizers.py`, `viz/export.py`)

## 1. What Was Built

- **`maxwell_mlx.pngf`**:
  - `FDFDGrid2D` + `build_tmz_curl_operator` + `solve_tmz_fdfd`: 2D $\text{TM}_z$ sparse FDFD solver with stretched-coordinate PML (`float64`/`complex128` via SciPy SuperLU on Apple M3 CPU).
  - `DesignTileMap` & `PNGFEngine2D`: single-pass sparse LU Green matrix precomputation + division-free rank-$M$ Woodbury trial evaluation (`eval_update`), commit (`commit_update`), non-mutating arbitrary-mask evaluation (`eval_design_eps`), and free $O(N_{\text{des}})$ exact adjoint gradients (`output_gradients`).
  - `run_pngf_dbs`: Connectivity-Aware DBS (Algorithm S2 of *arXiv:2610.02821*) extended with **±1-cell Erosion / Nominal / Dilation Min-Max Fabrication-Robust Optimization** + upper-bound fast rejection.
- **`maxwell_mlx.viz.export`**:
  - Zero-dependency pure-Python `export_layout_svg` (run-length merged polygons) and spec-compliant binary **GDSII Stream Format v6.0** writer `export_layout_gds` (opens directly in KLayout).

## 2. Verification & M3 Benchmark Telemetry

All tests in `tests/test_pngf.py` passed on the first run:
- Rank-1, rank-8, and dense eroded/dilated Woodbury updates vs fresh full-wave FDFD: **< $10^{-10}$** (final splitter verification: **$1.51 \times 10^{-14}$**).
- Free $O(N_{\text{des}})$ adjoint gradients vs `float64` central finite differences: **< $10^{-7}$**.
- Binary GDSII v6.0 header/ENDLIB structure & SVG output validated.

### Flagship Showcase #2: 50:50 Silicon Photonic Power Splitter (`104×84` grid, `20×20` 100 nm tiles, λ = 1.55 μm)

Data archived in `benchmarks/phase3_pngf_splitter.json`:

| Metric | Standard PNGF DBS (Nominal Only) | Robust Min-Max PNGF DBS (±50 nm) |
| :--- | ---: | ---: |
| Precompute Time / Green RAM | 0.86 s / 39.1 MB | *(reused 0.0 s)* |
| Full FDFD vs PNGF Single Trial | 30.32 ms vs **0.0149 ms (2,041×)** | 30.32 ms vs **0.0149 ms (2,041×)** |
| Optimization Wall Time (Evals) | **0.34 s** (1,414 evals) | **7.94 s** (4,001 evals) |
| **Over-Etched (-50 nm)** | 15.50% | **87.04%** *(+71.54%)* |
| **Nominal (0 nm)** | **97.02%** | **90.32%** |
| **Under-Etched (+50 nm)** | 75.92% | **87.04%** *(+11.12%)* |
| **Worst-Case (±50 nm)** | 15.50% | **87.04%** *(+71.54% gain)* |

## 3. Packaging & Engineering Notes

- **Lazy MLX imports**: Refactored `maxwell_mlx/__init__.py` and `maxwell_mlx/core/__init__.py` with PEP 562 `__getattr__` lazy loading so pure CPU/SciPy modules (`maxwell_mlx.pngf`, `maxwell_mlx.core.modes`, `maxwell_mlx.viz.export`) import cleanly even in headless/sandboxed environments without Metal GPU access.
- **Port-preserving morphological erosion/dilation**: Running `binary_erosion`/`binary_dilation` on the design mask embedded inside the static waveguide background prevents artificial detachment at input/output waveguide junctions.

## 4. Visual & CAD Outputs

- 4-panel comparison figure: `docs/assets/phase3_pngf_splitter_robust.png`
- Manufacturable layouts: `docs/assets/phase3_splitter_robust.svg` (11.3 KB), `docs/assets/phase3_splitter_robust.gds` (10.4 KB)

## 5. Next Up — Phase 4

Build `maxwell_mlx.extrap` (High-Q FDTD Sensitivity Delayed Convergence & Differentiable Extrapolation, *arXiv:2610.28496*):
- Reproduce the exact $(1 + T/\tau)e^{-T/\tau}$ sensitivity error curve vs $e^{-T/\tau}$ on a high-Q 2D cavity and dual-pole coupled resonator
- Implement **Implicit-Differentiation Matrix Pencil** (eliminating the weak-port frozen-derivative error) inside the optimization loop
- Showcase #3 compares truncated and extrapolated optimization. See [the measured synthetic filter results](04_highq_sensitivity.md) for sample counts and residual center dips.
