# `maxwell-mlx` Master Plan

> Architecture, phased milestones, numerical verification gates, M3 16 GB resource budget, and documentation strategy.

## Current direction

Follow the [v0.3–v0.6 implementation plan (Chinese)](docs/roadmap.md) for upcoming 2D inverse design work. See the [Studio release readiness review](docs/devlog/studio02.md) before extending the editor with GUI21. The original phases below retain their numerical acceptance criteria.

## Phases & Numerical Acceptance Gates

| Phase | Core Deliverable | Mandatory Verification Gate (`pytest` / `benchmarks`) | Archiving Outputs |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Repo skeleton, lightweight venv (`mlx/numpy/scipy/matplotlib/pytest`), CI | MLX detects M3 Metal GPU; `mx.grad` smoke test passes; venv < 2 GB | `docs/devlog/00_setup.md` |
| **Phase 1** | MLX 2D TMz/TEz FDTD + CPML + Mode/Gaussian source + DFT monitor | PML reflection < -60 dB; PEC cavity eigenfrequency error < 0.5%; M3 GPU vs NumPy CPU Mcells/s table | `docs/design/01_yee_cpml_mlx.md`, `docs/devlog/01_fdtd_mlx.md`, wave GIF |
| **Phase 2** | Boundary-recorded Reverse-Reconstruction Adjoint (`2609.30039`) + 2D topology opt | Adjoint vs central FD relative error < 1e-3 (f32); flat $O(N_{\text{cell}})$ vs linear $O(N_t N_{\text{cell}})$ memory curve; 90° bend transmission > 95% | `docs/design/02_reverse_reconstruction_adjoint.md`, `docs/devlog/02_reverse_adjoint.md`, topology GIF |
| **Phase 3** | 2D FDFD PNGF precomputation + Woodbury low-rank updates (`2610.02821`) + Fabrication-Robust Min-Max + SVG/GDSII | PNGF vs full FDFD error < 1e-9; sub-ms per update; 50:50 splitter design < 60 s on M3; robustness gain under ±20 nm etch bias | `docs/design/03_pngf_woodbury_robust.md`, `docs/devlog/03_pngf_engine.md`, splitter plots |
| **Phase 4** | High-Q FDTD delayed sensitivity convergence (`2610.28496`) + Implicit-Diff Matrix Pencil in-the-loop | Reproduce $(1+T/\tau)e^{-T/\tau}$ curve; reduce weak-port sensitivity error to < 2% at short $T$; eliminate dual-pole over-coupling shift | `docs/design/04_implicit_matrix_pencil_sensitivity.md`, `docs/devlog/04_highq_sensitivity.md`, comparison plots |
| **Phase 5** | Polished `README.md` / `README_zh.md`, CI badge, bilingual technical articles, optional Typst PDF whitepaper | Clean clone + 3-step install passes all tests and flagship examples | `v0.1.0` GitHub Release |

## Hardware Guardrails (Apple M3 · 16 GB RAM · ~43 GB Free SSD)

- **Heterogeneous Precision Rule**: MLX Metal GPU executes `float32` Yee stepping & reverse reconstruction; M3 CPU (Apple Accelerate) executes `float64` sparse LU (PNGF) and SVD (Matrix Pencil).
- **Memory Ceiling**: Peak working set ≤ 4 GB (design-region size $N_{\text{des}} \le 4000 \implies Z < 250\text{ MB}$).
- **Disk Ceiling**: `.venv` ≤ 1.5 GB; committed `docs/assets/` ≤ 30 MB; large scratch arrays gitignored under `tmp/`.
