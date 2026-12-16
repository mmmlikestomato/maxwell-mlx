---
title: 'maxwell-mlx: Apple Silicon Native Differentiable Electromagnetics and Sub-Millisecond Inverse Design'
tags:
  - Python
  - computational electromagnetics
  - FDTD
  - FDFD
  - inverse design
  - adjoint method
  - Apple Silicon
  - MLX
authors:
  - name: Jianqiang Ma
    orcid: 0000-0000-0000-0000  # TODO: replace with your real ORCID before submitting
    corresponding: true
    affiliation: 1
affiliations:
  - name: University of Kassel, Kassel, Germany  # TODO: optionally add Faculty / Department
    index: 1
date: 16 December 2026
bibliography: paper.bib
---

# Summary

`maxwell-mlx` is an open-source Python package for differentiable 2D computational electromagnetics and nanophotonic inverse design built natively for Apple Silicon unified memory via Apple MLX [@mlx2023]. Designed to run full-wave inverse design locally on consumer 16 GB Apple Silicon laptops without requiring NVIDIA CUDA hardware, `maxwell-mlx` combines Metal GPU `float32` kernel-fused time stepping with Apple Accelerate CPU `float64`/`complex128` sparse and spectral linear algebra across three tightly integrated modules:

1. **`maxwell_mlx.fdtd`**: 2D $\text{TM}_z/\text{TE}_z$ Yee-grid Finite-Difference Time-Domain (FDTD) [@Yee1966] with Convolutional Perfectly Matched Layers (CPML) [@Roden2000], `mx.compile` Metal kernel fusion, physical current-density soft sources, unidirectional Huygens/TFSF slab-mode launchers, and a memory-wall-free **Reverse-Reconstruction Adjoint** inspired by @Park2026.
2. **`maxwell_mlx.pngf`**: 2D $\text{TM}_z$ Finite-Difference Frequency-Domain (FDFD) **Precomputed Numerical Green Function (PNGF)** engine with division-free Woodbury low-rank updates [@Nguyen2026], extended with **fabrication-robust Min-Max Direct Binary Search** across nominal, eroded, and dilated etch states, complex (lossy) permittivity updates, and zero-dependency SVG and binary GDSII v6.0 layout export.
3. **`maxwell_mlx.extrap`**: Differentiable **Hua–Sarkar Matrix Pencil** [@Hua1990] late-time spectral extrapolation for high-$Q$ resonant sensitivities [@Kim2026], featuring Z-transform Region-of-Convergence (ROC) safe direct-only fallback, Golub–Pereyra Variable Projection [@Golub1973] pole polishing, and an exact preconditioned analytic-Hessian Implicit-Function-Theorem vector–Jacobian product (VJP).

# Statement of Need

Gradient-based electromagnetic inverse design enables compact, high-efficiency photonic and RF devices, yet modern differentiable solvers are overwhelmingly optimized for CUDA-first workflows or heavy CPU clusters. Researchers and students working on Apple Silicon (M1–M4) laptops face either sluggish CPU execution, unsupported GPU backends, or out-of-memory failures when storing full forward FDTD time histories for reverse-mode automatic differentiation.

Furthermore, three practical algorithmic bottlenecks repeatedly hinder small-scale local workflows: (i) $O(N_t N_x N_y)$ adjoint memory growth in time-domain optimization, (ii) prohibitive sparse-factorization costs when evaluating morphological lithography tolerances in frequency-domain discrete optimization, and (iii) delayed convergence of high-$Q$ FDTD sensitivities, which require $T \ge 6.6\tau$ versus $4.6\tau$ for field magnitudes [@Kim2026]. `maxwell-mlx` addresses all three bottlenecks in a lightweight, thoroughly verified package with minimal dependencies (`mlx`, `numpy`, `scipy`).

# State of the Field

Established open-source electromagnetic packages such as Meep [@Oskooi2010] provide mature C++/Python FDTD capabilities with adjoint support, while Ceviche [@Hughes2019] introduced automatic differentiation for 2D FDTD and FDFD in Python. More recently, CUDA-oriented frameworks such as TorchFDTD [@Park2026] demonstrated memory-efficient discrete adjoints on datacenter GPUs. `maxwell-mlx` complements these ecosystems by targeting Apple Silicon unified memory natively through MLX (`mx.compile` and `mx.vjp`), pairing Metal GPU FDTD with double-precision CPU Green-function and spectral-extrapolation kernels, and adding fabrication-robust PNGF optimization and exact implicit-differentiation extrapolation with strict numerical contracts.

# Software Architecture and Key Algorithmic Contributions

## Memory-Wall-Free Differentiable 2D FDTD

`FDTD2D` implements functional, `mx.compile`-fused 2D $\text{TM}_z$ and $\text{TE}_z$ Yee+CPML steppers with material-aware CFL guards and physical electric/magnetic current sources (`source_mode="current"`, with legacy `"additive"` available). `ReverseAdjointFDTD2D` avoids storing full 2D forward trajectories by recording only the four one-cell-thick magnetic perimeter strips bounding the design region, reconstructing interior lossless Yee states backward in time, and applying the exact discrete linear transpose of the CPML stepper via `mx.compile(mx.vjp(...))`. Periodically stacking strips into contiguous buffers prevents MLX strided-view retention of parent Metal buffers, keeping peak Metal memory nearly flat from $N_t = 100$ to $1600$ steps (**88.2–93.0 MiB** on a $256 \times 256$ grid, **9.02×** lower than directly measured full-tape autodiff at **838.19 MiB**). Soft `PointSource2D` and `LineSource2D` injections inside the design box are undone exactly during backward reconstruction.

## Fabrication-Robust PNGF Engine and Layout Export

`PNGFEngine2D` performs a single sparse LU factorization of the symmetric-Dirichlet stretched-coordinate FDFD operator $A_0$ and precomputes the reduced design-region Green matrices $(Z_{\text{dd}}, Z_{\text{od}}, E_d, F)$. Any rank-$M$ permittivity update (real or complex) is evaluated via a division-free Woodbury identity without mutating state (`eval_update`), committed atomically (`commit_update`), and differentiated exactly across all design cells in $O(N_{\text{out}} N_{\text{des}} N_{\text{inc}})$. Because morphological erosion and dilation perturb only boundary cells, `run_pngf_dbs` evaluates nominal, over-etched, and under-etched masks directly from the nominal Green state for Min-Max lithography-robust design, with optional exact upper-bound screening (`fom_upper_bound`) and pure-Python SVG/GDSII v6.0 export (`maxwell_mlx.viz.export`).

## Implicit-Differentiation Matrix Pencil with ROC Safety

`extrapolate_dft` and `extrapolate_dft_vjp` complete truncated late-time FDTD signals analytically while addressing three numerical failure modes:
1. **Z-transform ROC fallback**: Dominant poles whose dimensionless window decay $-\operatorname{Re}(s_k)T_{\text{win}}$ falls below `min_window_decay` (e.g., DC, undamped, or growing signals) trigger a consistent direct-only DFT fallback in both forward and VJP calls rather than unit-circle clamping.
2. **Preconditioned analytic Hessian**: Matrix Pencil poles are polished via SVD-stabilized Levenberg–Marquardt to the Golub–Pereyra Variable-Projection stationary point, then differentiated via the exact split analytic Hessian $H_{\theta\theta} = J_1^T J_1 + H_{\text{curv}}$ solved in $J_1$-whitened SVD coordinates without squaring $\kappa(J_1)$, combined with an IEEE-754 backward-error residual noise-floor guard that eliminates roundoff-induced indefinite curvature on ultra-close poles.
3. **Conditioning diagnostics**: `ExtrapolationResult` exposes `used_extrapolation`, `fallback_reason`, `retained_rank`, `min_window_decay_observed`, `hessian_cond`, and `stationarity_grad_norm` to surface Rayleigh-limit and Cramér–Rao-bound sensitivity limits [@Hua1990].

# Verification and Benchmarks

All modules are verified by an automated `pytest` suite running on both explicit CPU and Apple M3 Metal GPU backends, cross-checked against independent `float64` NumPy FDTD and `complex128` SciPy FDFD reference solvers:

- **FDTD + CPML (`Apple M3, 16 GB`)**: Peak throughput **903.7 Mcells/s** at $256 \times 256$ (**4.03×** over NumPy CPU) and **681.9 Mcells/s** at $1024 \times 1024$; CPML reflections **-102.65 dB ($\text{TM}_z$)** and **-102.53 dB ($\text{TE}_z$)**; PEC $\text{TM}_{11}$ error **0.124%**; Yee symplectic energy drift **$2.05 \times 10^{-7}$**; worst relative $L_2$ error across 16 heterogeneous lossy TM/TE/PML/compiled cases **$1.25 \times 10^{-5}$** vs. `float64` reference.
- **Reverse-Reconstruction Adjoint**: Pixel-by-pixel agreement **$< 10^{-5}$** vs. full-tape `mx.grad` and **$3.1 \times 10^{-7}$–$3.6 \times 10^{-7}$** vs. independent `float64` central differences (both outside and inside the design box). A broadband 1.50–1.60 μm hard-binary $90^\circ$ silicon waveguide bend converges in **30.0 s** on M3 to **98.64%** weighted transmission (independently verified at **98.41%–98.89%** across 201 wavelengths over 12,600 steps and **98.59%** under 3× mesh refinement).
- **PNGF Robust Inverse Design**: On a $104 \times 84$ 50:50 silicon power splitter ($N_{\text{des}} = 1600$), precomputation takes **0.86 s** (**39.1 MiB** active / **78.3 MiB** total with reset snapshot), rank-8 single-trial evaluation takes **0.0149 ms** (**2,041×** faster than a 30.32 ms full FDFD solve) with **$1.5 \times 10^{-14}$** relative error. Robust Min-Max DBS runs in **7.94 s** and raises worst-case discrete $\pm 50\text{ nm}$ design-region etch transmission from **15.50%** to **87.04%** (**+71.5** percentage points), with zero-pixel-error verified SVG and GDSII v6.0 output.
- **High-$Q$ extrapolation.** On the MLX cavity ($Q = 159.9$), the 2,459-step ($0.6\tau$) sensitivity estimate differed from the 45,000-step central-difference reference by **0.02%** with extrapolation and **90.75%** with direct DFT. Both used the same permittivity increment of 0.002. In a separate double-precision check, the implicit VJP combined with a stored-state reverse pass gave **0.00065%** relative $L_2$ error across 99 cells against a discrete frequency-domain derivative. At pole separations of 0.0004 and 0.0001 (`sv_tol=1e-10`), relative errors were **0.00070%** and **0.00293%**. For a seeded noisy single-channel signal, the frozen approximation and implicit VJP used identical polished fits. Their mean relative errors over three directions at finite-difference step $10^{-5}$ were $4.61\times10^{-3}$ and $4.01\times10^{-6}$, respectively.

# Acknowledgements and AI-Assisted Development Disclosure

Generative AI coding assistants were used during development for implementation scaffolding, test drafting, numerical peer-review diagnostics, and manuscript language editing. The author defined the project architecture and scientific scope, verified all mathematical derivations, benchmarks, and double-precision reference checks, and takes full responsibility for the software and manuscript.

# References
