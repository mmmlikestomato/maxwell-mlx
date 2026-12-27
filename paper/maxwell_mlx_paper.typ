// =============================================================================
// maxwell_mlx_paper.typ — Publication-grade PDF build of the maxwell-mlx paper
// Compile from /Users/majianqiang/.gemini/antigravity/scratch:
//   typst compile --root /Users/majianqiang/.gemini/antigravity/scratch \
//     maxwell-mlx/paper/maxwell_mlx_paper.typ \
//     maxwell-mlx/paper/maxwell_mlx_paper.pdf
// =============================================================================

#let config = (
  // Font preset: "wenkai" (Palatino + 霞鶩文楷, default) | "serif" (Palatino + Noto Serif CJK SC)
  preset: "wenkai",
  colors: (:),
  header-left: [maxwell-mlx v0.1.0 · Software Paper Draft],
  header-right: [University of Kassel · ECE],
  footer-left: [Jianqiang Ma · ORCID 0009-0006-9799-0005],
  footer-right: auto,
  show-header-rule: true,
  show-footer-rule: true,
  category: "OPEN-SOURCE SOFTWARE PAPER",
  title: [#set par(justify: false); maxwell-mlx: Apple Silicon Native Differentiable Electromagnetics and Sub-Millisecond Inverse Design],
  subtitle: [Memory-Wall-Free FDTD Adjoints, Fabrication-Robust PNGF, and Exact Implicit-Diff Matrix Pencil on MLX],
  author: "Jianqiang Ma",
  affiliation: "Department of Electrical and Computer Engineering, University of Kassel, Kassel, Germany · ORCID: 0009-0006-9799-0005",
  date: "2026-12-16",
  keywords: (
    "Computational Electromagnetics",
    "Apple Silicon / MLX",
    "FDTD & FDFD",
    "Inverse Design",
    "Adjoint Method",
    "Matrix Pencil",
  ),
  tldr: [
    `maxwell-mlx` brings full-wave differentiable electromagnetics natively to consumer 16 GB Apple Silicon laptops (`MLX` + `Metal` + `Accelerate`), uniting three verified algorithms:
    - *FDTD + Reverse Adjoint*: 903.7 Mcells/s on M3; flat 88–93 MiB peak Metal RAM (9.02× less than full-tape AD); 98.64% broadband 90° bend in 30 s.
    - *Robust PNGF + GDSII*: 0.0149 ms rank-8 trial (2,041× single-trial speedup, $1.5 times 10^(-14)$ accuracy); lifts ±50 nm worst-case splitter yield from 15.5% to 87.0% in 7.9 s.
    - *Implicit Matrix Pencil*: Z-transform ROC fallback + split preconditioned analytic Hessian cuts close-pole VJP error to 0.00070% and cavity sensitivity error at $0.6 tau$ from 90.75% to 0.02%.
  ],
  abstract: [
    `maxwell-mlx` is an open-source Python package for differentiable 2D computational electromagnetics and nanophotonic inverse design built natively for Apple Silicon unified memory via Apple MLX. By pairing Metal GPU `float32` kernel-fused Yee time stepping with Apple Accelerate CPU `float64`/`complex128` sparse and spectral linear algebra, `maxwell-mlx` enables full-wave inverse design locally on a 16 GB laptop without NVIDIA CUDA hardware. All modules pass a 46-test dual-backend (CPU & Metal GPU) regression suite cross-checked against independent double-precision reference solvers.
  ],
)

#import "/typst-kit/personal-mdpi.typ": personal-mdpi, callout, stat-table, wide

#show: personal-mdpi.with(..config)
#set text(lang: "en")
#set figure(supplement: "Figure")
#show figure.where(kind: table): set figure(supplement: "Table")

= Summary & Statement of Need

Gradient-based electromagnetic inverse design enables compact, high-efficiency photonic and RF devices, yet modern differentiable solvers are overwhelmingly optimized for CUDA-first workflows or heavy CPU clusters @Oskooi2010 @Hughes2019 @Park2026. Researchers and students working on Apple Silicon (M1–M4) laptops face either sluggish CPU execution, unsupported GPU backends, or out-of-memory failures when storing full forward FDTD time histories for reverse-mode automatic differentiation.

Furthermore, three practical algorithmic bottlenecks repeatedly hinder local workflows: (i) $O(N_t N_x N_y)$ adjoint memory growth in time-domain optimization; (ii) prohibitive sparse-factorization costs when evaluating morphological lithography tolerances in frequency-domain discrete optimization; and (iii) delayed convergence of high-$Q$ FDTD sensitivities, which require $T >= 6.6 tau$ versus $4.6 tau$ for field magnitudes @Kim2026. `maxwell-mlx` resolves all three bottlenecks natively on Apple MLX @mlx2023 with minimal dependencies (`mlx`, `numpy`, `scipy`) across three tightly integrated modules:

#[
  #set par(justify: false)
  - `maxwell_mlx.fdtd`: 2D $"TM"_z$/$"TE"_z$ Yee-grid FDTD @Yee1966 + CPML @Roden2000 with `mx.compile` Metal kernel fusion, physical current-density soft sources, unidirectional Huygens/TFSF slab-mode launchers, and a memory-wall-free Reverse-Reconstruction Adjoint inspired by @Park2026.
  - `maxwell_mlx.pngf`: 2D $"TM"_z$ FDFD Precomputed Numerical Green Function (PNGF) engine with division-free Woodbury low-rank updates @Nguyen2026, extended with fabrication-robust Min-Max Direct Binary Search across nominal, eroded, and dilated etch states, complex (lossy) permittivity updates, and zero-dependency SVG and binary GDSII v6.0 layout export.
  - `maxwell_mlx.extrap`: Differentiable Hua–Sarkar Matrix Pencil @Hua1990 late-time spectral extrapolation for high-$Q$ sensitivities @Kim2026, adding Z-transform Region-of-Convergence (ROC) safe direct-only fallback, Golub–Pereyra Variable Projection @Golub1973 pole polishing, and an exact preconditioned analytic-Hessian Implicit-Function-Theorem VJP.
]

#callout(title: "State of the Field & Architectural Positioning")[
  Established packages such as Meep @Oskooi2010 provide mature C++/Python FDTD with adjoint support, Ceviche @Hughes2019 introduced Python autodiff for 2D FDTD/FDFD, and CUDA-oriented TorchFDTD @Park2026 demonstrated memory-efficient discrete adjoints on datacenter GPUs. `maxwell-mlx` complements these ecosystems by targeting Apple Silicon unified memory natively through MLX (`mx.compile` and `mx.vjp`), combining Metal GPU time stepping with double-precision CPU Green-function and spectral linear algebra under strict numerical contracts.
]

= Software Architecture & Algorithmic Contributions

== Memory-Wall-Free Differentiable 2D FDTD (`fdtd`)

`FDTD2D` implements pure-functional, `mx.compile`-fused 2D $"TM"_z$ and $"TE"_z$ Yee+CPML steppers with material-aware CFL guards ($S < sqrt(min(epsilon_r) min(mu_r))$) and physical electric/magnetic current sources (`source_mode="current"`, with `"additive"` retained for legacy parity). In `TEz` current mode, the stepper splits magnetic and electric updates into compiled kernels so magnetic currents $M_z (t_n)$ couple into $(E_x, E_y)$ on step 0 without a one-step stagger lag.

`ReverseAdjointFDTD2D` eliminates $O(N_t N_x N_y)$ forward-field storage by recording only the four one-cell-thick tangential magnetic perimeter strips bounding the design region $Omega_"box" = [x_0, x_1) times [y_0, y_1)$, reconstructing lossless interior Yee fields backward in time:
$ E_z^n = (E_z^(n+1) - S_E^((n))) - (Delta t) / epsilon_r (nabla times H^(n + 1\/2))_z $
and applying the exact discrete linear transpose of the CPML step via `mx.compile(mx.vjp(_step_tmz_cpml))`. Soft `PointSource2D` and `LineSource2D` injections inside $Omega_"box"$ (including partial overlaps) are undone exactly during backward reconstruction while accounting for $partial S_E \/ partial epsilon_r$. Periodically stacking strips into contiguous chunks releases MLX strided-view references to parent 2D Metal buffers, flattening peak Metal memory from $N_t = 100$ to $1600$ steps.

#wide[
  #figure(
    grid(
      columns: (1fr, 1fr),
      gutter: 10pt,
      image("/maxwell-mlx/docs/assets/phase1_m3_throughput.png", width: 100%),
      image("/maxwell-mlx/docs/assets/phase2_memory_wall.png", width: 100%),
    ),
    caption: [Apple M3 (16 GB) FDTD throughput scaling with `mx.compile` fusion (left, peaking at 903.7 Mcells/s) and flat reverse-reconstruction Metal memory (right, 88.2–93.0 MiB vs. 838.19 MiB full-tape AD at 1,600 steps).],
  ) <fig:fdtd-mem>
]

== Fabrication-Robust PNGF Engine & GDSII Export (`pngf`)

`PNGFEngine2D` performs a single sparse LU factorization of the stretched-coordinate FDFD operator $A_0 = D_"curl" - k_0^2 "diag"(epsilon_"bg")$—using symmetric Dirichlet incidence matrices $D_f in RR^((n+1) times n)$, $D_b = -D_f^T$—and precomputes reduced Green matrices $Z_"dd" = G^T A_0^(-1) G$, $Z_"od" = S^T A_0^(-1) G$, $E_d = G^T A_0^(-1) B$, and $F = S^T A_0^(-1) B$. For any perturbation $Delta epsilon in CC^M$ on unique local indices $I$, setting $D = -k_0^2 "diag"(Delta epsilon)$ and $K = I_M + D Z_"dd" [I, I]$ yields division-free trial evaluation and $O(N_"out" N_"des" N_"inc")$ exact gradients:
$ F_"new" = F - Z_"od" [:, I] K^(-1) (D E_d [I, :]), quad (partial F) / (partial epsilon_p) = +k_0^2 Z_"od" [:, p] E_d [p, :]. $
All updates are validated (unique integer indices, finite real or complex permittivities) and committed atomically. Because morphological erosion and dilation perturb only boundary cells, `run_pngf_dbs` evaluates nominal, over-etched, and under-etched masks directly from the nominal Green state for Min-Max lithography-robust optimization:
$ cal(J)_"robust" (x) = (1 - alpha) min("FoM"(x_"nom"), "FoM"(x_"ero"), "FoM"(x_"dil")) + alpha overline("FoM"), $
with optional exact upper-bound screening (`fom_upper_bound`) and zero-dependency SVG and binary GDSII v6.0 layout export.

#wide[
  #figure(
    image("/maxwell-mlx/docs/assets/phase3_pngf_splitter_robust.png", width: 92%),
    caption: [50:50 silicon power splitter optimized via PNGF Direct Binary Search on Apple M3: standard nominal DBS collapses to 15.50% under −50 nm design-region over-etching, whereas Min-Max Robust PNGF DBS lifts worst-case ±50 nm discrete etch transmission to 87.04% (+71.5 percentage points) in 7.94 s.],
  ) <fig:pngf>
]

== Implicit-Differentiation Matrix Pencil with ROC Safety (`extrap`)

For late-time ring-down samples $Y_w in RR^(L times C)$ on window $[n_0, N)$, `extrapolate_dft` and `extrapolate_dft_vjp` complete the truncated DFT analytically via discrete poles $lambda_k = e^(theta_k) = e^(s_k Delta t)$ and residues $C = V(bold(theta))^+ Y_w$:
$ Y_infinity (omega) = Y_T (omega) + Delta t sum_(k=1)^K (lambda_k^(N - n_0) e^(-j omega N Delta t)) / (1 - lambda_k e^(-j omega Delta t)) c_k. $
To ensure numerical robustness in gradient-based optimization, `maxwell_mlx.extrap` introduces three mathematical safeguards:

#[
  #set par(justify: false)
  1. *Z-transform ROC direct-only fallback*: Infinite geometric tail summation converges iff $|lambda_k| < 1$. Rather than clamping unit-circle poles to $1 - 10^(-12)$ (which fabricates $O(10^(10))$ blowup on DC or undamped cosines), any dominant pole failing the dimensionless window-decay test $-"Re"(s_k) T_"win" >= eta_"min"$ (default $10^(-8)$) triggers a consistent direct-only DFT fallback in both forward evaluation and VJP (`used_extrapolation=False`, `fallback_reason="unresolved_decay"`), while preserving genuinely decaying ultra-high-$Q$ signals down to $alpha = 10^(-7)$.
  2. *Split preconditioned analytic Hessian & IEEE-754 noise floor*: Matrix Pencil poles are polished via SVD-stabilized Levenberg–Marquardt to the Golub–Pereyra Variable-Projection stationary point $F_"stat" (bold(theta)^*, Y_w) = nabla_(bold(theta)) (1/2 norm(P_perp Y_w)_F^2) = 0$. Differentiating the Envelope-Theorem gradient yields the exact analytic split $H_(bold(theta) bold(theta)) = J_1^T J_1 + H_"curv"$, solved in $J_1$-whitened SVD coordinates without squaring $kappa(J_1)$:
  $ H_(bold(theta) bold(theta))^(-1) g = V_J Sigma_J^(-1) (I + Sigma_J^(-1) V_J^T H_"curv" V_J Sigma_J^(-1))^(-1) Sigma_J^(-1) V_J^T g. $
  When $norm(R)_F \/ norm(Y_w)_F <= 100 epsilon_"mach" max(L, kappa(V))$, $R$ lies strictly below the backward-error rounding floor of `lstsq(V, Y_w)` and $R_"eff" = 0$ eliminates spurious roundoff-induced negative curvature eigenvalues on ultra-close poles.
  3. *Rayleigh / Cramér–Rao conditioning diagnostics*: `ExtrapolationResult` exposes `used_extrapolation`, `fallback_reason`, `retained_rank`, `min_window_decay_observed`, `hessian_cond`, and `stationarity_grad_norm` so callers can detect under-resolved spectra near the Rayleigh or Hua–Sarkar Cramér–Rao limits @Hua1990 instead of relying on fit residual alone.
]

#wide[
  #figure(
    image("/maxwell-mlx/docs/assets/phase4_highq_sensitivity.png", width: 95%),
    caption: [High-$Q$ FDTD delayed sensitivity convergence on an Apple M3 MLX cavity ($Q = 159.9$, left: 0.02% extrapolated vs. 90.75% direct DFT at $0.6 tau$) and synthetic dual-pole bandpass filter optimization ($Q = 400$, middle/right: 6.6× shorter sample window fixes the naive −3.86 dB over-coupled passband dip down to −0.41 dB, matching the $6.6 tau$ reference at −0.44 dB).],
  ) <fig:extrap>
]

= Verification, Benchmarks & Reproducibility

All modules are verified by a 46-test `pytest` suite passing on both explicit `mx.cpu` (5.89 s) and Apple M3 Metal `mx.gpu` (10.14 s), audited against independent `float64` NumPy FDTD and `complex128` SciPy FDFD reference solvers (`docs/devlog/05–08`). @tbl:summary consolidates the verified benchmarks on Apple M3 (16 GB unified memory).

#wide[
  #figure(
    kind: table,
    caption: [Verified Apple M3 (16 GB) benchmarks and independent double-precision cross-checks for `maxwell-mlx v0.1.0`.],
    stat-table(
      columns: (1.05fr, 1.55fr, 1.45fr),
      align: (left, left, left),
      headers: ([Module], [Benchmark / Showcase (Apple M3)], [Independent Verification]),
      highlight-rows: (1, 3),
      rows: (
        ([`fdtd` (Phase 1)], [903.7 Mcells/s (`256×256`, 4.03× vs. NumPy); 681.9 Mcells/s (`1024×1024`)], [CPML −102.65 / −102.53 dB; PEC $"TM"_(11)$ 0.124%; Yee energy drift $2.05 times 10^(-7)$; 16-case `float64` parity $1.25 times 10^(-5)$]),
        ([`fdtd` Adjoint (Phase 2)], [Flat 88.2–93.0 MiB peak RAM ($N_t = 100..1600$, 9.02× vs. 838.19 MiB tape); 98.64% broadband 90° bend in 30.0 s], [Box-out/in `float64` FD gradient error $3.1..3.6 times 10^(-7)$; 201-wavelength 12,600-step bend check 98.41%–98.89%; 3× mesh 98.59%]),
        ([`pngf` (Phase 3)], [0.86 s precompute (39.1 MiB active / 78.3 MiB total); 0.0149 ms rank-8 trial (2,041× single-trial); ±50 nm robust splitter 15.50% → 87.04% in 7.94 s], [Full FDFD match $1.5 times 10^(-14)$; PEC sine residual $2.32 times 10^(-14)$; complex update $1.17 times 10^(-15)$; GDSII/SVG 0 wrong pixels]),
        ([`extrap` (Phase 4)], [MLX cavity ($Q=159.9$): 0.02% sensitivity error at $0.6 tau$ vs. 90.75% direct DFT (11× fewer steps); synthetic $Q=400$ filter dip −3.86 → −0.41 dB (6.6× fewer samples)], [99-cell exact FD frequency-domain $L_2$ error 0.00065%; close poles `sep=0.0004/0.0001`: 0.00070% / 0.00293%; same-fit VJP $4.01 times 10^(-6)$ vs. frozen $4.61 times 10^(-3)$]),
      ),
    ),
  ) <tbl:summary>
]

#wide[
  #figure(
    image("/maxwell-mlx/docs/assets/phase2_waveguide_bend_summary.png", width: 92%),
    caption: [Broadband 1.50–1.60 μm hard-binary 90° silicon waveguide bend optimized on Apple M3 in 30.0 s via `ReverseAdjointFDTD2D` (14.15% → 98.64% weighted transmission; independently confirmed passive at 98.41%–98.89% across 201 wavelengths in `float64`).],
  ) <fig:bend>
]

#pagebreak()

= Acknowledgements & AI-Assisted Development Disclosure

Generative AI coding assistants were used during development for implementation scaffolding, test drafting, numerical peer-review diagnostics, and manuscript language editing. The author defined the project architecture and scientific scope, verified all mathematical derivations, benchmarks, and double-precision reference checks, and takes full responsibility for the software and manuscript. Source code, benchmarks, and documentation are publicly archived at `https://github.com/mmmlikestomato/maxwell-mlx` under the MIT License.

#set par(justify: false)
#bibliography("paper.bib", title: [References], style: "ieee")
