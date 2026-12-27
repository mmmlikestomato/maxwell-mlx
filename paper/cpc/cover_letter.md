# Cover Letter — *Computer Physics Communications* (Computer Programs in Physics)

Date: [Insert Submission Date]

Dear Editor,

Please find enclosed our manuscript entitled **"maxwell-mlx: Apple Silicon native differentiable 2D electromagnetics, tiled Metal kernels, and inverse design"** by Jianqiang Ma, submitted for consideration as a **Computer Programs in Physics (CPiP)** article in *Computer Physics Communications* (traditional subscription publication route).

`maxwell-mlx` is an open-source, MIT-licensed Python package designed to make verifiable two-dimensional (2D) differentiable electromagnetic simulation and photonic inverse design practical on consumer Apple Silicon unified-memory laptops (16 GB RAM, without CUDA hardware). By pairing `float32` MLX/Metal GPU time stepping with `float64`/`complex128` CPU sparse and spectral linear algebra (Accelerate/SciPy), the software unifies three core engines under a reproducible `Simulation -> run -> SimulationResult` workflow:

1. **Space–time tiled Metal FDTD kernels (`fdtd.tiled`)**: Replacing per-step global memory passes with $32 \times 32$ threadgroup shared-memory tiles and temporal blocking ($r=3,4$), achieving **4,152.9 Mcells/s** (PEC) and **3,635.3 Mcells/s** (CPML) on an Apple M3 (`1024×1024`), accelerating up to **5.24×** over compiled MLX Metal while cutting peak CPML memory by **2.42×** (backed by a full tile/depth ablation).
2. **Boundary-reconstructed reverse adjoint (`fdtd.adjoint2d`)**: Reconstructing interior Yee fields backward from the final state and four tangential magnetic boundary strips, reducing history memory by **306.87×** ($405.4\text{ KiB}$ vs. $124.4\text{ MiB}$) and achieving a **0.99999894 cosine similarity** ($0.21\%$ relative $L_2$ error) across 196 design cells against independent `Ceviche 0.1.3` reverse-mode frequency-domain differentiation.
3. **Fabrication-robust PNGF & ROC-safe implicit Matrix Pencil (`pngf`, `extrap`)**: Double-precision Woodbury rank-8 updates (**587.0×** per-trial speedup over fresh `Ceviche` sparse solves, break-even in **3.2 trials**, lifting worst-case $\pm 50\text{ nm}$ etch-bias splitter transmission from $15.5\%$ to $87.0\%$ with GDSII export), alongside an implicit-differentiation Matrix Pencil extrapolator with Z-transform region-of-convergence fallback and preconditioned analytic Hessian VJP. We also present a controlled weak-mode study demonstrating that local fit-derivative accuracy ($\sim 10^{-6}$) does not guarantee physical sensitivity accuracy under noisy truncated windows, and that nested-window consistency fails as a screening rule.

All numerical contracts are verified on both explicit `mx.cpu` and Metal `mx.gpu` backends (**277/277 tests passing each, zero skips**), and a self-contained deterministic Test Run (`benchmarks/cpc_test_run.py`) completes in **0.69 s** on Apple M3 Metal.

We explicitly declare the scope and limitations of the software (2D $\mathrm{TM}_z$/$\mathrm{TE}_z$, consumer Apple Silicon hardware focus, no claim of parity against datacenter CUDA GPUs). The manuscript is original, has not been published previously, and is not under consideration elsewhere. Generative AI assistance used during software refactoring, verification harness implementation, and manuscript drafting is transparently disclosed in the manuscript's dedicated declaration section in accordance with Elsevier policy.

Thank you for your time and consideration.

Sincerely,

**Jianqiang Ma**
Department of Electrical and Computer Engineering
University of Kassel, Kassel, Germany
Email: uk115350@student.uni-kassel.de
ORCID: 0009-0006-9799-0005
Repository: https://github.com/mmmlikestomato/maxwell-mlx
Zenodo Archive (DOI): https://doi.org/10.5281/zenodo.25684655
