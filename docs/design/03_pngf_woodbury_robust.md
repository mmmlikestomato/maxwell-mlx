# Design Note 03 — Sub-Millisecond PNGF Inverse Design & Fabrication-Robust Min-Max Optimization

> Exact algebraic derivation of `maxwell_mlx.pngf` (inspired by Stanford *arXiv:2610.02821*, Oct 2026) and our original extension to **±50 nm lithography-tolerant Min-Max optimization** with zero-dependency SVG/GDSII export.

---

## 1. Exact Algebraic Reduction via Precomputed Numerical Green Functions

In 2D $\text{TM}_z$ FDFD ($e^{+j\omega t}$, normalized natural units $c_0 = \varepsilon_0 = \mu_0 = 1$, $k_0 = 2\pi f$), Maxwell's wave equation with stretched-coordinate PML and symmetric Dirichlet (PEC) outer walls ($D_f \in \mathbb{R}^{(n+1)\times n}$, $D_b = -D_f^T$) reads:
$$A(\varepsilon_r)\,\mathbf{e} = \mathbf{b}, \qquad A(\varepsilon_r) = D_{\text{curl}} - k_0^2 \operatorname{diag}(\varepsilon_r)$$
with linear output mode projections $F = S^T \mathbf{e} \in \mathbb{C}^{N_{\text{out}} \times N_{\text{inc}}}$.

During inverse design, the vast majority of the domain (air box, PMLs, input/output waveguides, monitors) is **static**; only the $N_{\text{des}}$ cells inside the design region (selected by $G \in \{0, 1\}^{N \times N_{\text{des}}}$) ever change. Using a single sparse LU factorization of the background matrix $A_0 = A(\varepsilon_{\text{bg}})$, we precompute once:
$$Z_{\text{dd}} = G^T A_0^{-1} G \in \mathbb{C}^{N_{\text{des}} \times N_{\text{des}}}, \qquad Z_{\text{od}} = S^T A_0^{-1} G \in \mathbb{C}^{N_{\text{out}} \times N_{\text{des}}}$$
$$E_d = G^T A_0^{-1} B \in \mathbb{C}^{N_{\text{des}} \times N_{\text{inc}}}, \qquad F = S^T A_0^{-1} B \in \mathbb{C}^{N_{\text{out}} \times N_{\text{inc}}}$$

On Apple M3 (`104×84` grid, $N_{\text{des}} = 1600$), precomputation takes **0.86 s** and uses **39.1 MiB active** Green-matrix RAM (**78.3 MiB total** when `keep_reset_copy=True` retains a background snapshot for instant `reset()`).

---

## 2. Division-Free Woodbury Low-Rank Update (Exact to $10^{-14}$)

For any perturbation $\Delta \varepsilon \in \mathbb{C}^M$ on local index subset $I$ ($|I| = M \ll N_{\text{des}}$), the modified operator is $A_{\text{new}} = A + U D U^T$ with $D = -k_0^2 \operatorname{diag}(\Delta \varepsilon)$. By the Woodbury matrix identity:
$$(A + U D U^T)^{-1} = A^{-1} - A^{-1} U \left(I_M + D\, Z_{\text{dd}}[I, I]\right)^{-1} D\, U^T A^{-1}$$

Let $K = I_M + D\, Z_{\text{dd}}[I, I] \in \mathbb{C}^{M \times M}$. Notice this form **never divides by $\Delta\varepsilon$**, staying nonsingular even as $\Delta\varepsilon \to 0$.

1. **Trial evaluation (no state mutation)**:
   $$X_{\text{inc}} = K^{-1}\!\left(D\, E_d[I, :]\right), \qquad F_{\text{new}} = F - Z_{\text{od}}[:, I]\, X_{\text{inc}}$$
   For a symmetric tile pair ($M = 8$), this solves an $8\times 8$ system in **0.0149 ms (14.9 μs)** on Apple M3—a **2,041× single-trial speedup** over a full 2D FDFD solve (30.32 ms), with **$1.51 \times 10^{-14}$** relative error against a fresh full-wave solve (note: end-to-end optimization wall time also includes the 0.86 s precomputation, accepted state commits, and larger-rank boundary morphological checks).
2. **State commit (only on accepted updates)**:
   $$Y_{\text{dd}} = K^{-1}\!\left(D\, Z_{\text{dd}}[I, :]\right), \qquad Z_{\text{dd}} \leftarrow Z_{\text{dd}} - Z_{\text{dd}}[:, I]\, Y_{\text{dd}}, \qquad Z_{\text{od}} \leftarrow Z_{\text{od}} - Z_{\text{od}}[:, I]\, Y_{\text{dd}}$$
3. **Exact full-wave adjoint gradient for free ($O(N_{\text{des}})$)**:
   $$\frac{\partial F}{\partial \varepsilon_p} = -S^T A^{-1}\!\left(-k_0^2 \mathbf{g}_p \mathbf{g}_p^T\right) A^{-1} B = +k_0^2\, Z_{\text{od}}[:, p]\, E_d[p, :]$$
   Verified `< 1e-7` against `float64` central finite differences (`tests/test_pngf.py`).

---

## 3. Original Extension: Sub-Millisecond Fabrication-Robust Min-Max Optimization

Standard Direct Binary Search maximizes nominal performance $\text{FoM}(x_{\text{nom}})$ only. On our 50:50 silicon power splitter (`examples/02_splitter_pngf_robust.py`), standard PNGF DBS reaches **97.02%** in **0.34 s**, but collapses to **15.50%** under a realistic **-50 nm over-etching** bias!

Because an eroded ($x_{\text{ero}}$) or dilated ($x_{\text{dil}}$) binary mask differs from $x_{\text{nom}}$ **only along its 1-cell boundary perimeter** ($M_{\text{edge}} \ll N_{\text{des}}$), PNGF evaluates all three etch states directly from the nominal state via non-mutating `eval_design_eps(...)` in ~1 ms, enabling true **Min-Max lithography-robust optimization**:
$$\mathcal{J}_{\text{robust}}(x) = (1 - \alpha)\,\min\!\Big(\text{FoM}(x_{\text{nom}}),\,\text{FoM}(x_{\text{ero}}),\,\text{FoM}(x_{\text{dil}})\Big) + \alpha\,\overline{\text{FoM}}$$
coupled with an optional exact upper-bound nominal screening step (`fom_upper_bound=1.0`, disabled by default for arbitrary user FoMs) so dominated candidates are rejected in 14.9 μs without invoking morphological solves. On M3, this lifts worst-case ±50 nm discrete 4-connectivity design-region etch transmission from **15.50% → 87.04% (+71.5 percentage points)** in **7.94 seconds**, and exports directly to **SVG** and **GDSII Stream Format v6.0 (`.gds`)**.

> **Robustness scope note**: The three-state Min-Max objective optimizes discrete ±1-cell (±50 nm) 4-connectivity morphological shifts inside the design region (leaving outer ports fixed). On an independent 10 nm fine-grid global-bias stress test (`docs/proposals/phase3/REVIEW.md`), the robust design still outperforms standard DBS strongly at -50 nm (**44.79% vs 11.85%**) and remains comparable at -20 nm (**64.28% vs 64.09%**), underscoring that discrete three-state margins should not be interpreted as a continuous-interval guarantee without finer-grid verification.
