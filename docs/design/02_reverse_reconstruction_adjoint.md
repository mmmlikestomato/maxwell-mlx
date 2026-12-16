# Design Note 02 — Memory-Wall-Free Reverse-Reconstruction Adjoint in Apple MLX

> Mathematical derivation and Apple Silicon memory engineering behind `maxwell_mlx.fdtd.ReverseAdjointFDTD2D` (inspired by *arXiv:2609.30039*, Oct 2026).

---

## 1. The Time-Domain Adjoint Memory Wall

In gradient-based FDTD inverse design, differentiating an objective $J(\{E_z^n\}_{n=1}^{N_t})$ with respect to every permittivity pixel $\varepsilon_r(i, j)$ requires the forward field $E_z^n$ in **reverse chronological order** during the adjoint sweep.

- **Naive full-tape autodiff** retains $(E_z^n, H_x^{n+1/2}, H_y^{n+1/2})$ across the full domain at every time step:
  $$\text{Memory}_{\text{naive}} = O\!\left(N_t \cdot n_x \cdot n_y\right)$$
  For a $256\times 256$ grid over $1600$ steps, MLX peak memory grows linearly past **838 MB** (and exceeds Apple M3's 16 GB unified memory ceiling on larger 2D/3D grids).

---

## 2. Exact Time-Reversal via 4 One-Cell Perimeter Strips

Inside a lossless, non-PML interior box $\Omega_{\text{box}} = [x_0, x_1) \times [y_0, y_1)$ enclosing the design region ($W = x_1 - x_0$, $H = y_1 - y_0$), the forward Yee update is **symplectic and algebraically invertible**:

$$E_z^n[i, j] = E_z^{n+1}[i, j] - \frac{\Delta t}{\varepsilon_r[i, j]}\left(\frac{H_y^{n+1/2}[i, j] - H_y^{n+1/2}[i-1, j]}{\Delta x} - \frac{H_x^{n+1/2}[i, j] - H_x^{n+1/2}[i, j-1]}{\Delta y}\right)$$
$$H_x^{n-1/2} = H_x^{n+1/2} + \frac{\Delta t}{\Delta y}\left(E_z^n[:, 1:] - E_z^n[:, :-1]\right), \qquad H_y^{n-1/2} = H_y^{n+1/2} - \frac{\Delta t}{\Delta x}\left(E_z^n[1:, :] - E_z^n[:-1, :]\right)$$

Notice which quantities on the right-hand side cannot be deduced from interior fields alone: **only the four 1-cell-thick tangential magnetic strips bounding $\Omega_{\text{box}}$**:
- $H_y^{n+1/2}[x_0 - 1, y_0:y_1]$ and $H_y^{n+1/2}[x_1 - 1, y_0:y_1]$ (length $H$ each)
- $H_x^{n+1/2}[x_0:x_1, y_0 - 1]$ and $H_x^{n+1/2}[x_0:x_1, y_1 - 1]$ (length $W$ each)

Recording only those 4 thin perimeter strips plus the final interior box state reduces trajectory storage from $O(N_t \cdot W \cdot H)$ to $O(W \cdot H + 2 N_t (W + H))$ (both components are counted in `AdjointResult2D.boundary_bytes`). Because the lossless Yee leapfrog eigenvalues lie strictly on the unit circle ($|\lambda| = 1$ under CFL), backward reconstruction is neutrally stable without exponential blowup.

If a `PointSource2D` or `LineSource2D` lies inside $\Omega_{\text{box}}$, its forward injection $S_E^{(n)}$ is subtracted from $E_z^{n+1}$ before inverting the Yee step, keeping both field reconstruction and $\partial J / \partial \varepsilon_r$ exact (verified $< 4 \times 10^{-7}$ vs float64 central FD in both `current` and `additive` modes). Overlapping `UnidirectionalModeSource2D` interfaces are explicitly rejected with `ValueError`.

---

## 3. Exact Discrete Adjoint Without Hand-Derived CPML Transposes

Because one forward FDTD+CPML step $\mathbf{s}^{n+1} = \mathcal{F}(\mathbf{s}^n; \varepsilon_r)$ is **strictly linear** in the field state $\mathbf{s} = (E_z, H_x, H_y, \psi_{H_x, y}, \psi_{H_y, x}, \psi_{E_z, x}, \psi_{E_z, y})$, its exact discrete transpose (VJP) is independent of the forward field values:
$$\bar{\mathbf{s}}^n = \mathcal{F}^{\top}\!\left(\bar{\mathbf{s}}^{n+1}\right) = \operatorname{vjp}\!\left(\mathcal{F}(\cdot; \varepsilon_r), \mathbf{0}, \bar{\mathbf{s}}^{n+1}\right)$$

We obtain $\mathcal{F}^{\top}$ directly via `mx.compile(mx.vjp(_step_tmz_cpml, ...))`—eliminating all hand-derived CPML transpose sign errors while keeping the backward pass a single fused Metal GPU kernel.

Inside the lossless, source-free design region, $\varepsilon_r$ enters only through $c_b = \Delta t / \varepsilon_r$, giving the exact per-step parameter gradient accumulation:
$$\frac{\partial J}{\partial \varepsilon_r[i, j]} = \sum_{n=0}^{N_t - 1} \bar{E}_z^{n+1}[i, j]\,\left(-\frac{E_z^{n+1}[i, j] - E_z^n[i, j]}{\varepsilon_r[i, j]}\right)$$

Verified on Apple M3 (`tests/test_adjoint2d.py`):
- Pixel-by-pixel relative error vs full-tape `mx.grad`: **< $10^{-5}$** (`float32` machine precision)
- Single-pixel central finite differences: **$4.33 \times 10^{-4}$**; directional FD: **< $5 \times 10^{-4}$**.

---

## 4. Apple MLX Subtlety: Strided Slice Views Retain Parent Metal Buffers

A critical MLX-specific finding from our M3 memory benchmark:
- Appending raw slices `hy[x0 - 1 : x0, y0:y1]` to a Python list retains **zero-copy strided views** pointing to the full 2D `hy` Metal buffer at every time step, silently defeating boundary compression (432 MB peak instead of ~90 MB!).
- **Fix**: Every `eval_every = 32` steps, we call `mx.stack(buf, axis=0)` + `mx.eval(...)` and clear `buf`. `mx.stack` allocates a tiny contiguous `(32, 1, H)` buffer and immediately releases all 32 parent 2D field references—flattening peak Metal memory to **88.2 → 93.0 MB** from $N_t = 100$ all the way to $N_t = 1600$.

---

## 5. Unidirectional Huygens Mode Launcher & Eliminating Near-Field Purcell Cheating

With a single soft electric current source $J_z$, an unconstrained optimizer maximizing $|c_{\text{out}}|^2 / |c_{\text{ref}}|^2$ exploits cavity feedback onto the source's radiation impedance to push apparent transmission above 100%.

We enforce physical passivity via two layers:
1. **`UnidirectionalModeSource2D`**: Paired electric ($E_z$ at $x = i_s$) and magnetic ($H_y$ at $x = i_s - 1/2$) Huygens/TFSF currents with exact half-cell spatial and $\frac{1}{2}n_{\text{eff}}\Delta x$ temporal staggering, yielding **> 38 dB** unidirectional launch isolation (50–63 dB mode-projected isolation on an independent float64 straight-waveguide benchmark).
2. **Target-matched quadratic objective** (`target_transmissions`): maximizing $J = 1 - \sum_k w_k (T_k - T_k^*)^2$ suppresses radiative-mode near-field Purcell overshoot above $T_k^* = 1.0$. While a quadratic penalty does not algebraically enforce energy conservation on arbitrary geometries, our resulting hard-binary 90° bend (**98.64%** three-wavelength weighted average at 40 nm) was independently verified by a NumPy `float64` solver across 201 wavelengths in 1.50–1.60 μm over 12,600 steps (**98.41%–98.89%** forward fundamental-mode power ratio) and under 2×/3× mesh refinement (**98.60%** at 20 nm, **98.59%** at 13.33 nm).
3. **Time-window caveat**: 1,050 steps gives rapid optimization and converged final bend transmission, whereas confirming late-iteration gradient convergence requires longer windows (e.g., 6,300 steps reaches **0.16%** relative $L_2$ gradient difference vs 12,600 steps on the final density).
