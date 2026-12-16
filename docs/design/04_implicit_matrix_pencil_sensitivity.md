# Design Note 04 — High-Q FDTD Delayed Sensitivity Convergence & Exact Implicit-Differentiation Matrix Pencil

> Mathematical derivation of `maxwell_mlx.extrap`—reproducing *arXiv:2610.28496* (Oct 2026) on Apple M3 MLX FDTD and resolving its two open gaps: weak-port frozen-derivative error and stable in-the-loop optimization of coupled resonators.

---

## 1. Why FDTD Sensitivities Converge Slower Than S-Parameters

After excitation ends, a resonant electromagnetic port signal rings down as damped exponentials $y(t) = \sum_k r_k e^{s_k t}$ with $s_k = -\alpha_k + j\omega_k$ and field decay time $\tau_k = 1/\alpha_k = 2 Q_k / \omega_k$.

Truncating the discrete Fourier transform at finite simulation time $T$ leaves a resonant S-parameter error of $e^{-T/\tau}$ (**1% error at $T \ge 4.6\tau$**). However, when a design parameter $p$ shifts the resonant pole ($\partial s_k/\partial p \neq 0$), the time-domain sensitivity grows secularly as $t\,e^{s_k t}$:
$$\frac{\partial y}{\partial p} = \sum_k \left(\frac{\partial r_k}{\partial p} + r_k t \frac{\partial s_k}{\partial p}\right) e^{s_k t}$$
which multiplies the truncation error at resonance by $1 + T/\tau$:
$$\epsilon_g(T) = e^{-T/\tau}\,\left|1 + (1 + j\Delta\omega\tau)\frac{T}{\tau}\right|$$
requiring **$T \ge 6.6\tau$** for 1% sensitivity accuracy. Crucially, finite differences, forward-mode AD, and reverse-mode adjoints taken on the same truncated run all differentiate the same truncated DFT, so their mutual agreement cannot detect this bias.

On our Apple M3 MLX 2D high-Q cavity ($Q = 159.9$, `examples/03_highq_cavity_extrap.py`), direct FDTD closely tracks $(1+T/\tau)e^{-T/\tau}$ across $T \in [0.6\tau, 6.6\tau]$ (e.g., at $T = 3.0\tau$, $S$ error is 5.46% while $\partial S/\partial p$ error is **21.14%**).

---

## 2. Exact Implicit-Function-Theorem VJP vs. 1-Term Frozen Derivative

Given late-time ring-down samples $Y_w \in \mathbb{R}^{L \times C}$ on window $[n_0, N)$, we complete the infinite-time DFT analytically via discrete poles $\lambda_k = e^{\theta_k}$ and linear least-squares residues $C = V(\boldsymbol{\theta})^+ Y_w$:
$$Y_{\infty}(\omega) = Y_T(\omega) + \Delta t \sum_{k=1}^K \frac{\lambda_k^{N - n_0} e^{-j\omega N\Delta t}}{1 - \lambda_k e^{-j\omega\Delta t}}\, c_k$$

In *arXiv:2610.28496* Section VI, the author approximated $\partial \boldsymbol{\theta}/\partial Y_w$ with a 1-term linearized Gauss-Newton projection ("frozen derivative"), which drops the second-order residual curvature term and incurred **10%–42% error** on weak-port single-channel signals without extra interior field probes.

In `maxwell_mlx.extrap.extrapolate_dft_vjp(..., mode="implicit")`, we instead:
1. Polish the Hua–Sarkar Matrix Pencil poles to the **exact Golub–Pereyra Variable-Projection stationary point** $\Phi(\boldsymbol{\theta}^*, Y_w) = \frac{1}{2}\|P_\perp(\boldsymbol{\theta}^*) Y_w\|_F^2$:
   $$F_{\text{stat}}(\boldsymbol{\theta}^*, Y_w) \equiv \nabla_{\boldsymbol{\theta}} \Phi(\boldsymbol{\theta}^*, Y_w) = 0$$
2. Apply the **complete two-term Golub–Pereyra pseudo-inverse derivative** when differentiating $C = V(\boldsymbol{\theta})^+ Y_w$:
   $$\mathrm{d}C = V^+\,\mathrm{d}Y_w - V^+(\mathrm{d}V)C + (V^H V)^{-1}(\mathrm{d}V)^H R, \qquad R = P_\perp Y_w$$
3. Apply the **exact Implicit Function Theorem** with the exact $2K \times 2K$ Hessian $H_{\boldsymbol{\theta}} = \partial F_{\text{stat}}/\partial\boldsymbol{\theta}$ and the exact closed-form bilinear adjoint for $-u^T (\partial F_{\text{stat}}/\partial Y_w)$:
   $$\bar{Y}_w \mathrel{+}= \operatorname{Re}\!\Big(P_\perp(W C) + (V^+)^H (W^H R)\Big), \qquad W_{n, k} = n\,\lambda_k^n\,(u_{\text{re}, k} + j u_{\text{im}, k})$$

On a noisy weak single-channel signal (`tests/test_extrap.py`), our exact implicit-diff VJP achieves **$9.0\times 10^{-7}$–$3.2\times 10^{-6}$** relative error vs central FD, outperforming the 1-term frozen derivative (**15.7%–405% error**) by **> 100,000×**.

---

## 3. Solving In-the-Loop Optimization of Dual-Pole Coupled Filters

For a two-pole coupled resonator bandpass filter ($Q = 400$), truncating at $T = 1.0\tau$ broadens the two poles so a naive optimizer over-couples the split to $\delta^*/\bar{\alpha} = 2.756$ (vs analytical $1.321$), producing a **-3.86 dB** center passband dip on the converged response.

Embedding `extrapolate_dft_vjp(..., mode="implicit")` inside every Adam step at the **exact same $T = 1.0\tau$** converges smoothly to $\delta^*/\bar{\alpha} = 1.361$ (**-0.41 dB** center dip), matching the full $6.6\tau$ reference (**-0.44 dB**) at **6.6× shorter simulation length**.
