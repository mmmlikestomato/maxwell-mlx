# Design Note 04 — High-Q FDTD Delayed Sensitivity Convergence & Exact Implicit-Differentiation Matrix Pencil

> Mathematical derivation and numerical stability foundations of `maxwell_mlx.extrap`—reproducing *arXiv:2610.28496* (Oct 2026) on Apple M3 MLX FDTD and grounding late-time spectral extrapolation and differentiation in three classical theories: **Z-transform ROC**, **Golub–Pereyra VarPro + Implicit Function Theorem**, and **Rayleigh / Cramér–Rao resolution bounds**.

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

## 2. Z-Transform Region of Convergence (ROC) & Safe Direct-Only Fallback

Given late-time ring-down samples $Y_w \in \mathbb{R}^{L \times C}$ on window $[n_0, N)$, the analytical late-time tail for discrete poles $\lambda_k = e^{\theta_k} = e^{s_k \Delta t}$ and linear least-squares residues $C = V(\boldsymbol{\theta})^+ Y_w$ is the infinite geometric series:
$$Y_{\infty}(\omega) = Y_T(\omega) + \Delta t \sum_{k=1}^K \frac{\lambda_k^{N - n_0} e^{-j\omega N\Delta t}}{1 - \lambda_k e^{-j\omega\Delta t}}\, c_k$$

By the **Z-transform Region of Convergence (ROC) theorem**, this geometric series converges if and only if $|\lambda_k| < 1$ ($\alpha_k = -\operatorname{Re}(s_k) > 0$). Clamping a unit-circle or growing pole onto $|\lambda| = 1 - 10^{-12}$ fabricates a pole $10^{-12}$ inside the unit circle and produces catastrophic $O(10^{10})$ tail blowup on DC or undamped cosines despite an $O(10^{-11})$ fit residual.

Instead, we test the **scale-invariant dimensionless window decay** across $T_{\text{win}} = L \Delta t$:
$$\eta_k \equiv -\operatorname{Re}(s_k)\,T_{\text{win}} = -\ln(|\lambda_k|)\,L \ge \eta_{\min} \quad (\text{default } \eta_{\min} = 10^{-8})$$

- If any dominant pole (relative energy $> 10^{-3}$) violates $\eta_k < \eta_{\min}$ (e.g., DC, undamped cosine, or growing mode), extrapolation is aborted cleanly into a **direct-only fallback** (`used_extrapolation=False`, `fallback_reason="unresolved_decay"`, $Y_{\text{tail}} \equiv 0$) that is **100% consistent across forward and VJP calls**.
- Genuinely decaying ultra-high-Q cavities (even $\alpha = 10^{-7}$ with $\eta \approx 1.2\times 10^{-6} \gg 10^{-8}$) pass cleanly and are extrapolated to full precision.

---

## 3. Golub–Pereyra VarPro, Preconditioned Analytic Hessian & Floating-Point Noise Floor

In *arXiv:2610.28496* Section VI, $\partial \boldsymbol{\theta}/\partial Y_w$ was approximated by a 1-term linearized Gauss–Newton projection ("frozen derivative"), dropping the second-order residual curvature term and incurring large errors on noisy weak-port single-channel signals.

In `maxwell_mlx.extrap.extrapolate_dft_vjp(..., mode="implicit")`, we implement exact Implicit-Function-Theorem (IFT) differentiation grounded in three numerical-linear-algebra guarantees:

1. **Tight SVD-Stabilized VarPro Stationarity**:
   Hua–Sarkar Matrix Pencil poles are polished via trust-region Levenberg–Marquardt (never forming $V^H V$) on $\Phi(\boldsymbol{\theta}, Y_w) = \frac{1}{2}\|P_\perp(\boldsymbol{\theta}) Y_w\|_F^2$ until the exact Envelope-Theorem stationarity condition holds:
   $$F_{\text{stat}}(\boldsymbol{\theta}^*, Y_w) = \nabla_{\boldsymbol{\theta}} \Phi(\boldsymbol{\theta}^*, Y_w) = 0, \qquad g_{c, k} = -\left(\mathbf{d}_k^H R\right)\mathbf{c}_k^*, \quad \mathbf{d}_k = n\,\mathbf{v}_k$$
2. **Exact Closed-Form Split Analytic Hessian (Zero Finite-Difference Step Error)**:
   Differentiating $g_{c, k}$ via the complete two-term Golub–Pereyra derivatives of $C = V^+ Y_w$ and $R = P_\perp Y_w$ yields the exact split:
   $$H_{\boldsymbol{\theta}\boldsymbol{\theta}} = \frac{\partial F_{\text{stat}}}{\partial \boldsymbol{\theta}} = J_1^T J_1 + H_{\text{curv}}, \qquad J_{1, m} = -P_\perp(\mathbf{d}_m \mathbf{c}_m^T), \quad H_{\text{curv}} = O(\|R\|_F)$$
   Factoring $J_1 = U_J \Sigma_J V_J^T$ directly via SVD avoids squaring $\kappa(J_1)$ on closely spaced poles, solving the exact preconditioned system:
   $$H_{\boldsymbol{\theta}\boldsymbol{\theta}}^{-1} g = V_J \Sigma_J^{-1} \left(I + \Sigma_J^{-1} V_J^T H_{\text{curv}} V_J \Sigma_J^{-1}\right)^{-1} \Sigma_J^{-1} V_J^T g$$
   followed by the exact closed-form bilinear adjoint for $-u^T (\partial F_{\text{stat}}/\partial Y_w)$:
   $$\bar{Y}_w \mathrel{+}= \operatorname{Re}\!\Big(P_\perp(W C) + (V^+)^H (W^H R)\Big), \qquad W_{n, k} = n\,\lambda_k^n\,(u_{\text{re}, k} + j u_{\text{im}, k})$$
3. **IEEE-754 Floating-Point Residual Noise-Floor Guard**:
   For exact noiseless fits, `lstsq(V, Y_w)` leaves rounding noise $\|R\|_F / \|Y_w\|_F = O(\epsilon_{\text{mach}}\,\kappa(V)) \sim 10^{-15}$. On ultra-close poles ($\Delta f = 10^{-4}$), multiplying pure roundoff by $\mathbf{d}^{(2)} = n^2 \mathbf{v}$ and dividing by $\sigma_{\min}(J_1)^2 \sim 10^{-8}$ fabricates spurious indefinite eigenvalues in $I + \Sigma_J^{-1} V_J^T H_{\text{curv}} V_J \Sigma_J^{-1}$. Whenever $\|R\|_F / \|Y_w\|_F \le 100\,\epsilon_{\text{mach}}\max(L, \kappa(V))$, the residual lies strictly below the backward-error noise floor and we set $R_{\text{eff}} = 0$ ($H_{\text{curv}} = 0$).

Verified on the stress suite (`docs/devlog/07_data/edges.py`):
- Close two-pole separation at `sv_tol=1e-10`: `sep=0.0004` error dropped from **2.353% → 0.00070%** (**3,375×** reduction); `sep=0.0001` error is **0.00293%**;
- Noisy single-channel signals (`noise = 0.001..0.3`): exact local IFT VJP matches central FD within **`1.2e-8`–`7.9e-5`**, and outperforms same-fit frozen differentiation by **~2,500×** on the weak-mode benchmark.

---

## 4. Resolution Limits: Rayleigh Limit & Hua–Sarkar Cramér–Rao Bound (CRLB)

Spectral extrapolation cannot bypass information-theoretic limits:
- When two poles lie deep below the **Rayleigh resolution limit** ($\Delta f \cdot T_{\text{win}} \ll 1$) or when a weak mode sits near the additive noise floor ($\text{SNR} = A/\sigma \lesssim 10$), the **Cramér–Rao Lower Bound (CRLB)** of exponential frequency estimation (Hua & Sarkar, 1990) grows rapidly and Hankel SVD may collapse unresolved pairs to a lower rank even when the fit residual appears small.
- Accordingly, `ExtrapolationResult` exposes **`used_extrapolation`**, **`fallback_reason`**, **`retained_rank`**, **`min_window_decay_observed`**, **`hessian_cond`**, and **`stationarity_grad_norm`**. Callers should inspect rank stability and $\kappa(H_{\boldsymbol{\theta}\boldsymbol{\theta}})$ (or test a tighter `sv_tol` / longer window) rather than trusting `fit_rel_error` alone.

---

## 5. Synthetic In-the-Loop Demonstration: Dual-Pole Coupled Bandpass Filter

In `examples/03_highq_cavity_extrap.py` (Part B), we demonstrate in-the-loop optimization on a **synthetic analytical** two-pole coupled resonator bandpass filter ($Q = 400$):
- Truncating the discrete time trace at $T = 1.0\tau$ broadens the two poles so a naive optimizer over-couples the normalized split to $\delta^*/\bar{\alpha} = 2.756$ (vs exact infinite-time discrete optimum $1.321$), producing a **-3.86 dB** center passband dip on the converged spectrum.
- Embedding `extrapolate_dft_vjp(..., mode="implicit")` inside every Adam step at the **exact same $T = 1.0\tau$** (a **6.6× reduction in required time-domain sample count / FDTD steps** relative to $6.6\tau$) converges to $\delta^*/\bar{\alpha} = 1.361$ (retaining a small **-0.41 dB** center dip, closely matching the $6.6\tau$ reference at **-0.44 dB**).
- Note: Part B evaluates an analytical ring-down model rather than stepping a 2D FDTD grid inside each iteration, so the **6.6×** factor measures time-series length / step reduction, not end-to-end FDTD wall-clock speedup.
