# Design Note 01 — 2D Yee FDTD, Staggered CPML & Metal Kernel Fusion in Apple MLX

> This note documents the mathematical discretization, boundary conditions, symplectic invariants, and Apple Silicon MLX performance engineering behind `maxwell_mlx.core` and `maxwell_mlx.fdtd`.

---

## 1. Normalized Natural Units ($c_0 = \varepsilon_0 = \mu_0 = 1$)

Apple Silicon Metal GPUs achieve peak throughput in `float32`. In raw SI units, $E / H \approx \eta_0 \approx 377\,\Omega$ and $\varepsilon_0 \approx 8.854\times 10^{-12}\,\text{F/m}$, which wastes dynamic range and complicates loss/PML scaling. Following Meep and photonic FDTD conventions, we normalize fields and time such that $c_0 = \varepsilon_0 = \mu_0 = 1$:

- **2D $\text{TM}_z$** ($E_z, H_x, H_y$):
  $$\frac{\partial H_x}{\partial t} = -\frac{1}{\mu_r}\frac{\partial E_z}{\partial y}, \qquad \frac{\partial H_y}{\partial t} = \frac{1}{\mu_r}\frac{\partial E_z}{\partial x}$$
  $$\varepsilon_r \frac{\partial E_z}{\partial t} + \sigma_e E_z = \frac{\partial H_y}{\partial x} - \frac{\partial H_x}{\partial y} - J_z$$

- **2D $\text{TE}_z$** ($H_z, E_x, E_y$):
  $$\mu_r \frac{\partial H_z}{\partial t} = \frac{\partial E_x}{\partial y} - \frac{\partial E_y}{\partial x} - M_z$$
  $$\varepsilon_{rx}\frac{\partial E_x}{\partial t} + \sigma_{ex} E_x = \frac{\partial H_z}{\partial y} - J_x, \qquad \varepsilon_{ry}\frac{\partial E_y}{\partial t} + \sigma_{ey} E_y = -\frac{\partial H_z}{\partial x} - J_y$$

Any physical length scale $L_0$ (e.g. $1\,\mu\text{m}$ for photonics or $1\,\text{mm}$ for microwave) maps transparently via `UnitScale(length_unit_m=L_0)`.

---

## 2. Exact Staggered Yee Grid & Boundary Alignment

On an $(n_x, n_y)$ grid with spacing $(\Delta x, \Delta y)$:

| Polarization | Field | Array Shape | Yee Coordinates | Outer PEC Boundary |
| :--- | :--- | :--- | :--- | :--- |
| **TMz** | $E_z$ | `(nx, ny)` | $(i, j)$ | $E_z[0,:] = E_z[-1,:] = E_z[:,0] = E_z[:,-1] = 0$ |
| **TMz** | $H_x$ | `(nx, ny-1)` | $(i, j+\tfrac{1}{2})$ | — |
| **TMz** | $H_y$ | `(nx-1, ny)` | $(i+\tfrac{1}{2}, j)$ | — |
| **TEz** | $H_z$ | `(nx-1, ny-1)` | $(i+\tfrac{1}{2}, j+\tfrac{1}{2})$ | — |
| **TEz** | $E_x$ | `(nx-1, ny)` | $(i+\tfrac{1}{2}, j)$ | $E_x[:,0] = E_x[:,-1] = 0$ |
| **TEz** | $E_y$ | `(nx, ny-1)` | $(i, j+\tfrac{1}{2})$ | $E_y[0,:] = E_y[-1,:] = 0$ |

With this convention, the physical PEC cavity span is **exactly** $L_x = (n_x - 1)\Delta x$, $L_y = (n_y - 1)\Delta y$ for both polarizations, and all boundary enforcement is pure functional `mx.pad(..., ((1, 1), (1, 1)))`—cleanly compatible with both `mx.compile` and `mx.grad`.

### Discrete Symplectic Energy Invariant
Because $E^n$ and $H^{n+1/2}$ are staggered by $\Delta t / 2$, the naive energy $\frac{1}{2}\sum(\varepsilon |E^n|^2 + \mu |H^{n+1/2}|^2)$ exhibits $O(\omega \Delta t)$ half-step oscillation. The exact discrete Yee symplectic invariant is:
$$\mathcal{E}^n = \frac{1}{2}\sum \varepsilon_r (E_z^n)^2 + \frac{1}{2}\sum \mu_r \left(H_x^{n-1/2} H_x^{n+1/2} + H_y^{n-1/2} H_y^{n+1/2}\right)$$
Measured over 700 free-ringing steps on Apple M3 (`float32`), relative drift is **$2.05 \times 10^{-7}$** (single-precision machine noise).

---

## 3. Half-Cell Exact Stretched-Coordinate CPML

Following Roden & Gedney (2000), the stretched-coordinate operator $\frac{\partial}{\partial \tilde{u}} = \frac{1}{\kappa_u}\frac{\partial}{\partial u} + \psi_u$ is evaluated at **exact integer ($i$) and half-integer ($i + 0.5$) coordinates** along each axis:

$$\sigma(d) = \sigma_{\max} d^m, \qquad \kappa(d) = 1 + (\kappa_{\max}-1)d^m, \qquad \alpha(d) = \alpha_{\max}(1-d)^{m_\alpha}$$
$$b = \exp\!\left[-\left(\frac{\sigma}{\kappa} + \alpha\right)\Delta t\right], \qquad a = \frac{\sigma}{\sigma\kappa + \kappa^2\alpha}(b - 1)$$

Storing $(b, a, \kappa^{-1})$ as 1D broadcastable MLX arrays (`(nx-2, 1)`, `(1, ny-2)`, `(nx-1, 1)`, `(1, ny-1)`) keeps CPML coefficient memory $O(n_x + n_y)$ while enabling fully vectorized branch-free Metal GPU kernels. With `npml = 16`, measured broadband reflection against an oversized reflection-free grid reaches **-102.65 dB (TMz)** and **-102.53 dB (TEz)**.

---

## 4. Why `mx.compile` Delivers a 3× Jump on Apple M3

Explicit FDTD is **memory-bandwidth bound**: each Yee+CPML step performs very few FLOPs per byte loaded. Without compilation (`MLX eager`), every array arithmetic op launches a separate Metal kernel and round-trips intermediate tensors through unified memory.

Wrapping the pure functional Yee+CPML step with `mx.compile` fuses the stencil differences, recursive CPML updates, and `mx.pad` into minimal Metal shaders, paired with chunked lazy evaluation (`eval_every = 32`). On Apple M3 (16 GB):
- `256×256`: **297.1 → 903.7 Mcells/s** (**3.04×** fusion gain, **4.03×** over NumPy CPU);
- `1024×1024`: **218.4 → 681.9 Mcells/s** (**3.12×** fusion gain, **3.28×** over NumPy CPU).
