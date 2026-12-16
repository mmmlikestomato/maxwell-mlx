# Devlog 01 — Phase 1: Core Apple MLX 2D FDTD Engine & Physics Benchmarks

- **Date**: 2026-12-16
- **Phase**: Phase 1 (`maxwell_mlx.core`, `maxwell_mlx.fdtd`, `maxwell_mlx.viz`)

## 1. What Was Built

- **`maxwell_mlx.core`**:
  - `YeeGrid2D` + `UnitScale` (normalized natural units $c_0 = \varepsilon_0 = \mu_0 = 1$ with SI converters)
  - `build_cpml_2d` (1D broadcastable half-cell exact stretched-coordinate CPML)
  - `GaussianPulse`, `ContinuousWave`, `PointSource2D`, `LineSource2D`
  - `PointProbe2D`, `LineDFTMonitor2D` (zero-history on-the-fly running DFT)
- **`maxwell_mlx.fdtd`**:
  - `FDTD2D` supporting both **`TMz`** and **`TEz`** polarizations, optional semi-implicit electric loss ($\sigma_e \ge 0$), `mx.compile` Metal kernel fusion, and chunked graph evaluation (`eval_every=32`).
- **`maxwell_mlx.viz`**:
  - `plot_field_2d` (diverging colormap + dielectric contour + PML boundary box) and `save_wave_gif` (palette-quantized compact GIF export).

## 2. Physics Verification Telemetry (Measured on Apple M3)

All 8 tests in `tests/` (`test_smoke.py` + `test_fdtd2d.py`) pass in **0.92s** on `Device(gpu, 0)`:

| Physics Gate | Target | Measured | Status |
| :--- | :--- | :--- | :---: |
| TMz CPML reflection (`npml=16`) | < -60 dB | **-102.65 dB** | PASS |
| TEz CPML reflection (`npml=16`) | < -60 dB | **-102.53 dB** | PASS |
| PEC cavity $\text{TM}_{11}$ eigenfrequency error | < 0.5% | **0.124%** | PASS |
| PEC cavity $\text{TE}_{10}$ / $\text{TE}_{01}$ error | < 0.5% | **< 0.5%** | PASS |
| Lossless Yee symplectic energy drift (500 → 1200 steps) | < 1e-4 | **2.05e-07** | PASS |
| Compiled vs eager & on-the-fly vs offline DFT | < 1e-4 | **< 1e-5** | PASS |

## 3. Apple M3 Metal GPU vs NumPy CPU Throughput (`2D TMz + CPML`, `float32`, 400 steps)

Data archived in `benchmarks/phase1_m3_fdtd.json` and plotted in `docs/assets/phase1_m3_throughput.png`:

| Grid | NumPy CPU (Mcells/s) | MLX Eager (Mcells/s) | MLX `mx.compile` (Mcells/s) | Speedup vs NumPy |
| :--- | ---: | ---: | ---: | ---: |
| `128×128` | 163.0 | 128.1 | **356.6** | **2.19×** |
| `256×256` | 224.4 | 297.1 | **903.7** | **4.03×** |
| `512×512` | 242.3 | 275.9 | **792.5** | **3.27×** |
| `1024×1024` | 208.0 | 218.4 | **681.9** | **3.28×** |

## 4. Engineering Notes & Pitfalls Caught

1. **TEz cavity low-frequency spectral leakage**: With only 3000 steps (~11 cycles of $\text{TE}_{10}$), Hann-windowed FFT had 0.645% peak pull from the nearby $\text{TE}_{01}$ mode and initial pulse transient. Extending the ring-down to 9000 steps and trimming the initial excitation transient immediately brought both $\text{TE}_{10}$ and $\text{TE}_{01}$ well inside the 0.5% gate.
2. **Exact Yee symplectic invariant**: Naive $\frac{1}{2}(\varepsilon |E^n|^2 + \mu |H^{n+1/2}|^2)$ oscillated by `9.08e-3` due to the half-step time stagger. Pairing $E^n$ with $H^{n-1/2} \cdot H^{n+1/2}$ dropped the drift to **`2.05e-07`**, directly validating the discrete conservation law of our implementation.
3. **Why `256×256` peaks at 903.7 Mcells/s**: At `256×256`, all 7 float32 state arrays occupy only ~1.8 MB—fitting comfortably inside Apple M3's GPU SLC/L2 cache—before saturating external 100 GB/s unified memory bandwidth at `1024×1024` (~682 Mcells/s).

## 5. Visual Showcase

Generated `examples/00_wave_scattering_demo.py` (2D TMz photonic nanojet on an $n = 2.0$ dielectric cylinder):
- `docs/assets/phase1_wave_scattering.gif` (2.8 MB)
- `docs/assets/phase1_wave_scattering_final.png` (295 KB)

## 6. Next Up — Phase 2

Implement **Boundary-Recorded Reverse-Reconstruction Adjoint** (*arXiv:2609.30039*) on top of our MLX FDTD kernels:
- Exact gradient check vs central finite differences (`< 1e-3` in `float32`)
- Memory scaling benchmark on M3 16 GB ($O(N_{\text{cell}})$ vs $O(N_t N_{\text{cell}})$)
- Flagship Showcase #1: Freeform 90° silicon waveguide bend inverse design (> 95% transmission + topology evolution GIF).
