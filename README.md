# `maxwell-mlx`

**Differentiable 2D electromagnetics and photonic inverse design on Apple Silicon.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-MLX%20%2F%20Metal-black.svg)](https://github.com/ml-explore/mlx)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](pyproject.toml)

English | [中文文档](README_zh.md)

**Try a home Wi-Fi experiment.** [Compare six router positions](examples/README.md#wifi) with a 2.4 and 5 GHz pulse simulation. See [measurements, CPU/Metal timings and model limits](docs/devlog/11_wifi_apartment.md).

![Moving a router changes the coverage in each bedroom. The last frame closes the left door.](docs/assets/wifi_overview.gif)

[Open the offline demo file](docs/wifi-demo.html), choose **Download raw file**, then open it in a browser. Switch bands, move the router or replay the pulse. The demo uses precomputed fields and has Chinese labels. The maps show relative field strength, not network speed.

## Two radar experiments

**05 · How far away is the reflector?** [Download the offline radar lab](docs/radar-demo.html) with **Download raw file** and open it in a browser. The 20 scenes have Chinese controls. Choose **双目标** and a 0.48 m gap. Switching from a short pulse to a long one merges two echo peaks into one. [Measurements](docs/devlog/12_radar_echo.md) · [Run the experiment](examples/README.md#radar)

**06 · Which direction did the echo come from?** A 16-element array scans 19 directions from −36° to +36°. The NumPy and MLX Metal simulations locate all three cylinders in the same range and angle bins. The targets lie on the scan angles. [See the figure](docs/assets/phased_array_radar.png) · [Results and limits](docs/devlog/13_phased_array_radar.md) · [Run the scan](examples/README.md#phased-array)

![The array steers from −36° to +36° as three peaks appear in the range–bearing map.](docs/assets/phased_array_radar_scan.gif)

---

## Why `maxwell-mlx`?

Use a Mac with Apple Silicon to simulate waves, optimize a two-dimensional layout or estimate the sensitivity of a resonance. MLX runs single-precision time stepping on Metal or CPU. NumPy and SciPy handle double-precision fitting and sparse solves on CPU.

1. **Differentiable 2D FDTD (`fdtd`)** — Yee-grid TM/TE stepping with CPML and a reverse-reconstruction adjoint for TM (inspired by *arXiv:2609.30039*). With periodic checkpoints disabled, the adjoint saves the final box fields and four magnetic boundary strips per step. Reconstruction storage scales as $O(N_{\text{box}} + N_t P)$ for a box with $N_{\text{box}}$ cells and perimeter $P$ in grid units.
2. **Frequency-domain design with low-rank updates (`pngf`)**: Exact 2D FDFD **Precomputed Numerical Green Functions** + Woodbury low-rank updates (inspired by *arXiv:2610.02821*), extended with **weighted worst-case and mean optimization across nominal, eroded and dilated masks**.
3. **High-Q sensitivity estimation (`extrap`)** — Fit damped modes to a late-time trace and differentiate the extrapolated spectrum. The API reports rank, window decay and direct-only fallback.

---

## Quickstart (Apple Silicon macOS)

Use Python 3.11 or later. Use [v0.1.1](https://github.com/mmmlikestomato/maxwell-mlx/releases/tag/v0.1.1) to reproduce these results. The original v0.1.0 tag fails to build due to misplaced dependency metadata. See the [changelog](CHANGELOG.md).

[Executable API guide](docs/api.md) · [Examples](examples/README.md) · [Research workflow](docs/research.md) · [Meep and Ceviche comparisons](benchmarks/comparison/README.md) · [Report a result or get help](CONTRIBUTING.md) · [Citation](CITATION.cff)

```bash
git clone --branch v0.1.1 https://github.com/mmmlikestomato/maxwell-mlx.git
cd maxwell-mlx
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python tools/verify.py cpu
```

Check your Apple Silicon Metal GPU runtime:

```python
import maxwell_mlx
print(maxwell_mlx.device_summary())
```

---

## Benchmarks & Early Results (Apple M3 · 16 GB)

### Phase 1: 2D TMz/TEz FDTD + CPML on Apple M3 Metal GPU

| Grid (`TMz + CPML`, `f32`) | NumPy CPU | MLX Eager | MLX `mx.compile` | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| `128×128` | 163.0 Mcells/s | 128.1 Mcells/s | **356.6 Mcells/s** | **2.19×** |
| `256×256` | 224.4 Mcells/s | 297.1 Mcells/s | **903.7 Mcells/s** | **4.03×** |
| `512×512` | 242.3 Mcells/s | 275.9 Mcells/s | **792.5 Mcells/s** | **3.27×** |
| `1024×1024` | 208.0 Mcells/s | 218.4 Mcells/s | **681.9 Mcells/s** | **3.28×** |

- **Physics validation**: CPML reflection **-102.65 dB (TMz)** / **-102.53 dB (TEz)**; PEC cavity $\text{TM}_{11}$ error **0.124%**; discrete Yee symplectic energy drift **$2.05 \times 10^{-7}$**.

<p align="center">
  <img src="docs/assets/phase1_wave_scattering.gif" width="46%" alt="2D TMz Photonic Nanojet" />
  <img src="docs/assets/phase1_m3_throughput.png" width="51%" alt="Apple M3 FDTD Throughput" />
</p>

### Phase 2: Reverse-Reconstruction Adjoint (`arXiv:2609.30039`)

- **Measured peak Metal memory on M3 (256×256 grid)**: **88.2 MiB → 93.0 MiB** from $N_t = 100$ to $1600$ steps (**9.0× less MLX peak RAM** than directly measured naive full-tape autodiff at $N_t = 1600$: 92.95 MiB vs 838.19 MiB).
- **Exact discrete gradients**: **< $10^{-5}$** relative error vs full-tape `mx.grad` across all design pixels; **$3.1\times 10^{-7}$–$3.6\times 10^{-7}$** vs independent `float64` central FD (both outside and inside `design_slice`).
- **Flagship Showcase #1 (`examples/01_waveguide_bend_fdtd.py`)**: Broadband 1.50–1.60 μm freeform 90° silicon waveguide bend optimized in **30.0 seconds** on Apple M3 — **14.15% → 98.64% hard-binary transmission** (97.36% / 99.45% / 98.31%, independently verified **98.41%–98.89%** across 201 wavelengths over 12,600 steps and **98.59%** at 3× finer mesh).

<p align="center">
  <img src="docs/assets/phase2_waveguide_bend_opt.gif" width="54%" alt="90-degree Waveguide Bend Inverse Design Evolution" />
  <img src="docs/assets/phase2_memory_wall.png" width="43%" alt="Breaking the FDTD Adjoint Memory Wall on Apple M3" />
</p>

### Phase 3: PNGF and a ±50 nm discrete etch study (`arXiv:2610.02821`)

- **2,041× single-trial evaluation speedup on M3**: **0.0149 ms** per rank-8 Woodbury update vs **30.32 ms** full 2D FDFD (**0.86 s** one-time precompute, **39.1 MiB active / 78.3 MiB total** RAM with reset copy), matching independent full-wave FDFD to **$1.5 \times 10^{-14}$**.
- **Flagship Showcase #2 (`examples/02_splitter_pngf_robust.py`)**: Standard PNGF DBS hits **97.0%** nominal in **0.34 s** but collapses to **15.5%** under -50 nm design-region over-etching; our **Robust PNGF DBS** runs in **7.94 s** and lifts worst-case ±50 nm 4-connectivity etch transmission to **87.0% (+71.5 percentage points)**. Nominal transmission falls from 97.02% to 90.32%. The example exports [SVG](docs/assets/phase3_splitter_robust.svg) & binary [GDSII v6.0](docs/assets/phase3_splitter_robust.gds).

<p align="center">
  <img src="docs/assets/phase3_pngf_splitter_robust.png" width="88%" alt="PNGF Standard vs Fabrication-robust 50:50 Power Splitter" />
</p>

### Phase 4 — High-Q sensitivity and differentiable Matrix Pencil extrapolation

[Example 03](examples/03_highq_cavity_extrap.py) separates a simulated cavity from a synthetic optimization experiment.

- **MLX cavity, Q ≈ 160.** At 2,459 steps ($0.6\tau$), the direct sensitivity differed from the 45,000-step reference by 90.75%. Extrapolation reduced that difference to **0.02%**. Both use a central difference with $\Delta\varepsilon=0.002$. The example estimates resonance from 12,000 baseline samples.
- **[Same-fit gradient check](docs/devlog/08_phase4_hardening.md).** With identical polished poles and residues, the frozen approximation's mean relative error was **about 1,151×** the implicit VJP's on three seeded directions at FD step `1e-5`. The [earlier audit](docs/devlog/07_release_review.md) measured about 2,500× before the solver update. The ratio depends on the finite-difference step.
- **Synthetic dual-pole filter, Q = 400.** The short and long loops use 2,546 and 16,807 samples per iteration. The **6.6×** ratio describes sample counts. The analytical model provides no end-to-end FDTD timing. After 45 Adam updates the short-window center dip improved from −3.86 dB to **−0.41 dB** with extrapolation. The long direct reference retained −0.44 dB.

Check `used_extrapolation` and `fallback_reason` before using a completed spectrum. For unresolved modes, compare the retained rank and gradient across window lengths and SVD thresholds.

<p align="center">
  <img src="docs/assets/phase4_highq_sensitivity.png" width="96%" alt="MLX cavity finite differences, synthetic filter passband and 45-step optimization" />
</p>

---

## Roadmap

- [x] **Phase 0**: Repository scaffolding, lightweight M3 MLX environment, smoke tests & devlog baseline
- [x] **Phase 1**: Core Apple MLX 2D TM/TE FDTD + CPML + analytical validation (**-102 dB** CPML, **904 Mcells/s** on M3)
- [x] **Phase 2**: Reverse-Reconstruction Adjoint (**~90 MiB on the tested grid**, **98.6% hard-binary** broadband 90° bend in **30s**)
- [x] **Phase 3**: Sub-millisecond PNGF (**2,041× single-trial speedup**, **$1.5\times 10^{-14}$** relative error) + **±50 nm robust 50:50 splitter** & **GDSII** export
- [x] **Phase 4** — MLX cavity sensitivity, implicit VJP and synthetic dual-pole optimization
- [x] **Peer-Review Audit & Hardening**: Independent `float64`/`complex128` verification & contract fixes ([Devlog 05](docs/devlog/05_peer_review_fixes.md), [Devlog 06](docs/devlog/06_cpu_metal.md), [Devlog 07](docs/devlog/07_release_review.md), [Devlog 08](docs/devlog/08_phase4_hardening.md))
- [x] **Phase 5** — [Local CPU and Metal tests and installed-package checks](docs/devlog/09_clean_install.md). The [CI workflow](.github/workflows/ci.yml) runs the CPU suite.
- [ ] Publish a verified release.

See [PLAN.md](PLAN.md) for the full architecture and numerical acceptance criteria, [CITATION.cff](CITATION.cff) for citation metadata, and [docs/devlog/](docs/devlog/) for phase-by-phase engineering logs.
