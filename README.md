# `maxwell-mlx`

**Apple Silicon native differentiable electromagnetics & sub-millisecond inverse design.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-MLX%20%2F%20Metal-black.svg)](https://github.com/ml-explore/mlx)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](pyproject.toml)

English | [中文文档](README_zh.md)

---

## Why `maxwell-mlx`?

Open-source differentiable electromagnetic solvers today are overwhelmingly CUDA/JAX-first, leaving Apple Silicon (M1–M4) researchers and engineers with sluggish CPU fallbacks or broken GPU backends.

`maxwell-mlx` is built natively around **Apple MLX + Metal unified memory** (heterogeneous `float32` Metal GPU stepping + `float64` Apple Accelerate CPU sparse/spectral linear algebra) and implements three 2026 frontier algorithmic breakthroughs so full-wave inverse design runs **locally in seconds to minutes on a 16 GB MacBook**:

1. **Memory-Wall-Free Differentiable 2D FDTD (`fdtd`)**: Yee-grid 2D TM/TE FDTD + CPML + boundary-recorded **Reverse-Reconstruction Adjoint** (inspired by *arXiv:2609.30039*), reducing gradient memory from $O(N_t \cdot N_{\text{cell}})$ to $O(N_{\text{cell}})$.
2. **Sub-Millisecond PNGF Inverse Design (`pngf`)**: Exact 2D FDFD **Precomputed Numerical Green Functions** + Woodbury low-rank updates (inspired by *arXiv:2610.02821*), extended with **Nominal / Erosion / Dilation Min-Max fabrication-robust optimization**.
3. **High-Q Resonant Sensitivity Fix (`extrap`)**: Reproduces and resolves the FDTD S-parameter sensitivity delayed-convergence pitfall (*arXiv:2610.28496*) via **implicit-differentiation Matrix Pencil extrapolation** inside the optimization loop.

---

## Quickstart (Apple Silicon macOS)

```bash
git clone https://github.com/<your-username>/maxwell-mlx.git
cd maxwell-mlx
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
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

### Phase 2: Memory-Wall-Free Reverse-Reconstruction Adjoint (`arXiv:2609.30039`)

- **Flat peak Metal memory on M3 (256×256 grid)**: **88.2 MB → 93.0 MB** from $N_t = 100$ to $1600$ steps (**9.0× less MLX peak RAM** than directly measured naive full-tape autodiff at $N_t = 1600$: 92.95 MiB vs 838.19 MiB).
- **Exact discrete gradients**: **< $10^{-5}$** relative error vs full-tape `mx.grad` across all design pixels; **$3.1\times 10^{-7}$–$3.6\times 10^{-7}$** vs independent `float64` central FD (both outside and inside `design_slice`).
- **Flagship Showcase #1 (`examples/01_waveguide_bend_fdtd.py`)**: Broadband 1.50–1.60 μm freeform 90° silicon waveguide bend optimized in **30.0 seconds** on Apple M3 — **14.15% → 98.64% hard-binary transmission** (97.36% / 99.45% / 98.31%, independently verified **98.41%–98.89%** across 201 wavelengths over 12,600 steps and **98.59%** at 3× finer mesh).

<p align="center">
  <img src="docs/assets/phase2_waveguide_bend_opt.gif" width="54%" alt="90-degree Waveguide Bend Inverse Design Evolution" />
  <img src="docs/assets/phase2_memory_wall.png" width="43%" alt="Breaking the FDTD Adjoint Memory Wall on Apple M3" />
</p>

### Phase 3: Sub-Millisecond PNGF & ±50 nm Fabrication-Robust Min-Max Optimization (`arXiv:2610.02821`)

- **2,041× single-trial evaluation speedup on M3**: **0.0149 ms** per rank-8 Woodbury update vs **30.32 ms** full 2D FDFD (**0.86 s** one-time precompute, **39.1 MB active / 78.2 MB total** RAM with reset copy), matching independent full-wave FDFD to **$1.5 \times 10^{-14}$**.
- **Flagship Showcase #2 (`examples/02_splitter_pngf_robust.py`)**: Standard PNGF DBS hits **97.0%** nominal in **0.34 s** but collapses to **15.5%** under -50 nm design-region over-etching; our **Robust Min-Max PNGF DBS** runs in **7.94 s** and lifts worst-case ±50 nm 4-connectivity etch transmission to **87.0% (+71.5% gain)**, exporting verified [SVG](docs/assets/phase3_splitter_robust.svg) & binary [GDSII v6.0](docs/assets/phase3_splitter_robust.gds).

<p align="center">
  <img src="docs/assets/phase3_pngf_splitter_robust.png" width="88%" alt="PNGF Standard vs Fabrication-Robust Min-Max 50:50 Power Splitter" />
</p>

### Phase 4: High-Q FDTD Delayed Sensitivity Convergence & Implicit-Diff Matrix Pencil (`arXiv:2610.28496`)

- **11× shorter high-Q sensitivity solves on M3 MLX FDTD ($Q = 160$)**: At $T = 0.6\tau$ (2,459 steps), direct DFT sensitivity error is **90.75%** (needing $6.6\tau = 27,050$ steps to hit 1.06%), while our Matrix Pencil extrapolation hits **0.02%** error.
- **> 100,000× lower weak-signal gradient error**: Exact Implicit-Function-Theorem VJP (`mode="implicit"`) reaches **$9.0\times 10^{-7}$–$3.2\times 10^{-6}$** vs **15.7%–405%** for the 1-term frozen derivative on noisy single-channel signals.
- **Flagship Showcase #3 (`examples/03_highq_cavity_extrap.py`)**: Solves in-the-loop optimization of a $Q = 400$ dual-pole bandpass filter at $T = 1.0\tau$ (**6.6× faster**), eliminating the naive **-3.86 dB** over-coupled passband dip down to **-0.41 dB** (matching the $6.6\tau$ reference at -0.44 dB).

<p align="center">
  <img src="docs/assets/phase4_highq_sensitivity.png" width="96%" alt="High-Q FDTD Delayed Sensitivity Convergence and Dual-Pole In-the-Loop Extrapolation" />
</p>

---

## Roadmap

- [x] **Phase 0**: Repository scaffolding, lightweight M3 MLX environment, smoke tests & devlog baseline
- [x] **Phase 1**: Core Apple MLX 2D TM/TE FDTD + CPML + analytical validation (**-102 dB** CPML, **904 Mcells/s** on M3)
- [x] **Phase 2**: Memory-wall-free Reverse-Reconstruction Adjoint (**flat ~90 MB RAM**, **98.6% hard-binary** broadband 90° bend in **30s**)
- [x] **Phase 3**: Sub-millisecond PNGF (**2,041× speedup**, **$1.5\times 10^{-14}$** exactness) + **±50 nm Robust Min-Max 50:50 splitter** & **GDSII** export
- [x] **Phase 4**: High-Q FDTD delayed sensitivity (**0.02%** at $0.6\tau$, **11× shorter**) + **in-the-loop implicit-diff Matrix Pencil** (**-3.86 dB → -0.41 dB** dip fix)
- [x] **Peer-Review Audit & Hardening**: Independent `float64`/`complex128` verification & contract fixes ([docs/devlog/05_peer_review_fixes.md](docs/devlog/05_peer_review_fixes.md))
- [ ] **Phase 5**: Benchmarks, animations, documentation & `v0.1.0` public release

See [PLAN.md](PLAN.md) for the full architecture and numerical acceptance criteria, and [docs/devlog/](docs/devlog/) for phase-by-phase engineering logs.
