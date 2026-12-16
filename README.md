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

---

## Roadmap

- [x] **Phase 0**: Repository scaffolding, lightweight M3 MLX environment, smoke tests & devlog baseline
- [x] **Phase 1**: Core Apple MLX 2D TM/TE FDTD + CPML + analytical validation (**-102 dB** CPML, **904 Mcells/s** on M3)
- [ ] **Phase 2**: Memory-wall-free Reverse-Reconstruction Adjoint + freeform 90° waveguide bend showcase
- [ ] **Phase 3**: Sub-millisecond PNGF engine + fabrication-robust Min-Max power splitter & SVG/GDSII export
- [ ] **Phase 4**: High-Q resonant FDTD sensitivity delayed-convergence benchmark & implicit-diff extrapolation fix
- [ ] **Phase 5**: Benchmarks, animations, documentation & `v0.1.0` public release

See [PLAN.md](PLAN.md) for the full architecture and numerical acceptance criteria, and [docs/devlog/](docs/devlog/) for phase-by-phase engineering logs.
