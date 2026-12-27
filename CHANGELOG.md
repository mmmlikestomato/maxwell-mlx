# Changelog

## 0.2.0 — 2026-12-27

- Add space–time tiled Metal FDTD kernels (`fdtd.tiled`, up to 4,152.9 Mcells/s PEC and 3,635.3 Mcells/s CPML on Apple M3) and native Metal adjoint kernels.
- Add unified `Simulation -> run -> SimulationResult` API, `analysis`, `plotting`, `io`, `design`, `ports`, `cell`, and `robust` modules.
- Add CPC cross-solver open-boundary CPML & 196-cell reverse-adjoint validation (`cos = 0.99999894`, `306.87×` memory compression), unified performance scaling benchmarks, `PNGF` vs. `Ceviche` 20-trial speedup benchmark (`587.0×` per trial), and one-command `benchmarks/cpc_test_run.py` (0.69 s on Apple M3 Metal).
- Add CPC *Computer Programs in Physics* LaTeX manuscript (`paper/cpc/`) with compiled preview PDF and publication-grade figures.
- Add the optional Studio editor (`maxwell-studio`), five 2D project templates, live field and monitor views, and per-window recovery drafts.
- Verify 277/277 tests passing on both explicit `mx.cpu` and Metal `mx.gpu` backends. The previous v0.1.1 release is unchanged.

## 0.1.1 — 2026-12-17

- Restore the four runtime dependencies to the project table. The original v0.1.0 source archive fails to build. Use v0.1.1 for a clean install.
- Add Wi-Fi coverage, pulse radar and phased-array experiments. Include the radar scripts and reference data required to run tests from the source distribution.
- Cross-check three cavity grids with Meep and a dielectric perturbation with Ceviche. Store results and reproduction commands under [solver comparisons](benchmarks/comparison/README.md).
- Check the installed distribution in CI and document explicit CPU and Metal verification.
- Add an isolated four-example replay and a paired study of sensitivity error in weak resonances.
- Clarify whole-run storage, active versus retained matrices, percentage points and the scope of timing measurements. Keep legacy benchmark keys readable.
- Add executable API examples and reporting templates. Use SPDX metadata and include the MIT license in distributions. Solver equations are unchanged.

## 0.1.0 — 2026-12-16

First tagged snapshot of the 2D FDTD, TM adjoint, PNGF and spectral extrapolation modules. The dependency table error is documented in [Devlog 09](docs/devlog/09_clean_install.md). Keep this revision for provenance.
