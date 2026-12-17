# Changelog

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
