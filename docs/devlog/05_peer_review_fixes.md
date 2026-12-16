# Devlog 05 — Independent Double-Precision Peer Review, Audit & Hardening Fixes

- **Date**: 2026-12-16
- **Baseline Commit**: `445e2dc` (Phase 2 reviewed at `fac69dc`, Phase 3 reviewed at `3fb4b29`)
- **Runtime & Precision**: Apple M3 (8-core CPU, 16 GB Unified Memory), macOS arm64, MLX `0.32.5` (`Device(gpu, 0)`, `float32` FDTD kernels) + SciPy `1.18.1` / NumPy `2.5.5` (`float64` / `complex128` FDFD & independent reference solvers)
- **Frozen Review Package**: `docs/proposals/` (unmodified baseline reports, NumPy `float64` FDTD reference `phase2/reference.py`, SciPy `complex128` FDFD reference `phase3/sweep.py`, and diagnostic scripts)

---

## 1. Independent Double-Precision Confirmation of Core Claims

Before modifying any code, we ran the collaborating reviewer's independent double-precision reference solvers against our baseline commit (`445e2dc`):

| Claim Audited | Independent Double-Precision Verification Result | Status |
| :--- | :--- | :--- |
| **Phase 1–2 Yee + CPML step kernels** (16 TMz/TEz/PML/compiled cases) | Max relative $L_2$ error **`1.33e-5`** vs independent `float64` `reference.py` | Confirmed |
| **Phase 2 90° bend broadband transmission** (44×44 binary mask) | **98.41%–98.89%** across 201 wavelengths (1.50–1.60 μm, 12,600 steps); 2×/3× mesh refinement: **98.60% / 98.59%** | Confirmed |
| **Phase 2 MLX peak memory wall** (`256×256`, 1,600 steps, directly measured) | **92.95 MiB** reverse-reconstruction vs **838.19 MiB** full-tape (**9.02×**) | Confirmed |
| **Phase 3 PNGF exactness** (30 Woodbury updates + gradient + 6 splitter states) | **`2.56e-15`** vs full sparse solve; **`1.65e-9`** adjoint FD; **0 wrong pixels** in decoded GDSII (164 rects) & SVG | Confirmed |

---

## 2. Before vs After Verification Matrix (Every Defect Fixed)

All measurements below were reproduced directly against the frozen diagnostic scripts (`docs/proposals/phase2/compare.py`, `docs/proposals/phase2/reference.py`, `docs/proposals/phase3/engine_check.py`, `docs/proposals/phase3/crosscheck.py`) on Apple M3 before (`445e2dc`) and after our fixes:

| # | Severity | Module | Finding | Pre-Fix (`445e2dc`) | Post-Fix | Fix Summary |
| :- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **HIGH** | `pngf/fdfd2d.py` | Low-boundary PEC asymmetry when `npml=0` (`df_x`, `db_x` both $n\times n$ missed left edge $-0.5$) | `sine_residual = 1.7502`; `corner_diag = [677.78, 1355.56]` | **`sine_residual = 2.32e-14`**; `corner_diag = [1355.56, 1355.56]` | Replaced with $(n+1)\times n$ forward incidence $D_f$, $D_b = -D_f^T$, and symmetric $(n+1)$ half-edge PML stretch factors at $u = -0.5 \dots n-0.5$. Also reduced `crosscheck.py` splitter amplitude diff from `3.49e-8` pp down to **`1.4e-14`–`7.2e-13` pp**! |
| **2** | **HIGH** | `pngf/engine.py` | Duplicate indices (`[40, 40]`) & complex `delta_eps` (`0.2j`) desynchronized `F` vs `eps_des`; non-atomic state updates | `repeated_mismatch = 1.23e-2`; `imag_mismatch = 2.25e-3` | `repeated_mismatch = "rejected"` (`ValueError`); **`imag_mismatch = 1.17e-15`** | Added `_validate_update` (1D integer dtype, bounds, uniqueness, finiteness), atomic solve-before-commit, and complex128 auto-promotion across `eps_des`, `set_design_eps`, `eval_design_eps`, and `local_eps_to_full`. |
| **3** | **HIGH** | `fdtd/adjoint2d.py` | Sources inside `design_slice` produced wrong-sign gradient (`grad-24`), contradicting docstring | `adj = -1.743e-6` vs `fd = +2.107e-4` (**100.8% error**, wrong sign) | **`rel_err = 3.63e-7`** (`current` mode) & **`2.22e-7`** (`additive` mode) | Undo internal `PointSource2D` / `LineSource2D` injections (including partial overlaps) during backward reconstruction with exact $\partial S_E / \partial \varepsilon_r$ handling; zero overhead when sources lie outside `design_slice`. Explicitly reject overlapping `UnidirectionalModeSource2D`, outer PEC sources, and CFL-violating `eps_full`. |
| **4** | **HIGH** | `fdtd/solver2d.py` | Unchecked material CFL (`eps_r=0.25` blew up to NaN/Inf) | `CFL-TMz/TEz = nonfinite` | **`rejected`** (`ValueError`) | Added finite/positive material checks and conservative stability guard `grid.courant < sqrt(min(eps_r) * min(mu_r))`. |
| **5** | **HIGH** | `fdtd/solver2d.py` | Soft source injection missed `-cb_ez` / `-ch_z` scaling and injected TEz `Hz` *after* `Ex/Ey` (1-step lag) | `current-TMz/TEz = FAIL`; `TE-order = 0.0` | **All 5 `current-*` & `TE-order` checks PASS** (`Ex_max = 2.71e-3`, match `float64` ref to `1.25e-5` across all 16 cases) | Upgraded default `source_mode="current"` to exact physical Maxwell currents (`Ez -= cb_ez * J_z` at $t_{n+1/2}$; `Hz -= ch_z * M_z` at $t_n$ split before `Ex/Ey` update via compiled `_step_tez_*_h` / `_e`). Kept `source_mode="additive"` explicitly selectable (`1.33e-5` parity). |
| **6** | **MEDIUM** | `fdtd/solver2d.py` | Sources on outer PEC rim (`ix=0`) polluted wall; duplicate probe / DFT names silently overwrote results | `PEC = 0.0336`; `probes/dft = duplicate accepted` | **`PEC = rejected`**; **`probes/dft = rejected`** | Added `_validate_tmz_interior` rejecting PEC-rim sources and unique-name validation on `probes` and `dft_monitors`. |
| **7** | **MEDIUM** | `pngf/engine.py` | `matrix_memory_mb` omitted reset snapshot buffers (reported 1× instead of 2× retained RAM) | `reported = 107,584 B` vs `retained = 215,168 B` | **`reported == retained == 215,168 B`** | `matrix_memory_mb` now reports total retained matrix RAM; added `active_matrix_memory_mb` and opt-out `keep_reset_copy=False` to halve RAM when `reset()` is unneeded. |
| **8** | **MEDIUM** | `pngf/optimizers.py` | Robust pruning hardcoded `fom <= 1.0`, breaking arbitrary FoMs > 1; cleanup score & timer scope unclear | False pruning for `fom > 1.0`; timer excluded initial sync | Safe default `fom_upper_bound=None` (pruning opt-in via `fom_upper_bound=1.0`); `peak_search_score` recorded; full-call wall timer | Prevents silent pruning bugs on general user FoMs while preserving fast 14.9 μs screening in `examples/02_splitter_pngf_robust.py`. |

---

## 3. Note on `source_mode="current"` vs Frozen `compare.py`

In the frozen diagnostic script `docs/proposals/phase2/compare.py`, `contracts()` tests the physical `current` convention (`Ez -= cb_ez * J_z`, `Hz -= ch_z * M_z` before `Ex/Ey`), while `parity()` and `gradient()` hardcoded `reference.run(..., 'additive')` to emulate the pre-fix implementation.

To keep both `FDTD2D` and `ReverseAdjointFDTD2D` physically consistent with Maxwell's equations (as recommended in `docs/proposals/README.md` §1–2), we made `source_mode="current"` the default in both classes while retaining `source_mode="additive"` as an explicit opt-in. Verified directly against `docs/proposals/phase2/reference.py` on Apple M3 Metal GPU:

- **16-case TMz/TEz/PML/compiled parity (`source_mode="current"` vs `reference.run(..., "current")`)**: max relative $L_2$ error = **`1.253e-5`** (`< 1e-4`)
- **16-case TMz/TEz/PML/compiled parity (`source_mode="additive"` vs `reference.run(..., "additive")`)**: max relative $L_2$ error = **`1.333e-5`** (`< 1e-4`)
- **Internal source `grad-24` (`source_mode="current"` vs `reference.run(..., "current")` FD)**: `adj = +3.19361675e-6`, `fd = +3.19361559e-6`, rel err = **`3.628e-7`**
- **Internal source `grad-24` (`source_mode="additive"` vs `reference.run(..., "additive")` FD)**: `adj = +2.10726808e-4`, `fd = +2.10726761e-4`, rel err = **`2.222e-7`**

---

## 4. Documentation & Metric-Scope Clarifications

In addition to code fixes, we updated `docs/design/02_reverse_reconstruction_adjoint.md`, `docs/design/03_pngf_woodbury_robust.md`, `README.md`, and `README_zh.md` to ensure every reported claim carries exact scope:

1. **Phase 2 time-window convergence**: Explicitly distinguished fast search + converged bend transmission at 1,050 steps (`98.64%` vs `98.65%` at 6,300 steps) from final-iteration gradient convergence (which requires longer windows, e.g., 6,300 steps for `0.16%` gradient diff vs 12,600 steps).
2. **Phase 2 passivity wording**: Scoped passivity from an algebraic claim about the quadratic objective to the measured passive behavior of the validated broadband bend (`98.41%–98.89%` independent `float64` check).
3. **Phase 2 `boundary_bytes` definition**: Explicitly noted it includes both the 4 perimeter strip tensors and the final interior box state `(Ez, Hx, Hy)`.
4. **Phase 3 speedup & memory口径**: Distinguished single rank-8 trial speedup (**2,041×**, 0.0149 ms vs 30.32 ms) from end-to-end wall time (which includes 0.86 s precomputation, commits, and larger-rank morphological checks), and reported both active (**39.1 MB**) and total retained (**78.2 MB** with reset copy) memory.
5. **Phase 3 ±50 nm robustness scope**: Clarified that the three-state Min-Max objective optimizes discrete 50 nm 4-connectivity shifts inside the design region only, and cited the independent 10 nm fine-grid global-bias stress test (`44.79%` vs `11.85%` at -50 nm; `64.28%` vs `64.09%` at -20 nm).

---

## 5. Regression Test Coverage Added

Expanded the test suite from 18 → **23 tests** (all **23/23 passing in 9.40 s** on Apple M3 Metal GPU):

- `tests/test_fdtd2d.py::test_fdtd2d_contracts_cfl_pec_sources_and_unique_names`
- `tests/test_adjoint2d.py::test_reverse_adjoint_internal_sources_and_validation`
- `tests/test_pngf.py::test_fdfd_pec_symmetry_and_discrete_sine_eigenmode`
- `tests/test_pngf.py::test_pngf_validation_complex_updates_and_memory_accounting`
- `tests/test_pngf.py::test_pngf_robust_optimizer_unbounded_fom_no_false_pruning`

---

## 6. Residual Scope & Known Limitations

- `FDTD2D` currently enforces a uniform scalar `courant` check against `sqrt(min(eps_r) * min(mu_r))`; materials with $\varepsilon_r \mu_r < 1$ require the user to lower `YeeGrid2D.courant` accordingly.
- `ReverseAdjointFDTD2D` assumes a lossless (`sigma_e = 0`, `mu_r = 1`) interior `design_slice`; overlapping `UnidirectionalModeSource2D` inside `design_slice` is rejected rather than differentiated through `eps_line`.
- All benchmarks remain 2D $\text{TM}_z/\text{TE}_z$ simulations; 3D FDTD / 3D FDFD and foundry physical fabrication validation remain future roadmap items.
