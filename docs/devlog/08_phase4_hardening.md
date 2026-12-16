# Devlog 08 — Phase 4 hardening and v0.1.0 preflight

2026-12-16 · Apple M3 · Python 3.13.2 · MLX 0.32.5 · NumPy 2.5.5 · SciPy 1.18.1

**The specified numerical and software regressions passed locally. Release approval is pending.** This review qualifies [Devlog 07](07_release_review.md). It covers resolved modes and explicit fallback. The weak-mode stress case still limits the reliable operating range.

| Stage | Revision | Evidence |
|---|---|---|
| Independent replay | `0dc318a` | [36 signal trials and 11 controls](08_data/edges_after.json), using the unmodified [diagnostic](07_data/edges.py) |
| Regression coverage | `a1e1671` | [26 extrapolation tests](../../tests/test_extrap.py), including identical forward fits, direct DFT transpose, diagnostics, FD and input contracts |
| Documentation and demonstration | `4eaf5aa` | Both READMEs, design and development notes, [example](../../examples/03_highq_cavity_extrap.py), [figure](../assets/phase4_highq_sensitivity.png) and [benchmark](../../benchmarks/phase4_highq_extrap.json) |
| Full local preflight | Clean export of `4eaf5aa` | [Measurements](08_data/verification.json) including both devices, standalone wheel, fallback checks and 99-cell comparison |

The concurrent documentation commit `67bbff6` introduced the paper draft and citation metadata. Commit `f9fa7f1` aligned the high-Q paragraph with these measurements. Neither changed the tested implementation.

## Numerical checks

All errors below are dimensionless fractions unless marked as percentages. The analytical reference holds the DFT probe frequency fixed. The local FD differentiates the fitted output with the noise realization held fixed.

| Input | Result | Decision |
|---|---|---|
| DC, zero, undamped cosine, growing cosine | Both VJP modes and forward returned direct-only results, rank 0 and zero tails. DC magnitude 6.4, undamped 3.27329 and growing 3.27340. Maximum absolute transpose discrepancy below 1e−14 | Pass |
| Imaginary input, invalid mode, two invalid windows, negative dt, mismatched channels or frequencies | One TypeError and six ValueErrors, no warnings | Pass |
| Separation 0.0004, sv_tol=1e−10 | Rank 4. Relative error 6.972e−6 vs infinite-time derivative, 4.924e−6 vs FD | Both below 1e−4 |
| Separation 0.0001, sv_tol=1e−10 | Rank 4. Relative error 2.934e−5 vs infinite-time derivative, 2.926e−5 vs FD | Both below 1e−4 |
| Damping 1e−3, 1e−4, 1e−5, 1e−7 | All four retained two poles. Worst analytical error 1.923e−9 | Below 1e−7 |
| Noise standard deviation 0.001, 0.01, 0.1, 0.3 | Local VJP relative error from 1.189e−8 to 7.946e−5 vs FD | Below 1e−4 |

The slowest decay case has a large local FD discrepancy at h=1e−7. Halving h changes that finite difference by about 73%. For this reason the slow-decay gate uses the analytical geometric-series derivative. The high-noise gate evaluates local differentiation only.

## Cavity and synthetic filter

The original and revised examples both reproduced all nine rounded Part A rows and all six Part B values. The fitted frequency changed by −7.12e−11 from the archived pre-review baseline. Part A compares two central differences with the same increment, 0.002. At 2,459 steps their difference is about 0.02% relative to the 45,000-step reference. The example uses 12,000 baseline samples to estimate the resonance.

The [independent cavity check](08_data/cavity_check.py) uses a discrete PEC frequency-domain transpose solve and a float64 stored-state reverse pass with the project's implicit spectral VJP. It checks every cell of the 11×9 design at a fixed discrete TM11 frequency. The production reverse-reconstruction path is outside this comparison.

| Steps | Relative L2 error | Worst cell relative error | Grid index |
|---:|---:|---:|---|
| 2,459 | 0.000645% | 0.000927% | (15, 16) |
| 4,099 | 0.000211% | 0.000323% | (18, 14) |

Part B uses an analytical two-pole model. The long and short records have 16,807 and 2,546 samples per iteration. Their ratio of 6.6× is a sample-count comparison. No end-to-end FDTD timing was measured. After 45 Adam updates the short direct, short extrapolated and long direct center dips were −3.86, −0.41 and −0.44 dB.

## Same-fit differentiation and scope

With seed 42, three normalized directions and FD step 1e−5, the two modes received identical polished poles, residues, spectra and output cotangents. The mean relative errors were 4.00545e−6 for implicit and 4.60955e−3 for frozen. The frozen-to-implicit ratio is **1,150.82×** on this implementation. The [earlier matched-fit measurement](07_data/results.json) was **2,514.56×**. At h=3e−6 on the revised implementation the ratio was approximately 801×. Tests retain the absolute accuracy gate and a conservative separation between methods.

Resolution remains a separate limitation. At default sv_tol=1e−5, separation 0.0002 retained two poles and produced 2.66% physical derivative error. A near-real pair at frequency 0.0001 collapsed to one pole with 43.69% error. In the [weak-mode stress test](08_data/weak_probe.py), amplitude 0.001 and noise standard deviation 1e−4 gave median errors of 11.45% and 11.51% over seeds 0–7 at 400 and 800 points. Only 0/8 and 1/8 met 2%. Treat the 2% goal as conditional. Expose the retained rank and check window and threshold sensitivity when interpreting close or weak modes.

## Release gate

- Passed on a local clean source export using the existing project environment. Explicit MLX CPU passed 46/46 in 6.45 s and Metal GPU passed 46/46 in 9.18 s. Durations are observations, not performance baselines.
- Built the development wheel in an isolated build environment and installed it in a temporary target with existing dependencies. Its source files matched the repository, the archive omitted proposals and its CPU suite passed 46/46 in 6.07 s. Hosted Actions and a fully fresh dependency installation remain unverified.
- Before a version cut, agree on the documented accuracy scope, confirm the public repository URL and author identity, replace the repository URL placeholders in `README.md`, `CONTRIBUTING.md` and `CITATION.cff` and update both `pyproject.toml` and `src/maxwell_mlx/__init__.py` from `0.1.0.dev0` to `0.1.0` together. Rebuild and test the release artifact.
- `CITATION.cff` already declares 0.1.0 and a release date. Reconcile both with the actual release. Confirm or remove the placeholder ORCID in the paper draft before submission.
- Keep the raw untracked `docs/proposals/` archive local pending owner approval. The tracked diagnostics and reports are sufficient for these release checks. Consider a local Git exclude after archival if the raw material should remain private. No tag, remote, global identity or proposal changes were made.

## Reproduction

Run from the repository root with the project environment active. Use an isolated export for Example 03 because it regenerates tracked outputs.

```bash
export PYTHONPATH="$PWD/src"
out=$(mktemp -d)
python3 -B docs/devlog/07_data/edges.py > "$out/edges.json"
python3 -B docs/devlog/08_data/cavity_check.py > "$out/cavity.json"
python3 -B docs/devlog/08_data/weak_probe.py > "$out/weak.jsonl"
python3 -B examples/03_highq_cavity_extrap.py
python3 -B -c 'import mlx.core as mx, pytest; mx.set_default_device(mx.cpu); print(mx.default_device()); raise SystemExit(pytest.main(["-q", "tests"]))'
python3 -B -c 'import mlx.core as mx, pytest; mx.set_default_device(mx.gpu); print(mx.default_device()); raise SystemExit(pytest.main(["-q", "tests"]))'
```
