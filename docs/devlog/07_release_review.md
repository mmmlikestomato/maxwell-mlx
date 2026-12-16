# Devlog 07 — Independent review of f12534d and the Phase 4 release gate

2026-12-16 · Apple M3 · Python 3.13.2 · MLX 0.32.5 · NumPy 2.5.5 · SciPy 1.18.1

**Hold v0.1.0.** The requested Phase 2 and 3 regression cases pass. The Phase 4 demonstration reproduces, but the extrapolator can return very large values for nondecaying signals and materially wrong gradients for poorly resolved poles. The default production solver is unchanged. This log qualifies the performance and accuracy statements in [Devlog 04](04_highq_sensitivity.md).

## 1. Regression checks

The numerical baseline was a separate export of `f12534dc5302befce7060464f860f29e299675a3`. With only [the CI and test changes](06_cpu_metal.md) at `70d13e0`, a second clean export passed 23/23 tests on explicitly selected CPU (6.21 s) and 23/23 on M3 Metal (10.98 s), using the existing project environment. GitHub-hosted CI remains unverified.

| Independent check | Measurement |
|---|---|
| 16 current-source cases | Worst relative L2 1.253e−5. Source at (24, 24) inside design, gradient relative error 3.628e−7 |
| 16 additive-source cases | Worst relative L2 1.333e−5. Same internal source, gradient relative error 2.222e−7 |
| PEC / PNGF | Sine residual 2.319e−14. Both corner diagonals 1355.556. Duplicate update rejected. Complex update mismatch 1.168e−15 |
| 30 updates and reset | Maximum trial/commit discrepancy 2.547e−15. Reset discrepancy 0. Retained matrix buffers including reset copy 215,168 bytes, equal to reported bytes |
| Six splitter states | Largest projection difference 7.217e−13 percentage points. GDS and SVG each have zero wrong cells. Nominal silicon has 10 four-connected components, including nine islands outside the port component |
| Unbounded objective | Adding 10 preserved 67 objective calls, two accepts, the mask and score trajectory after subtracting 10. Explicit None matched the default. Deliberately supplying an invalid bound of 1 reduced this to 11 calls and zero accepts |

The step comparison includes TMz and TEz, four PML configurations and both compilation modes. Only TEz current uses integer-time source samples. All other comparisons use half steps. The adjoint check uses independent float64 central differences down to h=0.0005. The reported buffer count excludes nonmatrix allocations. See [measurements and model parameters](07_data/results.json).

## 2. Phase 4 reproduction with the current source default

Running `examples/03_highq_cavity_extrap.py` in the export reproduced every rounded row in the nine-window table and every Part B field in `benchmarks/phase4_highq_extrap.json`. The fitted frequency changed by −7.12e−11. The source change matters when comparing absolute fields. The uniform PEC cavity now injects −Δt J/(ε+σΔt/2) at the source, which lies outside the design box.

For an independent check let z=exp(−2πifΔt), a=σΔt/2 and L be the negative Laplacian with Dirichlet boundaries on the 27×23 free nodes. Eliminating the magnetic field gives M=(1−z)diag(ε)+(1+z)aI+Δt²zL/(1−z). Solve M u=−Δt² Σ J[n]zⁿ e_src, then M u′=−(1−z)diag(mask)u. A transpose solve supplies the 99 individual derivatives. The fixed discrete TM11 frequency was 0.369846670323. These are infinite-time derivatives of the spatially and temporally discrete model.

| 2,459-step measurement | Relative error |
|---|---:|
| MLX extrapolated central difference vs 45,000-step MLX central difference, both h=0.002 | 0.01972% |
| Same extrapolated estimate vs independently differentiated frequency-domain response | 0.45308% |
| Same comparison at h=0.0005 | 0.12522% |
| Implicit VJP on MLX trace contracted with float64 tangent vs independent derivative | 0.00751% |
| Implicit VJP and independent float64 stored-state reverse pass over 99 cells | L2 0.000651%, worst cell 0.000939% |

Part A estimates the derivative by subtracting two completed spectra. The shared h cancels much of the discretization bias in the comparison. It does not test the production reverse reconstruction coupled to a lossy cavity. The separate VJP results use the stored-state reference or a mixed-precision directional contraction.

## 3. Release blockers and proposed checks

Run the [numerical diagnostic](07_data/edges.py) from a checkout with project dependencies. It records both rejected inputs and silent failures. It does not itself enforce acceptance thresholds.

```bash
out=$(mktemp)
PYTHONPATH=src python3 -B docs/devlog/07_data/edges.py > "$out"
echo "$out"
```

[36 damped trials and 11 controls](07_data/edges.json) use a fixed probe frequency. The tangent varies only the first modal frequency. For the damped tests the derivative of the imaginary spectrum has both a closed-form geometric-series reference and local central differences at h=1e−7 and 5e−8. Inspect the latter's drift at very small damping. Relative errors are stored as fractions. At DC a zero derivative has no relative error defined.

1. **Nondecaying records.** In `matrix_pencil.py`, initial pole clipping and the constrained VarPro updates can convert a unit pole to an artificial decay of order 1e−12 per step. For 128 constant ones at DC the direct magnitude was 6.4 and the completed magnitude 5.0001e10. An undamped cosine on resonance gave 2.4861e10. Neither infinite series converges. For DC the relative fit residual was only 1.85e−11. Reject or flag unresolved decay before computing a tail. Signal a direct-only fallback consistently to both forward and VJP callers and test the behavior. Preserve genuinely decaying high-Q inputs.
2. **Incorrect derivative even at fixed rank.** For two damped cosines with separation 0.0004 and sv_tol=1e−10 the fit retained four poles throughout. The VJP gave 31448.661 vs analytic 30725.793 and local FD 30725.803. Relative error was 2.353% with fit residual 3.66e−15. The implementation uses a fixed-step numerical Hessian and regularization. A separate analytic Hessian prototype reduced this case to 0.00597%, but worsened separation 0.0001 from 0.186% to 0.721%. The prototype remains unmerged. Verify conditioning, step dependence and stationarity before adopting a replacement.
3. **Unresolved modes.** With default sv_tol=1e−5, separation 0.0002 yielded two retained poles and 2.66% physical derivative error. A near-real pair at f=0.0001 collapsed to one pole, with 43.69% physical error despite agreement with local FD within 6.1e−8 relative. Report retained rank, conditioning and sensitivity to a longer window or tighter rank cutoff. A residual gate alone misses these cases.
4. **Noise and boundaries.** With a 0.001-amplitude weak mode and noise standard deviation 1e−4, median physical derivative errors across eight seeds were 11.45% at 400 samples and 11.51% at 800 samples. Only 0/8 and 1/8 met the 2% goal. Noiseless errors were below 4e−7 relative. These are synthetic stress cases. With fewer than six decimated window samples the code returned a direct DFT. On a resolved two-channel fit the largest absolute VJP discrepancy across ten boundary samples was 1.30e−6 or less.
5. **Contracts.** An invalid mode, negative dt and invalid window fractions were accepted. Imaginary-only input was cast to zero with a NumPy warning. Validate real input, interval, sampling and mode explicitly. Define the fallback and validate cotangent dimensions before matrix products.

## 4. Claims to qualify before publication

- `tests/test_extrap.py` compares the polished implicit fit with an unpolished frozen path using the polished upstream gradient. Forward spectra differ by 12.29%. Reusing the same fit reduces the ratio of mean errors over three directions from 829,091 to about 2,515. Keep the two comparisons separate. The Hessian is numerically approximated. The module header's JVP and smooth residual gate are absent from this public implementation.
- In the synthetic Part B loop the 45-iteration normalized splits were 2.7564 (short), 1.3611 (extrapolated) and 1.3776 (long). Minimizing the infinite-time discrete three-frequency objective independently gave 1.320905. The extrapolated result improves the objective but retains a −0.41 dB center dip. The 6.6× factor describes sample count. Three-run median wall times for the reproduced synthetic loops were 0.00354, 1.782 and 0.02042 s respectively. No end-to-end FDTD speedup was measured. Update both READMEs, Design 04, the example text and figure title together.
- At the baseline, 34 local README references resolved and the three badge URLs and MLX link returned HTTP 200. The 69 tracked files totaled 5,296,308 bytes. The English clone command contains a username placeholder, no Git remote is configured, and the package remains 0.1.0.dev0. Review Git identity before public distribution. Keep the untracked proposal archive pending its owner's decision. No tag or remote update was made.
