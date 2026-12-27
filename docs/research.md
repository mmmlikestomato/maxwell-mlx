# Research use and reproduction

## Can stable fitted poles still give an inaccurate sensitivity?

This internal numerical study uses the public spectral API to test a failure mode of short resonant records. A design parameter shifts a weak resonance in the presence of a much stronger one. We want to know whether accurate differentiation of the fitted signal establishes that the recovered derivative is physically accurate. The comparison informed a change to the [API guide](api.md). It recommends checking the physical derivative separately even if all fits have the same rank.

### Reproduce

From the repository root with the package installed, save results outside the checkout. The command prints per-condition summaries to standard error and the full JSON to standard output.

```bash
out=$(mktemp -d)
python -I -B benchmarks/weak_mode_study.py > "$out/weak_mode.json"
python -I -B docs/devlog/08_data/cavity_check.py > "$out/cavity.json"
```

[Study code](../benchmarks/weak_mode_study.py) · [Paired records](devlog/10_data/weak_mode.json) · [Cavity reference implementation](devlog/08_data/cavity_check.py) · [Earlier validation](devlog/08_phase4_hardening.md)

### Protocol

The weak-mode study uses 400 samples spaced by 0.05 normalized time units. The strong and weak frequencies are 0.65 and 0.8 cycles per unit time, with amplitudes 1 and 0.001 and decay rates 0.05 and 0.01. The observable is the imaginary part of the completed DFT at a fixed frequency of 0.8. The parameter is the weak mode's angular frequency. Only the signal changes when differentiating. The probe frequency and additive noise realization stay fixed.

For each of two noise levels the script reuses seeds 0 through 31. Both derivative methods use identical polished poles, residues and spectra. It records the baseline rank and ranks at positive and negative perturbations for each of two difference steps. The summary uses trials with rank four at all five evaluations. Inspect excluded cases separately. All 64 conditions qualified in this run.

Each row records the two references and both derivatives. Relative error is the absolute value of derivative divided by reference minus one. The local reference refits the noisy trace at both perturbations. The physical reference differentiates the noise-free infinite discrete geometric series analytically.

| Noise SD | Frozen local median | Implicit local median | Frozen physical median | Implicit physical median |
|---|---:|---:|---:|---:|
| 1e−5 | 4.04e−4 | 1.01e−6 | 2.13% | 2.07% |
| 1e−4 | 3.61e−3 | 4.28e−6 | 27.62% | 27.21% |

Local columns use the 1e−5 step and report fractions. The implicit derivative was closer to the local reference in 64 of 64 paired cases at both 1e−5 and 3e−6. It was closer to the physical reference in 38 of 64 cases. At the higher noise level neither method reached 2% physical error in any trial. This is a synthetic two-mode stress test. It provides no estimate of success on other devices or experimental measurements.

## How much of the trace should enter the fit?

The [window sweep](devlog/14_weak_mode_windows.md) pairs 32 seeds across four noise levels, three start times and two rank thresholds. At noise SD 1e−5 and threshold 1e−5, delaying the fit from the beginning to 65% of the record raised median physical error from 1.54% to 20.91% despite stable rank four. This synthetic signal has no source transient. Check the source shutoff time before applying the same comparison to cavity data. [Raw records](devlog/14_data/windows.json) · [Script](../benchmarks/weak_mode_windows.py)

[Separating start and duration](devlog/15_weak_mode_factorial.md) on 64 new seeds showed that extending the fit from 140 to 400 samples reduced physical error in 372 of 384 pairs. Agreement between nested windows did not reliably identify accurate gradients. Keep a separate physical reference.

## Which errors can two solvers share?

[Reproduce the Meep and Ceviche checks](../benchmarks/comparison/README.md). On the coarsest cavity grid the two time-domain solvers agreed within one part per million, yet both missed the analytical frequency by about 0.069%. Refining the grid reduced this shared error. The second test compares the complex fields and one sensitivity of a discrete frequency-domain problem. The [archived comparison](../benchmarks/comparison/) runs without either optional reference package.

## Additional workflows

| Workflow | Reference and interpretation |
|---|---|
| [Cavity](../examples/03_highq_cavity_extrap.py) | Compare nine windows with a long-run finite difference. The separate 99-cell experiment uses a stored trajectory and a discrete frequency-domain transpose. The analytical filter in Part B measures sample counts. |
| [Bend](../examples/01_waveguide_bend_fdtd.py) | Check the binary transmission and reconstruction storage. [Adjoint tests](../tests/test_adjoint2d.py) compare gradients with full-history autodiff and finite differences. |
| [Splitter](../examples/02_splitter_pngf_robust.py) | Compare nominal, eroded and dilated masks, a fresh frequency-domain solve and saved geometry. The nominal transmission trade-off is 97.02% to 90.32% for a worst-case change from 15.50% to 87.04%. |

Run [examples 00–03 in isolation](../examples/README.md) to avoid overwriting reference outputs. For a result that differs, use the [feedback format](feedback.md). The records above document internal use. Document independent reproductions and downstream use separately with consent.
