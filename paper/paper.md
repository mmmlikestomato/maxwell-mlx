---
title: 'maxwell-mlx: Differentiable 2D Electromagnetics and Photonic Inverse Design on Apple Silicon'
tags:
  - Python
  - computational electromagnetics
  - FDTD
  - FDFD
  - inverse design
  - adjoint method
  - Apple Silicon
  - MLX
authors:
  - name: Jianqiang Ma
    orcid: 0009-0006-9799-0005
    corresponding: true
    affiliation: 1
affiliations:
  - name: Department of Electrical and Computer Engineering, University of Kassel, Kassel, Germany
    index: 1
date: 17 December 2026
bibliography: paper.bib
---

# Summary

A photonic waveguide confines light to a narrow path. A designer choosing the shape of a bend or a splitter needs to know how much light reaches each output and how those numbers would change if the device geometry changed. A numerical simulation can give an accurate transmission estimate while giving a poor estimate of its sensitivity to a design change.

`maxwell-mlx` is a Python package for simulating two-dimensional electromagnetic fields and designing photonic devices on Apple Silicon. It provides three independently usable tools. A time-domain solver propagates pulses and computes design gradients. A frequency-domain solver evaluates many discrete changes to a layout. A spectral estimator completes decaying signals and differentiates the estimated spectrum. Tests compare the package with analytical solutions and independent solvers. The accompanying repository provides executable examples and the data used to assess their accuracy.

# Statement of need

Students and researchers prototyping inverse designs on a laptop face several competing costs. Saving every field at every time step for a gradient calculation can exhaust memory. Repeating a sparse solve for each tentative pixel change makes a binary search expensive. A long-lived resonance can require many time steps before its derivative settles. These costs arise at different stages of a design study. A researcher may need a broadband gradient during exploration and a discrete search at a selected wavelength when investigating fabrication sensitivity.

The package targets small, reproducible studies on a single Apple Silicon Mac. A user can inspect the derivatives, compare two numerical approaches to the same quantity and export a binary layout for further inspection. The models are two-dimensional. Device performance in three dimensions and manufacturing yield require separate validation.

# State of the field

Meep provides general electromagnetic simulation capabilities [@Oskooi2010]. [Ceviche](https://github.com/fancompute/ceviche) supports differentiable electromagnetic calculations in Python [@Hughes2019]. FDTDX implements differentiable three-dimensional finite-difference time-domain simulation in JAX [@Mahlau2026]. [FDTDMEX](https://github.com/Jinge-Wang/FDTDMEX) provides a forward solver on Apple Silicon using MLX. Boundary reconstruction for time-domain adjoints [@Park2026], precomputed numerical Green functions for photonic design [@Nguyen2026] and differentiable extrapolation of resonant responses [@Kim2026] motivate the three modules.

The project targets researchers who want to test how a numerical approximation affects a design decision on a single Mac. For example, the same splitter layout can be evaluated with a fast update and a fresh sparse solve, while the same cavity trace can be analyzed with and without extrapolation. Extending an existing forward solver alone would still require an MLX transpose of the field update, a frequency-domain design state and a derivative for the fitted spectrum. Replacing a general solver's runtime with MLX would also tie its users to a hardware choice. Here the MLX implementation is confined to the parts that need its array operations and automatic differentiation. The frequency-domain and spectral algorithms accept NumPy arrays, so they can be tested independently or applied to traces from other solvers.

# Software design

The time-domain solver uses a staggered Yee grid [@Yee1966] with optional convolutional perfectly matched layers [@Roden2000]. It supports transverse electric and transverse magnetic propagation. MLX [@mlx2023] compiles single-precision stepping operations for CPU or Metal. The transverse magnetic adjoint reconstructs fields inside a lossless design box from the final fields and four magnetic boundary strips recorded at each step. The solver packs the strips into contiguous buffers so a small array view does not retain its entire parent field. This trades reverse computation and perimeter storage for a reduction in saved field history. Optional checkpoints trade additional storage for shorter reconstruction intervals.

For discrete design, a sparse factorization supplies the response to sources in the design region. The resulting dense Green matrices require storage that grows quadratically with the number of design cells. In exchange, the program can evaluate a small change without committing it. The splitter example uses a shared nominal state to score nominal, eroded and dilated masks. It combines the worst score with the mean across masks, weighting them by 0.85 and 0.15 respectively. This allows a design to trade nominal transmission for lower sensitivity to a specified etch perturbation.

The spectral module initializes damped modes with a matrix pencil [@Hua1990] and refines them using variable projection [@Golub1973]. Its implicit vector–Jacobian product differentiates the stationarity conditions of the fit at fixed rank. The implementation uses double precision for fitting and includes residual curvature in the derivative. When dominant modes lack resolvable decay, the forward and reverse paths both use the finite record. Diagnostics expose the retained rank and fallback reason. A change in model order can invalidate a local derivative.

# Research impact statement

The project used the software to ask when a short electromagnetic record can support a reliable design gradient. A cavity study compared estimates obtained from 2,459 time steps with a 45,000-step reference. For that cavity at 2,459 steps, extrapolation reduced the relative sensitivity error from 90.75% to 0.02%. A separate double-precision check compared gradients over 99 design cells with a discrete frequency-domain derivative. That check used a stored trajectory for the reverse pass. Tests of the production reconstruction path compare it with full-history automatic differentiation.

A second study examined a weak resonance in a synthetic signal. The script `benchmarks/weak_mode_study.py` varies the noise level and realization, holds the fitted poles and residues identical across two derivative methods, and compares each method with two references. Finite differences test differentiation of the fitted response. An infinite-time analytical series tests recovery of the underlying sensitivity. The distinction matters because noise can distort a fitted resonance even when its derivative is computed accurately. Across 64 paired trials the implicit derivative was closer to the finite difference in all 64 cases, but closer to the noise-free derivative in only 38. At the higher noise level the median relative error against the noise-free derivative was 27.21%. This finding led to a recommendation in the API guide to check physical sensitivity separately from agreement with the local fit.

Two additional comparisons isolate discretization and implementation effects. In a closed rectangular cavity, the fundamental frequencies from Meep and the MLX solver differed by less than $7.3 \times 10^{-7}$ in relative terms across three grid spacings. At the coarsest spacing both differed from the analytical value by about 0.069%. This shared bias illustrates why agreement between solvers alone cannot establish accuracy. In a second closed domain containing a dielectric inclusion, the complex electric field from a direct frequency-domain solve agreed with Ceviche to a relative $L_2$ error below $10^{-13}$. For a uniform permittivity perturbation of the inclusion, a centered difference at step $10^{-5}$ agreed with Ceviche's reverse-mode derivative of the squared probe field magnitude to within $2 \times 10^{-9}$ relative error. These comparisons cover the two closed-domain problems. They leave the absorbing boundaries and the time-domain adjoint to separate tests.

For design studies, the repository supplies a waveguide bend and a binary splitter with a three-mask evaluation. An isolated replay checks transmission, memory accounting, full-solve agreement and exported layout geometry. These examples document use by the project itself. Independent adoption has yet to be established.

# AI usage disclosure

OpenAI Codex (GPT-6) assisted with code review, implementing and running the cross-solver comparisons, regression tests, packaging, documentation and drafting this paper. Other AI coding assistance included solver implementation, numerical revisions and test development. The development workflow also used AI assistance to coordinate tasks and prepare release materials. Checks performed during development include analytical comparisons, finite differences, independent double-precision calculations and CPU and GPU test runs. These are automated checks.

**Draft status.** The author must complete the tool and model inventory and verify the scope of human design decisions, review, editing and validation before submission.

# Acknowledgements

**Draft status.** The author must confirm funding and contributor acknowledgements before submission.

# References
