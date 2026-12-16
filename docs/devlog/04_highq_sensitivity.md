# Devlog 04 — High-Q sensitivity and differentiable Matrix Pencil extrapolation

2026-12-16 · Original demonstration `445e2dc` · Results rechecked after `0dc318a` on Apple M3.

## 1. What the example measures

[Example 03](../../examples/03_highq_cavity_extrap.py) contains two separate experiments. Part A uses MLX to simulate a two-dimensional cavity. Part B uses analytical damped sinusoids and includes the implicit vector-Jacobian product (VJP) in a synthetic optimization loop. The original demonstration passed 18 tests across Phases 0–4. The subsequent [release review](07_release_review.md) explains the limits of the original claims.

The extrapolator fits damped poles to a late-time window and sums their remaining DFT contributions. Both the forward and reverse paths fall back to the truncated DFT for unresolved decay. Inspect `used_extrapolation`, `fallback_reason` and `retained_rank` before interpreting a fit. A low residual alone cannot establish that all modes were resolved.

## 2. Part A — MLX cavity, loaded Q ≈ 159.9

The example estimates the resonance and decay time from the first 12,000 samples of the baseline trace. It then uses progressively longer windows of the perturbed traces. Each derivative is a central difference of two spectra with a permittivity increment of 0.002. Both direct and completed derivatives use the **same 45,000-step finite-difference reference**. One decay time is about 4,099 steps.

| Window | Steps | Direct spectrum error | Direct sensitivity error | Extrapolated sensitivity error |
|---|---:|---:|---:|---:|
| 0.6τ | 2,459 | 60.25% | 90.75% | 0.02% |
| 1.0τ | 4,099 | 40.46% | 76.85% | 0.02% |
| 3.0τ | 12,296 | 5.46% | 21.14% | 0.02% |
| 6.6τ | 27,050 | 0.15% | 1.06% | 0.02% |

The 0.02% measures agreement between two finite differences. Their shared step can cancel the leading difference bias. At a fixed discrete resonance the [independent audit](07_release_review.md) found a 0.453% difference between the short extrapolated estimate and the directly differentiated infinite-time discrete response. The VJP has a separate gradient check below.

## 3. Part B — Synthetic two-pole filter, Q = 400

A synthetic ring-down drives 45 Adam updates. The loss is the negative sum of log powers at three frequencies. Each final design is evaluated from its infinite-time discrete spectrum, normalized to its peak. The numerical minimizer of the infinite-time loss is near 1.321.

| Method | Window | Samples per update | Final normalized split | Center dip |
|---|---:|---:|---:|---:|
| Short direct DFT | 1.0τ | 2,546 | 2.7564 | −3.86 dB |
| Implicit extrapolation | 1.0τ | 2,546 | 1.3611 | −0.41 dB |
| Long direct DFT | 6.6τ | 16,807 | 1.3776 | −0.44 dB |

The **6.6×** factor is the ratio of long to short sample counts. The analytical model omits FDTD field updates, so this experiment cannot establish an end-to-end FDTD speedup. The extrapolated design retains a −0.41 dB center dip.

## 4. Same-fit gradient comparison

[The regression tests](../../tests/test_extrap.py) set `polish=True` for both modes and verify equality of the fitted poles, residues and spectra. Both use the same cotangent and three seeded directions for a noisy single-channel signal. At central-difference step 1e−5, the mean relative errors on `0dc318a` were **4.005e−6** for implicit differentiation and **4.610e−3** for the frozen approximation, a ratio of about **1,151×**. The earlier implementation's matched-fit ratio was about **2,500×**. This ratio changes with the finite-difference step. It describes local differentiation of a fitted spectrum and cannot guarantee sensitivity accuracy at an unresolved physical port.

[Phase 4 hardening and preflight](08_phase4_hardening.md) · [All nine windows and filter results](../../benchmarks/phase4_highq_extrap.json) · [Generated figure](../assets/phase4_highq_sensitivity.png) · [Mathematical formulation](../design/04_implicit_matrix_pencil_sensitivity.md)
