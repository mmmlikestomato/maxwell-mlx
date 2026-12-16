# Devlog 06 — Verify the CPU backend and the projection gradient

2026-12-16 · Baseline `f12534dc5302befce7060464f860f29e299675a3` · Apple M3, macOS arm64, Python 3.13.2, MLX 0.32.5, NumPy 2.5.5.

The original 23 tests passed on Metal. Setting only `MLX_DEFAULT_DEVICE=cpu` still yielded `Device(gpu, 0)` on this machine. Explicitly selecting `mx.cpu` exposed one failure in `test_filter_and_projection_chain_rule`. The workflow now selects and checks the CPU in the same interpreter that calls pytest. These measurements are local runs of the workflow code. No hosted Actions run was started.

| Backend | Original tests | Updated tests |
|---|---:|---:|
| Explicit CPU | 22/23 | 23/23 |
| M3 Metal | 23/23 | 23/23 |

For the seeded 12×12 density at (5, 6), the CPU autodiff derivative was −2.44694233. The old central difference of two float32 objective sums at h=0.001 gave −2.45666504. Independently rebuilding edge padding, the conic kernel, tanh projection and reduction in float64 gave −2.44694465. Halving the reference step from 1e−5 to 5e−6 changed the 144 derivatives by at most 4.27e−9. Maximum absolute differences between MLX and the reference were 6.05e−6 on CPU and 4.15e−6 on GPU. See [measurements](06_data/filters.json) for the three original locations in row/column order, followed by autodiff, original finite difference and float64 reference.

The regression now checks all 144 entries at rtol=1e−4 and atol=2e−5 using an independent NumPy reference. No solver or objective code changed. Reproduce in the installed project environment from the repository root.

```bash
python3 -c 'import mlx.core as mx, pytest; mx.set_default_device(mx.cpu); print(mx.default_device()); raise SystemExit(pytest.main())'
python3 -c 'import mlx.core as mx, pytest; mx.set_default_device(mx.gpu); print(mx.default_device()); raise SystemExit(pytest.main())'
```
