# Executable API guide

Install the [development extra](../README.md) on an Apple Silicon Mac. Run `python tools/verify.py cpu` or `python tools/verify.py gpu` at the repository root to exercise the examples below as one Python session. Lines beginning with `>>>` are input. An assertion with no output passes. Inspect full keyword arguments using Python's `help()` on each class or function.

## 1. Measure a pulse

The array axes are (x, y). The solver uses normalized units with the vacuum wave speed equal to one. For one length unit of 1 µm, the frequency of a 1.55 µm vacuum wavelength is 1/1.55 cycles per simulation time unit. Use `UnitScale` for SI conversion. The Yee grid sets the time step using the Courant factor. Leave enough cells between the design and the absorbing layers.

```pycon
>>> import numpy as np
>>> from maxwell_mlx.core import YeeGrid2D, GaussianPulse, PointSource2D, PointProbe2D
>>> from maxwell_mlx.fdtd import FDTD2D
>>> grid = YeeGrid2D(nx=64, ny=64, dx=0.05, courant=0.95, npml_x=12, npml_y=12)
>>> src = PointSource2D(18, 32, GaussianPulse(f0=0.8, fwidth=0.5))
>>> probe = PointProbe2D("out", 46, 32)
>>> run = FDTD2D(grid, polarization="TMz").run(220, sources=[src], probes=[probe])
>>> run.probes["out"].shape
(220,)
>>> assert np.isfinite(run.probes["out"]).all() and np.any(run.probes["out"])

```

`FDTD2D` accepts scalar or full-grid relative permittivity, conductivity and permeability. It supports TMz and TEz. A point or line source defaults to physical current injection. Choose `source_mode="additive"` explicitly to reproduce legacy drives. Each probe needs a distinct name. Use `LineDFTMonitor2D` for line spectra, returned in `run.dft`. See [scattering](../examples/00_wave_scattering_demo.py).

## 2. Differentiate a mode overlap

Use a lossless design box inside the CPML boundary for the TMz reverse adjoint. The two slices select the design pixels. The mode weights below illustrate a line projection. Supply incident reference powers via `norm_powers` for calibrated transmission.

```pycon
>>> from maxwell_mlx.fdtd import ModeOverlapObjective, ReverseAdjointFDTD2D
>>> box = (slice(24, 40), slice(24, 40))
>>> target = ModeOverlapObjective(46, slice(26, 38), np.array([0.8]), np.ones(12))
>>> adj = ReverseAdjointFDTD2D(grid, box, [src], target)
>>> result = adj.value_and_grad(np.ones((64, 64)), n_steps=220)
>>> result.grad_eps_design.shape
(16, 16)
>>> assert result.objective > 0 and np.isfinite(result.grad_eps_design).all()

```

The gradient is with respect to the box permittivity. For a density parameterization, propagate it through `maxwell_mlx.opt.density_to_eps`, including any smoothing kernel and projection. `boundary_bytes` counts perimeter histories and final fields. It excludes optional checkpoints and other runtime allocations. The unidirectional source interface must remain outside the box. See the [bend optimization](../examples/01_waveguide_bend_fdtd.py).

## 3. Evaluate one frequency-domain design change

Use a complex grid source and flattened monitor columns. Each output is a linear projection using the monitor transpose. Indices into the design refer to individual local cells. Supply distinct indices and changes in relative permittivity.

```pycon
>>> from maxwell_mlx.pngf import FDFDGrid2D, DesignTileMap, PNGFEngine2D
>>> fg = FDFDGrid2D(nx=48, ny=40, dx=0.05, npml_x=10, npml_y=10)
>>> tiles = DesignTileMap.from_region(fg, slice(18, 30), slice(14, 26), tile_size=2)
>>> eps = np.ones((48, 40))
>>> current = np.zeros_like(eps, dtype=complex)
>>> current[12, 18:22] = 1
>>> monitor = np.zeros_like(current)
>>> monitor[35, 18:22] = 1
>>> engine = PNGFEngine2D(fg, 1/1.55, eps, tiles, current, monitor.reshape(-1, 1))
>>> old = engine.F.copy()
>>> idx, delta = np.array([17]), np.array([5.5])
>>> trial = engine.eval_update(idx, delta)
>>> np.testing.assert_array_equal(engine.F, old)
>>> np.testing.assert_allclose(engine.commit_update(idx, delta), trial)
>>> engine.output_gradients().shape
(1, 1, 144)
>>> engine.reset()

```

The derivative axes are outputs, incident sources and design cells. A reset requires the default background copy. For a complete design use `run_pngf_dbs(engine, score, eps_clad=..., eps_core=...)`. The callback maps the complex output matrix to a real score to maximize. With a positive `robust_bias_cells`, the default combines 85% of the worst score and 15% of the mean score across three masks. Leave `fom_upper_bound=None` unless the upper bound holds for every candidate. Inspect `best_tiles` and `best_score`. The [splitter](../examples/02_splitter_pngf_robust.py) also shows how to export a binary mask to SVG or GDSII using `maxwell_mlx.viz`. Specify the GDSII grid spacing in micrometres.

## 4. Differentiate the spectrum of a decaying signal

Supply real time samples of shape (time,) or (time, channels), positive sampling interval and a vector of frequencies in cycles per unit time. Use the same fit options for the forward spectrum and its vector–Jacobian product (VJP).

```pycon
>>> from maxwell_mlx.extrap import extrapolate_dft, extrapolate_dft_vjp
>>> t = np.arange(400) * 0.05
>>> trace = np.exp(-0.02*t) * np.cos(2*np.pi*0.65*t)
>>> f = np.array([0.65])
>>> fit = extrapolate_dft(trace, 0.05, f, max_poles=2)
>>> fit.dft_completed.shape
(1, 1)
>>> assert fit.used_extrapolation and fit.retained_rank == 2
>>> info, grad = extrapolate_dft_vjp(trace, 0.05, f, 2*fit.dft_completed, max_poles=2)
>>> assert grad.shape == trace.shape and np.isfinite(grad).all()
>>> dc = extrapolate_dft(np.ones(400), 0.05, np.array([0.0]))
>>> assert not dc.used_extrapolation and dc.fallback_reason
>>> np.testing.assert_array_equal(dc.dft_completed, dc.dft_direct)

```

The cotangent above corresponds to the sum of squared spectral magnitudes. The gradient is with respect to the input samples. For identical forward fits in a comparison of `implicit` and `frozen`, set `polish=True` explicitly. Inspect the rank, stationarity, conditioning and fallback status. Repeat with another window and compare to an independent reference. Even stable rank can conceal a weak mode with a large sensitivity error. See the [paired experiment](research.md).
