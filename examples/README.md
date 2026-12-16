# Flagship examples

After installing the project with `python3 -m pip install -e ".[dev]"`, run all four examples from the repository root without replacing the archived benchmarks or images.

```bash
python3 benchmarks/check_examples.py
```

The check uses the installed package in isolated Python processes. It recreates the outputs in an empty temporary directory and prints JSON to stdout. To keep the generated files, pass `--out` with a **new** directory. Existing directories are rejected. Running the individual examples directly writes to the checkout.

| Script | Checks |
|---|---|
| `00_wave_scattering_demo.py` | TMz scattering, final PNG and animation frames |
| `01_waveguide_bend_fdtd.py` | 100 design iterations, binary transmission and trajectory storage |
| `02_splitter_pngf_robust.py` | Three etch states, active and retained memory, agreement with FDFD, SVG and GDSII |
| `03_highq_cavity_extrap.py` | Nine MLX cavity windows and the synthetic filter's residual center dip |

These are local reproducibility checks, separate from the fast pytest suite. Transmission checks allow 0.1 percentage point of drift. The filter dip tolerance is 0.05 dB. The splitter comparison checks the archived SVG bytes and all GDS records except timestamps. A deliberate layout change requires an independent review of the new baseline. Run times and speed ratios are recorded without a pass threshold.
