# Flagship examples

After installing the project with `python3 -m pip install -e ".[dev]"`, run the first four examples from the repository root without replacing the archived benchmarks or images.

```bash
python3 benchmarks/check_examples.py
```

The check uses the installed package in isolated Python processes. It recreates the outputs in an empty temporary directory and prints JSON to stdout. To keep the generated files, pass `--out` with a **new** directory. Existing directories are rejected. Running examples 00–03 directly writes to the checkout.

| Script | Checks |
|---|---|
| `00_wave_scattering_demo.py` | TMz scattering, final PNG and animation frames |
| `01_waveguide_bend_fdtd.py` | 100 design iterations, binary transmission and trajectory storage |
| `02_splitter_pngf_robust.py` | Three etch states, active and retained memory, agreement with FDFD, SVG and GDSII |
| `03_highq_cavity_extrap.py` | Nine MLX cavity windows and the synthetic filter's residual center dip |

These are local reproducibility checks, separate from the fast pytest suite. Transmission checks allow 0.1 percentage point of drift. The filter dip tolerance is 0.05 dB. The splitter comparison checks the archived SVG bytes and all GDS records except timestamps. A deliberate layout change requires an independent review of the new baseline. Run times and speed ratios are recorded without a pass threshold.

<a id="wifi"></a>

## 04 · Where should the Wi-Fi router go?

On Apple Silicon macOS with the dev extra installed, run the [apartment example](04_wifi_apartment.py) separately. It creates a new output directory. Choose a fresh name on each run.

```bash
python -I examples/04_wifi_apartment.py --out /tmp/my-wifi-study
open /tmp/my-wifi-study/report.html
```

The self-contained Chinese report switches among six simulated positions and a closed-door comparison, with a broadband pulse animation. The solver uses Metal by default. Use `--cpu` for MLX CPU, `--no-animation` to skip snapshot capture, or `--audit` for three paired CPU/Metal runs, mesh refinement and a longer time window. Use `--render-only --out /tmp/my-wifi-study` to redraw an existing run. This example uses macOS system fonts and Pillow.

[Measurements and model assumptions](../docs/devlog/11_wifi_apartment.md) · [Raw scores and timings](../benchmarks/wifi_apartment.json)

![Two-band simulation of a corner and a central position](../docs/assets/wifi_apartment.png)
