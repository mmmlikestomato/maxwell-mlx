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

<a id="radar"></a>

## 05 · How does radar find an object?

Download [the offline lab](../docs/radar-demo.html) and open it locally. The Chinese interface replays 20 precomputed scenes. Select 双目标, keep the 0.48 m range difference and alternate between 短 and 长 to see two envelope peaks merge. The field movie and receiver time cursor share the same simulation clock.

Run from the checkout with the development dependencies installed. Choose a new output directory. The script creates `report.html` and `measurements.json`.

```bash
python -I examples/05_radar_echo.py --backend numpy --out /tmp/my-radar
open /tmp/my-radar/report.html
```

The default uses the project's MLX FDTD2D solver. Select `--backend cpu` for MLX CPU or `--backend numpy` for the double precision reference if importing MLX requires a Metal device. Both paths use the same TMz step and CPML profiles. The checked-in demo and [peak data](../benchmarks/radar_echo.json) use NumPy.

[Experiment notes](../docs/devlog/12_radar_echo.md) · [Simulation](05_radar_echo.py) · [Page template](radar.html) · [Tests](../tests/test_radar_echo.py)

<a id="phased-array"></a>

## 06 · Phased-array radar scan

This 2D TMz simulation sweeps a 16-element array across 19 beam directions and forms a range–bearing map by receive delay-and-sum and pulse matched filtering. It writes the receiver traces, beamformed map, detections, and a broadside field movie. No interactive page is generated.

Run the full CPU reference in a fresh directory. Each run stores its broadside frames beside the JSON. Use a separate directory for each backend.

```bash
python -I examples/06_phased_array_radar.py --backend numpy --out /tmp/my-array/scan.json
```

On a Mac where MLX can access Metal, use `--backend mlx`. Use `--backend cpu` to ask MLX for its CPU device. Both MLX options use the existing `FDTD2D` solver. On an Apple M3 the archived NumPy and Metal runs took 294.5 s and 46.9 s respectively. Both found the same three peaks. These are single runs with different arithmetic precision.

To check both archived scans without rerunning FDTD, run `python -I -m pytest tests/test_phased_array_radar.py`. To redraw the archived plots, run `python -I tools/plot_phased_array_radar.py`. The Chinese labels use Hiragino Sans GB on macOS.

To plot your own run, pass the matching JSON and field frames.

```bash
python -I tools/plot_phased_array_radar.py \
  --data /tmp/my-array/scan.json \
  --frames /tmp/my-array/phased_array_field_frames.npz \
  --png /tmp/phased-array-radar.png \
  --gif /tmp/phased-array-radar.gif
```

[Static figure](../docs/assets/phased_array_radar.png) · [Scan animation](../docs/assets/phased_array_radar_scan.gif) · [NumPy scan](../benchmarks/phased_array_radar.json) · [Metal scan](../benchmarks/phased_array_radar_metal.json) · [Experiment notes](../docs/devlog/13_phased_array_radar.md) · [Simulation](06_phased_array_radar.py) · [Plotting tool](../tools/plot_phased_array_radar.py) · [Regression tests](../tests/test_phased_array_radar.py)

### Unified forward simulations / 统一前向仿真

Examples 00–06 now use Simulation for forward fields. Run
`python -I benchmarks/check_migration.py --out new-run` from the repository root
with a fresh output path. Load a saved case with
`maxwell_mlx.io.load("new-run/cylinder")` after importing maxwell_mlx.io.

示例 00–06 已接入统一前向接口。上述命令在新目录保存真空、介质圆柱、雷达空场与金属板四份结果。详见[复验记录](../docs/devlog/19_migration.md)。

<a id="antenna"></a>

## Eight-element transmit array

Run from the development checkout with the dev dependencies installed. Each output path must be new.

```bash
work=$(mktemp -d)
export MPLBACKEND=Agg
python -I examples/antenna.py "$work/run"
python -I examples/antenna.py "$work/redrawn" --replay "$work/run"
python -I -m pytest tests/test_antenna.py
```

The first command solves eight element responses together on each of two grids with SciPy CPU. The second reads the saved fine-grid fields and redraws the PNG and GIF. The scan varies the drive phases at 2.45 GHz in steady state. Each element is an ideal z-directed line current above an infinite PEC. Angles increase from +x toward +y. The far-field power is normalized separately for each steering angle. The model provides no feed impedance, S11 or 3D gain.

[Animation](../docs/devlog/24_data/scan.gif) · [Pattern samples](../docs/devlog/24_data/patterns.csv) · [Validation](../docs/devlog/24_antenna.md)
