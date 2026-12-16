# Devlog 09 — Clean installation and example replay

2026-12-16 · Apple M3 · macOS arm64 · Python 3.13.2 · MLX 0.32.5 · NumPy 2.5.5 · SciPy 1.18.1

## Packaging failure and repair

The local tag `v0.1.0` pointed at `f14dbb7` during this audit. **That revision cannot build a wheel.** A clean export failed with `configuration error: project.urls.dependencies must be string`. The TOML table header above the dependency array placed the array under `project.urls` and left `project.dependencies` unset. Tests in an existing environment could miss that defect.

Commit `03c13f9` moved the URL table below the runtime dependencies. The [CI workflow](../../.github/workflows/ci.yml) now installs the project as a distribution, runs `pip check`, checks versions and requires the four runtime dependencies in the installed metadata. The workflow targets CPU. The results here are local runs.

| Local check | Result |
|---|---|
| Clean editable install of the previous development snapshot `631f0e8` | 46 passed on CPU and 46 on Metal |
| Isolated wheel build with the TOML repair on `f14dbb7` | Built version 0.1.0, installed with the dev extra into a new virtual environment, imported from site-packages |
| Distribution metadata and `pip check` | MLX, NumPy, SciPy and Matplotlib present, no broken requirements |
| Wheel with explicit `mx.cpu` | 46 passed in 22.95 s |
| Wheel with explicit `mx.gpu` | 46 passed in 9.66 s |

The wheel used the package sources and TOML of `03c13f9`. The CI edit, example changes and subsequent README edits do not change the solver. No remote CI result or public release is inferred. Before publishing, verify that the intended tag resolves to the tested tree. Do not distribute the archive of `f14dbb7`.

## Four-example replay

[Raw outputs](09_data/examples.json) came from the wheel installation, running the revised [examples](../../examples/README.md) outside the checkout. The [checker](../../benchmarks/check_examples.py) decoded all six raster outputs, including 42 and 22 animation frames. The SVG matched byte for byte. All GDS records matched after excluding library and structure timestamps.

- The binary bend reached 98.64% transmission after 100 iterations. The reconstruction uses 762,080 bytes (744.22 KiB) for all 1,050 steps and the final box fields. Four float32 strips of length 44 consume 704 bytes per step. The three final staggered fields add 22,880 bytes. This count excludes workspace, optional periodic checkpoints and other allocations. The 196.88 MiB full-volume figure is an estimate.
- For the splitter, the worst transmission across the three etch states rose from 15.50% to 87.04%, a gain of 71.54 percentage points. The active matrices occupy 39.14 MiB. Including the reset copy gives 78.27 MiB. The [historical benchmark](../../benchmarks/phase3_pngf_splitter.json) predates the reset-copy accounting change. New output adds explicit fields and keeps legacy keys. The final relative error against a fresh FDFD solve was 1.214e−14. Single-trial speedup was 1,663.9× on this run and 2,040.7× in the archive. Timings vary with machine load.
- The [high-Q benchmark](../../benchmarks/phase4_highq_extrap.json) reproduced byte for byte. All nine extrapolated cavity gradient errors rounded to 0.02%. The synthetic filter retained a −0.41 dB center dip. The earlier [weak-mode limitations](08_phase4_hardening.md) still apply.

The checker in `68fac63` passed a second end-to-end run in a new temporary directory. Three negative controls changed the bend storage by one byte, the robust worst-case transmission to 80.04% and the synthetic dip to −1.41 dB in disposable copies. The checker rejected each altered report.

## Reproduce from a clean checkout

Use a fresh virtual environment on Apple Silicon. The commands build a wheel, install it, select each backend before collecting tests and run examples in a temporary directory. The JSON report stays outside the checkout.

```bash
out=$(mktemp -d)
python3 -m venv "$out/env"
py="$out/env/bin/python"
"$py" -I -m pip wheel --no-deps --wheel-dir "$out" .
wheel=$(find "$out" -maxdepth 1 -name 'maxwell_mlx-*.whl')
"$py" -I -m pip install "${wheel}[dev]"
"$py" -I -m pip check
for backend in cpu gpu; do
  "$py" -I -B - "$backend" <<'PY' || exit 1
import sys
import mlx.core as mx
import pytest
device = {"cpu": mx.cpu, "gpu": mx.gpu}[sys.argv[1]]
mx.set_default_device(device)
assert mx.default_device() == device
print(mx.default_device())
raise SystemExit(pytest.main(["-p", "no:cacheprovider", "-q", "tests"]))
PY
done
"$py" -I -B benchmarks/check_examples.py > "$out/examples.json"
```
