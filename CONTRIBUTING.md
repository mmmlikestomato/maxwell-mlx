# Contributing to `maxwell-mlx`

Thank you for your interest in contributing to `maxwell-mlx`! We welcome bug reports, numerical verification checks, documentation improvements, and pull requests.

## Reporting Issues & Asking Questions

- Open a GitHub Issue with a minimal reproducible script, your macOS / Python / MLX versions (`python -c "import maxwell_mlx; print(maxwell_mlx.device_summary())"`), and expected vs. observed numerical behavior.
- For physics or gradient discrepancies, please include grid spacing, Courant number, boundary conditions, and precision (`float32` vs. `float64`).

## Development Setup

```bash
git clone https://github.com/<your-github-username>/maxwell-mlx.git
cd maxwell-mlx
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Running the Verification Suite

All pull requests should pass the full regression suite on **both** the explicit CPU backend and Apple Silicon Metal GPU:

```bash
# Explicit CPU backend (matches GitHub Actions macos-15 CI)
python3 -c 'import mlx.core as mx, pytest; mx.set_default_device(mx.cpu); raise SystemExit(pytest.main(["-v"]))'

# Apple Silicon Metal GPU backend
python3 -c 'import mlx.core as mx, pytest; mx.set_default_device(mx.gpu); raise SystemExit(pytest.main(["-v"]))'
```

## Engineering & Scientific Standards

1. **Numerical verification first**: Any solver or derivative change must include quantitative regression tests (e.g., analytical cavity modes, CPML reflection bounds, central finite-difference or double-precision reference checks).
2. **Honest metric reporting**: Distinguish single-trial speedups from end-to-end wall times, synthetic demonstrations from full-wave loops, and active working-set memory from total retained buffers.
3. **Lightweight dependencies**: Keep core runtime dependencies minimal (`mlx`, `numpy`, `scipy`) so the package remains fast to install and easy to run on 16 GB Apple Silicon laptops.

## Code of Conduct

Be respectful, constructive, and scientifically rigorous in all discussions and reviews.
