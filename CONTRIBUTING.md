# Contributing to `maxwell-mlx`

Thank you for your interest in contributing to `maxwell-mlx`! We welcome bug reports, numerical verification checks, documentation improvements, and pull requests.

## Support and decisions

Use [GitHub Issues](https://github.com/mmmlikestomato/maxwell-mlx/issues/new/choose) for support, feature proposals and reproducible failures. See the [feedback format](docs/feedback.md) for successful trials and research use. Questions can also be opened as plain issues. Reports are public. Do not share confidential designs, credentials or sensitive personal data.

The maintainer triages reports, reviews changes and decides releases. Support is best effort. For substantial proposals, discuss the need, alternatives and numerical acceptance criteria first. Fork the repository, use a topic branch and open a pull request against main. Include a focused regression test, documentation and any known limitations. The maintainer can help verify a backend you cannot access.

## Development Setup

```bash
git clone https://github.com/mmmlikestomato/maxwell-mlx.git
cd maxwell-mlx
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Running the Verification Suite

Run the CPU checks and repeat on Metal when available. Specify which checks were run, skipped or blocked. CI exercises the CPU path. Use a fresh report filename each time.

```bash
python -I tools/verify.py cpu --report /tmp/maxwell-pr-cpu.json
python -I tools/verify.py gpu --report /tmp/maxwell-pr-gpu.json
```

## Engineering & Scientific Standards

1. **Numerical verification first**: Any solver or derivative change must include quantitative regression tests (e.g., analytical cavity modes, CPML reflection bounds, central finite-difference or double-precision reference checks).
2. **Honest metric reporting**: Distinguish single-trial speedups from end-to-end wall times, synthetic demonstrations from full-wave loops, and active working-set memory from total retained buffers.
3. **Lightweight dependencies**: Keep core runtime dependencies minimal (`mlx`, `numpy`, `scipy`, `matplotlib`) so the package remains fast to install and easy to run on 16 GB Apple Silicon laptops.

## Code of Conduct

Be respectful, constructive, and scientifically rigorous in all discussions and reviews.

## Maintainer records

Record the result, reference, decision and follow-up using the [feedback format](docs/feedback.md). The [JOSS preparation checklist](docs/joss/README.md) tracks release checks, research evidence and outstanding author review.
