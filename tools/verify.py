"""Run the installed package on a selected MLX device and optionally save a small report."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
import time

import mlx.core as mx
import pytest

import maxwell_mlx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cpu", "gpu"))
    parser.add_argument("--report", type=Path, help="New JSON file, no logs or user paths")
    args = parser.parse_args()
    if args.report and args.report.exists():
        parser.error("Choose a new report path")
    root = Path(__file__).resolve().parents[1]
    installed = version("maxwell-mlx")
    if maxwell_mlx.__version__ != installed:
        print(f"Warning: imported {maxwell_mlx.__version__}, installed metadata {installed}. "
              "Reinstall before release checks.", file=sys.stderr)
    target = getattr(mx, args.backend)
    if args.backend == "gpu" and not mx.metal.is_available():
        parser.error("Metal is unavailable. Try cpu and report this limitation.")
    mx.set_default_device(target)
    if mx.default_device() != target:
        raise RuntimeError(f"Expected {target}, got {mx.default_device()}")
    info = maxwell_mlx.device_summary()
    # Some MLX versions omit memory fields. Zero is not a measured capacity.
    for key in ("memory_gb", "max_recommended_working_set_gb"):
        if info.get(key) == 0:
            info[key] = None
    print(info, flush=True)
    stats = {}

    class Summary:
        def pytest_terminal_summary(self, terminalreporter):
            for key in ("passed", "failed", "error", "skipped", "xfailed", "xpassed"):
                stats[key] = len(terminalreporter.stats.get(key, []))

    start = time.perf_counter()
    code = pytest.main(["-q", "-p", "no:cacheprovider", str(root / "tests"),
                        str(root / "docs" / "api.md"), "--doctest-glob=api.md"],
                       plugins=[Summary()])
    if args.report:
        try:
            rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                          text=True, stderr=subprocess.DEVNULL).strip() if (root / ".git").exists() else None
        except (OSError, subprocess.CalledProcessError):
            rev = None
        report = dict(checkout=rev, package=maxwell_mlx.__version__,
                      installed_version=installed, environment=info, backend=args.backend, exit_code=int(code),
                      dependencies={p: version(p) for p in ("numpy", "scipy", "pytest", "matplotlib")},
                      seconds=round(time.perf_counter() - start, 2), tests=stats)
        with args.report.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2)
            file.write("\n")
    return int(code)


if __name__ == "__main__":
    sys.exit(main())
