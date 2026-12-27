"""Assemble a clean CPC Editorial Manager submission bundle under tmp/cpc04/submission/."""

from __future__ import annotations

import hashlib
import shutil
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tmp/cpc04/submission"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    # 1. Manuscript files
    cpc_dir = ROOT / "paper/cpc"
    for name in ("manuscript.pdf", "manuscript.tex", "references.bib", "cover_letter.md"):
        src = cpc_dir / name
        if not src.exists():
            raise FileNotFoundError(f"Missing required manuscript file: {src}")
        shutil.copy2(src, OUT / name)
    shutil.copytree(cpc_dir / "figures", OUT / "figures")

    # 2. Clean CPC Program Library archive (excludes tmp/, .git/, .venv/, dist/, GUI drafts)
    include_paths = [
        "LICENSE",
        "README.md",
        "README_zh.md",
        "CHANGELOG.md",
        "CITATION.cff",
        "pyproject.toml",
        "MANIFEST.in",
        "src",
        "tests",
        "tools/verify.py",
        "benchmarks/cpc_test_run.py",
        "benchmarks/cpc_cross_check.py",
        "benchmarks/cpc_perf.py",
        "benchmarks/cpc_pngf_vs_ceviche.py",
        "benchmarks/cpc_figures.py",
        "benchmarks/solver_comparison.py",
        "benchmarks/comparison",
        "benchmarks/weak_mode_study.py",
        "benchmarks/weak_mode_windows.py",
        "benchmarks/weak_mode_factorial.py",
        "docs/devlog/cpc01.md",
        "docs/devlog/cpc02.md",
        "docs/devlog/cpc03.md",
        "docs/devlog/cpc01_data",
        "docs/devlog/cpc02_data",
        "docs/devlog/14_data",
        "docs/devlog/15_data",
        "docs/devlog/perf15_data/sweep.json",
        "examples/00_wave_scattering_demo.py",
        "examples/01_waveguide_bend_fdtd.py",
        "examples/02_splitter_pngf_robust.py",
        "examples/03_highq_cavity_extrap.py",
    ]
    tar_path = OUT / "maxwell-mlx-cpc-program-library.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel in include_paths:
            p = ROOT / rel
            if not p.exists():
                raise FileNotFoundError(f"Missing archive path: {p}")
            tf.add(
                p,
                arcname=f"maxwell-mlx/{rel}",
                filter=lambda ti: None
                if (
                    "__pycache__" in ti.name
                    or ti.name.endswith(".pyc")
                    or ti.name.endswith(".DS_Store")
                )
                else ti,
            )

    # 3. Checksums
    lines = []
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            lines.append(f"{sha256(f)}  {f.relative_to(OUT)}")
    (OUT / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")

    print(f"Bundle assembled at {OUT}")
    print(f"Program Library archive: {tar_path.stat().st_size / 1024:.1f} KiB")


if __name__ == "__main__":
    main()
