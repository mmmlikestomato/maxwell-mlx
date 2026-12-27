"""Audit the local release pair without installing or publishing either artifact."""

import json
import sys
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path

TEMPLATES = {"weak", "layered", "guide", "scatter", "pec"}


def audit(folder):
    (wheel,) = folder.glob("maxwell_mlx-*.whl")
    (archive,) = folder.glob("maxwell_mlx-*.tar.gz")
    with zipfile.ZipFile(wheel) as z, tarfile.open(archive) as tar:
        zfiles = set(z.namelist())
        prefix = archive.name.removesuffix(".tar.gz") + "/"
        files = {n.removeprefix(prefix) for n in tar.getnames()}
        blocked = {
            "AGENTS.md",
            "tmp",
            ".git",
            ".venv",
            "__pycache__",
            "_metal_profile.json",
        }
        for n in zfiles | files:
            if blocked.intersection(Path(n).parts) or n.endswith((".dylib", ".pyc")):
                raise ValueError(f"Local file in release: {n}")
        for f in (
            "docs/studio.md",
            "docs/studio_zh.md",
            "README_zh.md",
            "docs/devlog/22_data/binary.npy",
            "docs/devlog/23_data/inputs.npz",
            "benchmarks/check_recovery.py",
            "tools/verify.py",
        ):
            if f not in files:
                raise ValueError(f"Missing source file {f}")
        for key in TEMPLATES:
            f = f"maxwell_mlx/studio/templates/{key}.mxsim"
            if z.read(f) != tar.extractfile(prefix + "src/" + f).read():
                raise ValueError(key)
        (meta,) = [n for n in zfiles if n.endswith(".dist-info/METADATA")]
        data = BytesParser().parsebytes(z.read(meta))
        version = data["Version"]
        if "studio" not in data.get_all("Provides-Extra", []) or version not in prefix:
            raise ValueError("Incorrect version or extras")
        if (
            "maxwell-studio ="
            not in z.read(meta.replace("METADATA", "entry_points.txt")).decode()
        ):
            raise ValueError("Missing Studio launcher")
        return {
            "version": version,
            "templates": sorted(TEMPLATES),
            "wheel_bytes": wheel.stat().st_size,
            "source_bytes": archive.stat().st_size,
            "wheel_files": len(zfiles),
            "source_entries": len(files),
        }


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
