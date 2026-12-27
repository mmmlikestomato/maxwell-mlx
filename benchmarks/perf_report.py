"""Recompute field and gradient deviations from per-process output arrays."""

import json
import sys
from pathlib import Path

import numpy as np


def report(src):
    rows = {}
    for path in sorted(src.glob("*.json")):
        key = path.stem
        if key.startswith("grad-"):
            ref = key.rsplit("-", 1)[0] + "-0"
        else:
            ref = key.split("-")[0] + "-gpu-base"
        a = np.load(src / (key + ".npz"))
        b = np.load(src / (ref + ".npz"))
        stats = json.loads(path.read_text())
        diff = []
        norm = []
        for name in b.files:
            x = a[name].astype(float)
            y = b[name].astype(float)
            assert x.shape == y.shape
            diff.append(((x - y) ** 2).sum())
            norm.append((y**2).sum())
        stats["relative"] = float(np.sqrt(sum(diff) / sum(norm)))
        stats["per_array"] = np.sqrt(np.array(diff) / np.array(norm)).tolist()
        stats["reference"] = ref
        stats["passed"] = bool(
            stats["relative"] < 1e-4 and max(stats["per_array"]) < 1e-4
        )
        print(
            key,
            round(1000 * stats["median_s"], 3),
            round(stats["mlx_peak_mib"] or 0, 1),
            round(stats["rss_mib_macos"], 1),
            format(stats["relative"], ".4g"),
            format(max(stats["per_array"]), ".4g"),
        )
        rows[key] = stats
    return rows


if __name__ == "__main__":
    data = report(Path(sys.argv[1]))
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
