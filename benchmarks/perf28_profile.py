"""Combine isolated candidate samples into a local RSS and latency profile."""

import json
import sys
from pathlib import Path

import numpy as np


def score(samples, large):
    wall, wait = np.array(samples).T
    if large:
        return 0.8 * np.median(wall) + 0.2 * np.median(wait)
    return 0.25 * np.median(wall) + 0.75 * np.percentile(wall, 99)


def build(root):
    table = {}
    profile = {"choices": table}
    for path in sorted(root.glob("*.json")):
        d = json.loads(path.read_text())
        if profile.setdefault("runtime", d["runtime"]) != d["runtime"]:
            raise ValueError("Mixed calibration environments")
        worst = max(
            score(rows, path.name.startswith(("mzi-", "large-")))
            for rows in d["loads"].values()
        )
        table.setdefault(d["key"], {})[d["engine"]] = {
            "score_ms": float(worst),
            "rss_mib": d["rss"],
        }
    for key, candidates in table.items():
        print(
            key,
            [
                (k, round(v["score_ms"], 3), round(1.05 * v["rss_mib"], 2))
                for k, v in sorted(candidates.items(), key=lambda x: x[1]["score_ms"])
            ],
        )
    return profile


if __name__ == "__main__":
    root = Path(sys.argv[1])
    (root / "profile.json").write_text(
        json.dumps(build(root / "cal"), indent=2, allow_nan=False)
    )
