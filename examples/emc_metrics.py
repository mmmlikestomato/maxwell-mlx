"""Summarize EMC runs and check the predeclared limits."""

import json
import sys
from pathlib import Path

import numpy as np


def summarize(src):
    inv = json.loads((src / "inverse.json").read_text())
    rows = json.loads((src / "shield.json").read_text())
    extra = json.loads((src / "extra.json").read_text())
    noise = np.array([[t[1] for t in r["noise"][1:]] for r in inv])
    fine = np.array([v for p, _, _, v in rows if p == 40]).reshape(3, 2)
    result = {
        "green_error": max(r["green"] for r in inv),
        "td_error": float(np.load(src / "pulse.npz")["err"]),
        "holdout_error": max(r["noise"][0][1][0][0] for r in inv),
        "max_position_cells": max(r["location"] for r in inv),
        "snr_db": [t[0] for t in inv[0]["noise"][1:]],
        "median_errors_complex_magnitude_phase": np.median(noise, axis=(0, 2)).tolist(),
        "improvement_db": (fine[:, 1] - fine[:, 0]).tolist(),
        "extra_center_db": extra[1][-1] - extra[0][-1],
    }
    text = json.dumps(result, indent=2, allow_nan=False)
    (src / "metrics.json").write_text(text + "\n")
    print(text)
    assert result["green_error"] < 0.01 and result["td_error"] < 0.02
    assert result["holdout_error"] < 0.05 and result["max_position_cells"] <= 2
    assert min(result["improvement_db"]) >= 10


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
