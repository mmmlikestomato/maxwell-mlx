"""Paired start/length experiment with a preselected two-window stability check."""

import json
import runpy
import sys
from pathlib import Path

import numpy as np

trial = runpy.run_path(str(Path(__file__).with_name("weak_mode_study.py")))["trial"]
STARTS = (0, 140, 260)
LENGTHS = (140, 260, 400)


def stable(short, long):
    if any(r["rank"] != 4 or r["fallback"] for r in (short, long)):
        return False
    return abs(short["gradient"] - long["gradient"]) <= 0.02 * abs(long["gradient"])


def measure(seed, noise, start, length):
    n = start + length
    row = trial(seed, noise, start=start / n, samples=n, diagnostics=True)
    return dict(
        rank=row["ranks"][0],
        fallback=row["fallback"][0],
        rank_switch=len(set(row["ranks"])) > 1,
        gradient=row["implicit"]["derivative"],
        local=row["implicit"]["local"],
        physical=row["implicit"]["physical"],
        reference=row["exact"],
    )


def sweep():
    for noise in (1e-5, 1e-4):
        for start in STARTS:
            rows = []
            for seed in range(32, 96):
                fits = [measure(seed, noise, start, length) for length in LENGTHS]
                rows.append(dict(seed=seed, fits=fits, accepted=stable(*fits[1:])))
            errors = np.array([[r["physical"] for r in row["fits"]] for row in rows])
            accepted = np.array([row["accepted"] for row in rows])
            good = errors[:, -1] < 0.02
            group = dict(
                noise=noise,
                start=start,
                median=np.median(errors, axis=0).tolist(),
                accepted=int(accepted.sum()),
                good=int(good.sum()),
                good_accepted=int((accepted & good).sum()),
                rows=rows,
            )
            print({k: v for k, v in group.items() if k != "rows"}, file=sys.stderr, flush=True)
            yield group


if __name__ == "__main__":
    print(json.dumps(dict(lengths=LENGTHS, groups=list(sweep())), allow_nan=False))
