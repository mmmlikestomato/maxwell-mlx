"""Paired noise, fit-window and rank sweep. Run with python -I."""

import json
import runpy
import sys
from pathlib import Path

import numpy as np

study = runpy.run_path(str(Path(__file__).with_name("weak_mode_study.py")))
NOISE = (0.0, 1e-5, 1e-4, 3e-4)
START = (0.0, 0.35, 0.65)
TOL = (1e-5, 1e-3)


def summarize(rows):
    ok = [r for r in rows if "error" not in r]
    valid = [r for r in ok if set(r["ranks"]) == {4} and not any(r["fallback"])]
    stats = dict(
        total=len(rows),
        failed=len(rows) - len(ok),
        valid=len(valid),
        fallback=sum(any(r["fallback"]) for r in ok),
        rank_changed=sum(len(set(r["ranks"])) > 1 for r in ok),
        rank_below_four=sum(min(r["ranks"]) < 4 for r in ok),
    )
    for mode in study["MODES"]:
        stats[mode] = dict(
            local=np.median([r[mode]["local"] for r in valid], axis=0).tolist() if valid else None,
            physical=float(np.median([r[mode]["physical"] for r in valid])) if valid else None,
            below_2pct=sum(r[mode]["physical"] < 0.02 for r in valid),
        )
    return stats


def sweep():
    for tol in TOL:
        for noise in NOISE:
            for start in START:
                rows = []
                for seed in range(study["NSEEDS"]):
                    try:
                        row = study["trial"](seed, noise, start=start, tol=tol, diagnostics=True)
                        json.dumps(row, allow_nan=False)
                    except (
                        ArithmeticError,
                        np.linalg.LinAlgError,
                        ValueError,
                        RuntimeError,
                    ) as exc:
                        row = dict(seed=seed, error=f"{type(exc).__name__}: {exc}")
                    rows.append(row)
                stats = summarize(rows)
                print(
                    tol,
                    noise,
                    start,
                    stats["valid"],
                    stats["rank_below_four"],
                    stats["rank_changed"],
                    stats["fallback"],
                    stats["failed"],
                    stats["implicit"],
                    file=sys.stderr,
                    flush=True,
                )
                yield dict(tol=tol, noise=noise, start=start, stats=stats, trials=rows)


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                package=study["maxwell_mlx"].__version__,
                numpy=np.__version__,
                steps=study["STEPS"],
                groups=list(sweep()),
            ),
            allow_nan=False,
        )
    )
