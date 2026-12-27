"""Capture optimization arrays in an isolated directory without altering historical assets."""

import runpy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def capture(out):
    out.mkdir(parents=True)
    (out / "docs/assets").mkdir(parents=True)
    (out / "benchmarks").mkdir()
    main = runpy.run_path(str(next((ROOT / "examples").glob("01_*.py"))))["main"]
    scope = main.__globals__
    scope["ROOT"] = out
    frames = []
    original = scope["render_opt_frame"]

    def record(eps, ez, dx, xs, ys, pad, step, trans, *args):
        frames.append((eps.copy(), ez.copy(), step, trans))
        return original(eps, ez, dx, xs, ys, pad, step, trans, *args)

    scope["render_opt_frame"] = record
    main()
    eps, ez, steps, trans = zip(*frames)
    np.savez_compressed(out / "bend.npz", eps=eps, ez=ez, steps=steps, trans=trans)
    main = runpy.run_path(str(next((ROOT / "examples").glob("02_*.py"))))["main"]
    scope = main.__globals__
    scope["ROOT"] = out
    dbs = scope["run_pngf_dbs"]

    def search(*args, **kw):
        result = dbs(*args, **kw)
        if kw.get("robust_bias_cells"):
            np.savez_compressed(
                out / "split.npz",
                tiles=result.history_tiles,
                score=result.history_scores,
                evals=result.history_evals,
            )
        return result

    scope["run_pngf_dbs"] = search
    main()


if __name__ == "__main__":
    capture(Path(sys.argv[1]))
