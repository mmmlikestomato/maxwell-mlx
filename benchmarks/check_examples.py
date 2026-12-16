"""Run all four examples against the installed package without touching archived outputs."""

import argparse
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = (
    "00_wave_scattering_demo.py",
    "01_waveguide_bend_fdtd.py",
    "02_splitter_pngf_robust.py",
    "03_highq_cavity_extrap.py",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def gds_records(path):
    """Compare the complete GDS stream except the two generated timestamp pairs."""
    data = path.read_bytes()
    pos = 0
    records = []
    while pos < len(data):
        size, tag = struct.unpack_from(">HH", data, pos)
        require(4 <= size <= len(data) - pos and size % 2 == 0, f"Bad GDS record at {pos}")
        body = data[pos + 4:pos + size]
        if tag in (0x0102, 0x0502):  # BGNLIB and BGNSTR
            require(len(body) == 24, "Bad GDS timestamp length")
            body = b""
        records.append((tag, body))
        pos += size
    require(records and records[-1][0] == 0x0400, "Missing GDS ENDLIB")
    return records


def verify(out):
    def read(name):
        return json.loads((out / "benchmarks" / name).read_text(encoding="utf-8"))

    frames = {}
    assets = out / "docs" / "assets"
    archived = ROOT / "docs" / "assets"
    for filename in (
        "phase1_wave_scattering.gif", "phase1_wave_scattering_final.png",
        "phase2_waveguide_bend_opt.gif", "phase2_waveguide_bend_summary.png",
        "phase3_pngf_splitter_robust.png", "phase4_highq_sensitivity.png",
    ):
        with Image.open(assets / filename) as image, Image.open(archived / filename) as ref:
            require(image.n_frames == ref.n_frames, f"Frame count changed in {filename}")
            for i in range(image.n_frames):
                image.seek(i)
                image.load()
            frames[filename] = image.n_frames

    gds = "phase3_splitter_robust.gds"
    svg = "phase3_splitter_robust.svg"
    require(gds_records(assets / gds) == gds_records(archived / gds), "GDS layout changed")
    require((assets / svg).read_bytes() == (archived / svg).read_bytes(), "SVG layout changed")

    bend = read("phase2_waveguide_bend.json")
    require(bend["n_iters"] == 100 and bend["n_steps"] == 1050, "Bend run length changed")
    require(abs(bend["final_hard_binary_transmission_pct"] - 98.64) <= 0.1, "Bend transmission changed")
    # Four float32 perimeter strips per step and three staggered fields at the final step.
    expected = 4 * (1050 * 4 * 44 + 44**2 + 2 * 44 * 43)
    require(bend["reconstruction_storage_bytes"] == expected, "Bend trajectory storage changed")

    splitter = read("phase3_pngf_splitter.json")
    require(0 <= splitter["final_pngf_vs_fdfd_rel_error"] < 1e-9, "PNGF and full solve disagree")
    active = (1600**2 + 3 * 1600 + 2) * 16 / 2**20
    require(splitter["green_matrix_active_mib"] == round(active, 2), "Wrong active memory")
    require(splitter["green_matrix_retained_mib"] == round(2 * active, 2), "Wrong retained memory")
    for run, target in (("standard_dbs", 15.50), ("robust_minmax_dbs", 87.04)):
        result = splitter[run]
        totals = [result["etch_states"][state]["total_pct"] for state in ("eroded", "nominal", "dilated")]
        require(all(math.isfinite(x) for x in totals), f"Invalid {run} output")
        require(min(totals) == result["worst_case_pct"] and abs(min(totals) - target) <= 0.1, run)
    require(abs(splitter["robust_minmax_dbs"]["worst_case_gain_pp"] - 71.54) <= 0.2, "Gain changed")

    highq = read("phase4_highq_extrap.json")
    rows = highq["part_a_mlx_cavity"]["rows"]
    windows = [0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.6]
    require([r["t_over_tau"] for r in rows] == windows, "Cavity windows changed")
    require(all(0 <= r["err_grad_extrap"] < 0.001 for r in rows), "Cavity FD comparison failed")
    model = highq["part_b_dual_pole_filter"]
    for key, target in (("naive", -3.86), ("extrap", -0.41), ("full", -0.44)):
        require(abs(model[f"center_dip_{key}_db"] - target) <= 0.05, f"Filter dip changed for {key}")
    print(json.dumps({"frames": frames, "bend": bend, "splitter": splitter, "highq": highq}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Keep results in this new directory (must not exist)")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        out = args.out.resolve() if args.out else Path(temp) / "run"
        out.mkdir(parents=True, exist_ok=False)
        for folder in ("examples", "benchmarks", "docs/assets"):
            (out / folder).mkdir(parents=True)
        for name in EXAMPLES:
            script = shutil.copy2(ROOT / "examples" / name, out / "examples" / name)
            print(f"Running {name}", file=sys.stderr, flush=True)
            subprocess.run([sys.executable, "-I", "-B", str(script)], cwd=out, check=True, stdout=sys.stderr)
        verify(out)


if __name__ == "__main__":
    main()
