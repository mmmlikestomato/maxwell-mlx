"""Studio v1. Geometry is in grid intervals. Physical lengths are in µm."""

import json
from importlib.resources import files

import numpy as np

from .cad import layers, raster
from .diagnostics import Monitor, ratios, reason, sites, validate_sites


def project():
    return {
        "version": 1,
        "nx": 321,
        "ny": 201,
        "dx": 0.04,
        "courant": 0.95,
        "pml": 16,
        "steps": 800,
        "stride": 5,
        "sx": 63,
        "sy": 100,
        "wavelength": 1.2,
        "pulse": 0,
        "objects": [
            {"kind": "Disk", "x": 145, "y": y, "w": 36, "h": 36, "n": 1.8}
            for y in [45, 100, 155]
        ],
    }


limits = {
    "nx": (40, 1024),
    "ny": (40, 1024),
    "dx": (0.001, 10.0),
    "courant": (0.05, 0.99),
    "pml": (0, 128),
    "steps": (1, 50000),
    "stride": (1, 100),
    "sx": (1, 1023),
    "sy": (1, 1023),
    "wavelength": (0.01, 100.0),
    "pulse": (0, 1),
}
shape_limits = {
    "x": (0, 1023),
    "y": (0, 1023),
    "w": (1, 1024),
    "h": (1, 1024),
    "n": (1.0, 12.0),
}


def check(obj, ranges):
    for k, (lo, hi) in ranges.items():
        v = obj[k]
        if (
            type(v) not in ((int,) if type(lo) is int else (float, int))
            or not lo <= v <= hi
        ):
            raise ValueError(f"{k} outside range")


def validate_structure(d):
    if (
        not isinstance(d, dict)
        or d.get("version") != (2 if "cad" in d else 1)
        or not isinstance(d.get("objects"), list)
    ):
        raise ValueError("Invalid project")
    check(d, limits)
    if "cad" in d:
        list(layers(d["cad"]))
    check(
        {"start": 1.0, "end": 1.4, "count": 5} | d,
        {"start": (0.01, 100.0), "end": (0.01, 100.0), "count": (2, 31)},
    )
    if type(d.get("order", 0)) is not int or not 0 <= d.get("order", 0) <= 15:
        raise ValueError("Mode order must be 0…15")
    if type(d.get("guided", False)) is not bool:
        raise ValueError("Invalid mode selection")
    for o in d["objects"]:
        check(o, shape_limits)
        if o["kind"] not in ("Disk", "Box") or (
            o["kind"] == "Disk" and o["w"] != o["h"]
        ):
            raise ValueError("Invalid geometry")
    sites(d)


def validate(d):
    validate_structure(d)
    p = d["pml"]
    if p == 1 or any(not p < d["s" + a] < d["n" + a] - 1 - p for a in "xy"):
        raise ValueError(
            "Place source inside domain, outside PML. Use 0 or ≥2 PML cells."
        )
    validate_sites(d)
    if "cad" in d:
        material(d)
    if d.get("guided"):
        _, _, a, _ = sites(d)
        if not (p + 1 < d["sx"] < a and d["ny"] - 2 * p >= 7 and p >= 2):
            raise ValueError("Mode needs CPML and source left of A")
    for o in d["objects"]:
        if any(o[a] >= d["n" + a] for a in "xy"):
            raise ValueError("Object center outside grid")
    if (1 + (d["steps"] - 1) // d["stride"]) * d["nx"] * d["ny"] * 4 > 128 * 2**20:
        raise ValueError("Replay exceeds 128 MiB. Increase frame stride.")


def mesh(d):
    x, y = np.ogrid[: d["nx"], : d["ny"]]
    e = np.ones((d["nx"], d["ny"]), np.float32)
    for o in d["objects"]:
        u = abs(2 * (x - o["x"]))
        v = abs(2 * (y - o["y"]))
        mask = (
            u * u + v * v <= o["w"] ** 2
            if o["kind"] == "Disk"
            else (u <= o["w"]) & (v <= o["h"])
        )
        e[mask] = o["n"] ** 2
    region = raster(d, e) if "cad" in d else None
    return e, region


def material(d):
    return mesh(d)[0]


def empty_reference(d):
    return {k: v for k, v in d.items() if k != "cad"} | {"objects": [], "version": 1}


def mode_source(d, eps, waveform):
    from ..core import UnidirectionalModeSource2D, solve_tmz_slab_mode

    p = d["pml"] + 1
    span = slice(p, -p)
    profile = eps[d["sx"], span]
    if d.get("order", 0) >= len(profile):
        raise ValueError("Insufficient transverse nodes for mode")
    if "order" in d:
        from .photonics import mode as guided_mode

        neff, full = guided_mode(eps, d, d["sx"], d["wavelength"], d["order"])
        mode = full[span]
    else:
        neff, mode = solve_tmz_slab_mode(profile, d["dx"], 1 / d["wavelength"])
    if neff**2 <= max(profile[0], profile[-1]):
        raise ValueError("No confined mode at the launch plane")
    return UnidirectionalModeSource2D(
        d["sx"], span, waveform, mode * (0.00055 / abs(mode).max()), neff
    )


def frames(d, monitor=None):
    import mlx.core as mx

    from ..core import ContinuousWave, GaussianPulse, PointSource2D, YeeGrid2D
    from ..fdtd import FDTD2D
    from ..fdtd.tiled import TilePlan

    validate(d)
    mx.set_default_device(mx.gpu)
    g = YeeGrid2D(
        d["nx"],
        d["ny"],
        d["dx"],
        courant=d["courant"],
        npml_x=d["pml"],
        npml_y=d["pml"],
    )
    sim = FDTD2D(g, eps_r=material(d))
    f = 1 / d["wavelength"]
    src = PointSource2D(
        d["sx"], d["sy"], GaussianPulse(f, f * 0.4) if d["pulse"] else ContinuousWave(f)
    )
    steps = d["steps"]
    if d.get("guided"):
        src = mode_source(d, sim.eps_r, src.waveform)
    sources, magnetic = sim._prepare_sources([src], steps, (g.nx, g.ny))
    pt, wave, factor = sources[0]
    tile = TilePlan(sim, (d["sx"], d["sy"]))
    state = tile.initial(1)
    if magnetic:
        (ix, ys), hw, hscale = magnetic[0]
        zero = mx.zeros((1, 1))
    else:
        drive = (wave * factor)[:, None]
    batch = []
    for i in range(0, steps, tile.depth):
        if magnetic:
            # Mirror the Huygens injection in FDTD2D.run around one Metal Yee step.
            fields = []
            for t in range(i, min(i + tile.depth, steps)):
                ez, hx, hy, *memory = state
                hy = hy.at[0, ix, ys].add(hw[t] * hscale)
                ez, hx, hy, *memory = tile._advance_one((ez, hx, hy, *memory), zero)
                ez = ez.at[0, pt[0], pt[1]].add(wave[t] * factor)
                state = (ez, hx, hy, *memory)
                fields.append(ez)
            history = mx.stack(fields)
        else:
            history, *rest = tile._record(state, drive, i)
            state = (history[-1], *rest)
        if monitor is not None:
            mx.eval(*state, history)
            raw = np.asarray(history)
        for j in range(len(history)):
            step = i + j + 1
            if monitor is not None:
                batch.append(monitor.sample(step, raw[j, 0]))
            if step % d["stride"] == 0 or step == steps:
                mx.eval(*state, history)
                field = np.array(history[j, 0])
                if not np.isfinite(field).all():
                    raise ValueError("Nonfinite field")
                if monitor is None:
                    yield step, field
                else:
                    yield step, field, batch
                    batch = []


def compute(d):
    monitor = Monitor(d)
    for _ in frames(d, monitor):
        pass
    return monitor.ph


def worker(d, buf, pipe, wavelengths=()):
    try:
        shared = np.frombuffer(buf, np.float32).reshape(d["nx"], d["ny"])
        monitor = Monitor(d)
        for step, field, rows in frames(d, monitor):
            shared[:] = field
            pipe.send((step, rows))
            if not pipe.recv():
                return
        if not reason(d):
            for wl in wavelengths or [d["wavelength"]]:
                case = d | {"wavelength": wl}
                if reason(case):
                    raise ValueError(reason(case))
                signal = monitor.ph if wl == d["wavelength"] else compute(case)
                ref = compute(empty_reference(case))
                pipe.send(ratios(case, signal, ref))
                if not pipe.recv():
                    return
        pipe.send(None)
    except (BrokenPipeError, EOFError):
        pass
    except Exception as exc:  # noqa: BLE001 - Relay worker failures across the process boundary.
        pipe.send(str(exc))
    finally:
        pipe.close()


TEMPLATES = {
    "weak": "Weak guide  ·  8.16 µm",
    "layered": "Layered  ·  0.56 µm",
    "guide": "Straight waveguide",
    "scatter": "Scattering  ·  wavelength sweep",
    "pec": "PEC cavity  ·  pulse",
}


def fiber_template(name):
    if name not in ("layered", "weak"):
        raise ValueError("Unknown fiber template")
    return template(name)


def template(name):
    """Return an independent copy of a packaged project."""
    if name not in TEMPLATES:
        raise ValueError("Unknown template")
    path = files(__package__).joinpath("templates", name + ".mxsim")
    d = json.loads(path.read_text(encoding="utf-8"))
    validate(d)
    return d
