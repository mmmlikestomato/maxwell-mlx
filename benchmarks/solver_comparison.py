"""Cross-check TMz cavity frequencies, fields and sensitivities in isolated environments."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np

RESOLUTIONS = (10, 20, 30)
EPS = 2.25
F11 = np.hypot(1 / 3, 1 / 2) / (2 * np.sqrt(EPS))
SHAPE = (23, 15)
DX = 0.1
FREQ = 0.34
PROBE = (17, 8)
STEPS = (1e-3, 1e-4, 1e-5)


def peak(signal, dt):
    """Hann-windowed peak with three-point interpolation of the log magnitude."""
    signal = np.asarray(signal, float)
    if not np.all(np.isfinite(signal)) or not np.any(signal):
        raise ValueError("Invalid cavity trace")
    n = 2**17
    freq = np.fft.rfftfreq(n, dt)
    spectrum = np.abs(np.fft.rfft(signal * np.hanning(signal.size), n=n))
    band = np.flatnonzero((freq > 0.8 * F11) & (freq < 1.2 * F11))
    i = band[np.argmax(spectrum[band])]
    if i == band[0] or i == band[-1]:
        raise ValueError("Peak at search boundary")
    a, b, c = np.log(spectrum[i - 1 : i + 2])
    return (i + 0.5 * (a - c) / (a - 2 * b + c)) / (n * dt)


def cavity(res, meep):
    """3 by 2 closed cavity. Record a central probe over the same late-time window."""
    dt = 0.5 / res
    start, stop = 60, 180
    count = round(stop / dt)
    if meep:
        import meep as mp

        mp.verbosity(0)
        source = mp.Source(
            mp.GaussianSource(F11, fwidth=0.25), component=mp.Ez, center=mp.Vector3()
        )
        sim = mp.Simulation(
            cell_size=mp.Vector3(3, 2),
            dimensions=2,
            resolution=res,
            Courant=0.5,
            default_material=mp.Medium(epsilon=EPS),
            sources=[source],
        )
        sim.init_sim()
        if not np.isclose(sim.fields.dt, dt):
            raise ValueError("Unexpected Meep time step")
        trace = []
        for _ in range(count):
            sim.fields.step()
            trace.append(sim.get_field_point(mp.Ez, mp.Vector3()).real)
        sim.reset_meep()
    else:
        from maxwell_mlx.core import (
            GaussianPulse,
            PointProbe2D,
            PointSource2D,
            YeeGrid2D,
        )
        from maxwell_mlx.fdtd import FDTD2D

        grid = YeeGrid2D(
            3 * res + 1, 2 * res + 1, 1 / res, courant=np.sqrt(0.5), npml_x=0, npml_y=0
        )
        center = (grid.nx // 2, grid.ny // 2)
        result = FDTD2D(grid, eps_r=EPS).run(
            count,
            sources=[PointSource2D(*center, GaussianPulse(F11, 0.25))],
            probes=[PointProbe2D("center", *center)],
        )
        trace = result.probes["center"]
    return peak(trace[round(start / dt) :], dt)


def field_problem():
    patch = np.zeros(SHAPE)
    patch[9:14, 5:10] = 1
    rhs = np.zeros(SHAPE, complex)
    rhs[4, 6] = 1 / DX**2
    rhs[7, 10] = 0.3j / DX**2
    return patch, rhs


def native_field():
    from maxwell_mlx.pngf import FDFDGrid2D, solve_tmz_fdfd

    patch, rhs = field_problem()
    grid = FDFDGrid2D(*SHAPE, DX, npml_x=0, npml_y=0)

    def field(delta):
        return solve_tmz_fdfd(grid, FREQ, 1 + (1.25 + delta) * patch, rhs)

    def power(delta):
        return abs(field(delta)[PROBE]) ** 2

    return field(0), [(power(h) - power(-h)) / (2 * h) for h in STEPS]


def ceviche_field():
    import autograd.numpy as anp
    from ceviche import fdfd_ez, jacobian
    from ceviche.constants import C_0, MU_0

    # Odd images of the currents enforce Ez=0 at each wall of the periodic cell.
    # Permittivity is even, including its perturbation in all four copies.
    def extend(a, sign):
        for axis in (0, 1):
            wall = np.zeros_like(np.take(a, [0], axis=axis))
            a = np.concatenate([wall, a, wall, sign * np.flip(a, axis)], axis=axis)
        return a

    patch, rhs = field_problem()
    mask = extend(patch, 1)
    omega = 2 * np.pi * FREQ * C_0
    current = extend(rhs, -1) / (1j * omega * MU_0)
    solver = fdfd_ez(omega, DX, 1 + 1.25 * mask, [0, 0])

    def power(delta):
        solver.eps_r = 1 + (1.25 + delta[0]) * mask
        ez = solver.solve(current)[2]
        return anp.abs(ez[PROBE[0] + 1, PROBE[1] + 1]) ** 2

    ez = solver.solve(current)[2][1 : SHAPE[0] + 1, 1 : SHAPE[1] + 1]
    derivative = jacobian(power, mode="reverse")(np.zeros(1)).item()
    return ez, derivative


def compare(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    native, meep, ceviche = map(read, ("native", "meep", "ceviche"))
    for entry in (native, meep):
        if entry["resolutions"] != list(RESOLUTIONS):
            raise ValueError("Unexpected cavity resolutions")
    if native["steps"] != list(STEPS) or len(native["fd"]) != len(STEPS):
        raise ValueError("Unexpected difference steps")
    f, ref = [np.asarray(d["frequency"]) for d in (native, meep)]
    if f.shape != ref.shape or f.shape != (len(RESOLUTIONS),):
        raise ValueError("Incomplete frequency sweep")

    def field(d):
        return np.asarray(d["real"]) + 1j * np.asarray(d["imag"])

    if field(native).shape != SHAPE or field(ceviche).shape != SHAPE:
        raise ValueError("Unexpected field shape")
    err = np.linalg.norm(field(native) - field(ceviche)) / np.linalg.norm(field(ceviche))
    grad = np.abs(np.array(native["fd"]) / ceviche["adjoint"] - 1)
    if not np.all(np.isfinite([*f, *ref, *grad, err])):
        raise ValueError("Nonfinite comparison")
    return dict(
        exact=F11,
        native_errors=abs(f / F11 - 1).tolist(),
        meep_errors=abs(ref / F11 - 1).tolist(),
        pair_errors=abs(f / ref - 1).tolist(),
        field_relative_l2=err,
        derivative_errors=grad.tolist(),
    )


def validate(result):
    if not (
        max(result["native_errors"] + result["meep_errors"] + result["pair_errors"]) < 0.005
        and result["field_relative_l2"] < 1e-9
        and len(result["derivative_errors"]) == len(STEPS)
        and max(result["derivative_errors"][-2:]) < 1e-5
    ):
        raise ValueError("Comparison outside tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["native", "meep", "ceviche", "compare"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    data = dict(python=platform.python_version(), numpy=np.__version__)
    if args.mode == "compare":
        result = compare(args.folder)
        print(json.dumps(result, indent=2, allow_nan=False))
        validate(result)
        return
    if args.mode == "native":
        import mlx.core as mx

        mx.set_default_device(mx.gpu)
        data.update(
            package=version("maxwell-mlx"),
            mlx=version("mlx"),
            device=str(mx.default_device()),
            scipy=version("scipy"),
        )
    if args.mode == "meep":
        import meep as mp

        data.update(meep=mp.__version__)
    if args.mode in ("native", "meep"):
        data.update(
            resolutions=RESOLUTIONS, frequency=[cavity(r, args.mode == "meep") for r in RESOLUTIONS]
        )
    if args.mode == "native":
        ez, fd = native_field()
        data.update(steps=STEPS, fd=fd)
    if args.mode == "ceviche":
        ez, derivative = ceviche_field()
        data.update(
            ceviche=version("ceviche"),
            autograd=version("autograd"),
            scipy=version("scipy"),
            adjoint=derivative,
        )
    if args.mode != "meep":
        data.update(real=ez.real.tolist(), imag=ez.imag.tolist())
    with (args.folder / (args.mode + ".json")).open("x") as out:
        out.write(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
