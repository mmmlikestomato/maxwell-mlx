"""Normalized micrometre TMz 1x4 demultiplexer."""

import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from scipy.ndimage import gaussian_filter

from maxwell_mlx.core import (
    GaussianPulse,
    LineDFTMonitor2D,
    UnidirectionalModeSource2D,
    YeeGrid2D,
    solve_tmz_slab_mode,
)
from maxwell_mlx.fdtd import FDTD2D, ModeOverlapObjective, ReverseAdjointFDTD2D

L = np.array([1.45, 1.50, 1.55, 1.60])
O = Path("tmp/demux22")


def note(stage, msg):
    print(stage, msg, flush=True)
    with (O / "progress.md").open("a") as f:
        print(stage, msg, file=f)


def mode(d, w):
    y = (np.arange(round(2.4 / d)) + 0.5) * d - 1.2
    eps = 1 + 7 * (abs(y) < 0.12)
    return solve_tmz_slab_mode(eps, dx=d, freq=1 / w)


def e1():
    rows = []
    for w in L:
        d = 0.04
        n, u = mode(d, w)
        k = 2 * np.pi / w
        beta = 2 * np.arcsin(n * k * d / 2) / d
        for j in range(4):
            v = np.zeros(384)
            y = 192 + [-54, -18, 18, 54][j]
            v[y - 30 : y + 30] = u
            power = np.sin(beta * d) / (2 * k)
            z = np.exp(1j * beta * d * np.arange(100))[:, None] * v / np.sqrt(power)
            flux = np.imag((z[:-1].conj() * z[1:]).sum(axis=1)) / (2 * k)
            rows.append([w, j + 1, n, np.linalg.norm(u), abs(flux - 1).max()])
    np.savetxt(
        O / "modes.csv", rows, delimiter=",", header="um,port,n_eff,norm,max_flux_error"
    )
    assert max(r[-1] for r in rows) < 0.02
    note(
        "E01",
        f"解析离散直波导参考完成，4 波长 × 4 位置，宽 0.24 µm，基模 L2 归一，单位离散通量最大偏差 {max(r[-1] for r in rows):.2e}。modes.csv。此项为单模相移检查，有限域参考另测。",
    )


def setup(s=1, rho=None, straight=False, w=1.525, band=0.22):
    d = 0.04 / s
    g = YeeGrid2D(512 * s, 384 * s, d, npml_x=24 * s, npml_y=24 * s)
    x, y = 256 * s, 192 * s
    ds = (slice(x - 75 * s, x + 75 * s), slice(y - 75 * s, y + 75 * s))
    eps = np.ones((g.nx, g.ny))
    eps[: x - 75 * s, y - 3 * s : y + 3 * s] = 8
    ports = y + np.array([-54, -18, 18, 54]) * s
    for j in ports:
        eps[x + 75 * s :, j - 3 * s : j + 3 * s] = 8
    eps[ds] = 1 + 7 * (0.5 if rho is None else rho)
    if straight:
        eps.fill(1)
        eps[:, y - 3 * s : y + 3 * s] = 8
    n, u = mode(d, w)
    src = [
        UnidirectionalModeSource2D(
            143 * s,
            slice(y - 30 * s, y + 30 * s),
            GaussianPulse(1 / w, band, cutoff_sigmas=3),
            u,
            n,
        )
    ]
    return g, eps, ds, src, ports


def forward(
    s=1,
    rho=None,
    straight=False,
    backend="gpu",
    steps=None,
    snap=None,
    waves=L,
    w=1.525,
    band=0.22,
    compiled=True,
):
    mx.set_default_device(getattr(mx, backend))
    g, eps, _ds, src, _ports = setup(s, rho, straight, w, band)
    monitors = [
        LineDFTMonitor2D(key, i * s, slice(100 * s, 284 * s), 1 / waves)
        for key, i in [("in", 167), ("out", 345)]
    ]
    return FDTD2D(g, eps_r=eps, compiled=compiled).run(
        steps or 2000 * s, src, dft_monitors=monitors, snapshot_every=snap
    )


def project(r, s=1, waves=L):
    out = []
    for i, w in enumerate(waves):
        _n, u = mode(0.04 / s, w)

        def a(key, j, u=u, i=i):
            y = (92 + j) * s
            return u @ r.dft[key][i, y - 30 * s : y + 30 * s]

        out.append(
            [a("in", 0), a("out", 0), *[a("out", j) for j in [-54, -18, 18, 54]]]
        )
    return np.array(out)


def e2():
    straight = forward(straight=True)
    z = project(straight)
    ratio = abs(z[:, 1] / z[:, 0]) ** 2
    print("straight", ratio)
    a = forward(backend="cpu")
    b = forward()
    err = np.linalg.norm(a.final_fields["Ez"] - b.final_fields["Ez"]) / np.linalg.norm(
        a.final_fields["Ez"]
    )
    np.savez(O / "reference.npz", z=z, ratio=ratio, err=err, field=b.final_fields["Ez"])
    print("error", err)
    assert err < 1e-3 and max(abs(ratio - 1)) < 0.02
    note(
        "E02",
        f"Small 实算完成，CPU/Metal 末场相对差 {err:.3g}，直波导两截面模功率比 {ratio.min():.5f}–{ratio.max():.5f}，理论 1。reference.npz。",
    )


def adj(s, ref, *, port_weights=None):
    g, eps, ds, src, ports = setup(s)
    weights = np.zeros((16, 184 * s))
    for i, w in enumerate(L):
        for j, p in enumerate(ports):
            y = p - 100 * s
            weights[4 * i + j, y - 30 * s : y + 30 * s] = mode(g.dx, w)[1]
    obj = ModeOverlapObjective(
        345 * s,
        slice(100 * s, 284 * s),
        np.repeat(1 / L, 4),
        weights,
        freq_weights=np.full(16, 1 / 4) if port_weights is None else port_weights,
        norm_powers=np.repeat(abs(ref[:, 1]) ** 2, 4),
        target_transmissions=np.eye(4).ravel(),
    )
    return ReverseAdjointFDTD2D(g, ds, src, obj), eps, ds


def e3():
    ref = np.load(O / "reference.npz")["z"]
    engine, eps, ds = adj(1, ref)
    rng = np.random.default_rng(22)
    rho = 0.5 + gaussian_filter(rng.normal(size=(150, 150)), 2) * 0.1
    eps[ds] = 1 + 7 * rho
    start = time.perf_counter()
    r = engine.value_and_grad(eps, 2000)
    print("adj time", time.perf_counter() - start, r.objective, r.transmissions)

    def loss(a):
        t = abs(project(forward(rho=a))[:, 2:] / ref[:, 1, None]) ** 2
        return 1 - ((t - np.eye(4)) ** 2).sum() / 4

    results = []
    for i in range(2):
        direction = gaussian_filter(rng.normal(size=rho.shape), 2)
        exact = 7 * (direction * r.grad_eps_design).sum()
        h = 0.001
        fd = (loss(rho + h * direction) - loss(rho - h * direction)) / (2 * h)
        results.append([exact, fd, abs(exact / fd - 1)])
    np.savetxt(O / "grad.csv", results, delimiter=",")
    print(results)
    assert max(row[2] for row in results) < 0.01
    note(
        "E03",
        f"16 项联合目标 J=1−Σ(T−I)²/4，两随机方向中心差分 h=0.001，最大相对误差 {max(row[2] for row in results):.3g}。grad.csv。反射另测，制造约束由滤波和投影实现。",
    )


def optimize(s=1, n=50):
    mx.set_default_device(mx.gpu)
    ref = (
        np.load(O / "reference.npz")["z"]
        if s == 1
        else project(forward(s, straight=True), s)
    )
    engine, eps, ds = adj(s, ref)
    rho = np.full((150 * s, 150 * s), 0.5)
    if s > 1:
        rho = np.repeat(np.repeat(np.load(O / "best.npy"), s, 0), s, 1)
    m = v = 0.0
    best = -np.inf
    log = []
    for i in range(n):
        start = time.perf_counter()
        beta = [1, 2, 4, 8, 16][min(4, 5 * i // n)]
        smooth = gaussian_filter(rho, 1.5 * s)
        z = np.tanh(beta * (smooth - 0.5))
        x = 0.5 + 0.5 * z / np.tanh(beta / 2)
        eps[ds] = 1 + 7 * x
        r = engine.value_and_grad(eps, 2000 * s)
        grad = gaussian_filter(
            7 * r.grad_eps_design * 0.5 * beta * (1 - z * z) / np.tanh(beta / 2),
            1.5 * s,
        )
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        step = (
            0.025 * np.sqrt(1 - 0.999 ** (i + 1)) / (1 - 0.9 ** (i + 1)) / np.sqrt(beta)
        )
        t = r.transmissions.reshape(4, 4)
        log.append([i + 1, r.objective, time.perf_counter() - start, *t.ravel()])
        np.savez_compressed(O / f"s{s}_{i:03}.npz", x=x, rho=rho, t=t)
        np.savetxt(O / f"opt{s}.csv", log, delimiter=",")
        if r.objective > best:
            best = r.objective
            np.save(O / f"best{s}.npy", rho)
        print(i + 1, r.objective, t.diagonal(), log[-1][2], flush=True)
        rho = np.clip(rho + step * m / (np.sqrt(v) + 1e-9), 0, 1)
    if s == 1:
        np.save(O / "best.npy", rho)
        note(
            "E04",
            f"Small {n} 轮完成，目标 {log[0][1]:.4f} → {log[-1][1]:.4f}，最高 {best:.4f}。opt1.csv 与逐轮 NPZ，未二值化。",
        )


def e5():
    from scipy.ndimage import binary_dilation, binary_erosion

    from maxwell_mlx.viz.export import export_layout_gds, export_layout_svg

    waves = np.arange(1400, 1651, 5) / 1000
    ref = project(forward(straight=True, waves=waves), waves=waves)
    rho = np.load(O / "best.npy")
    mask = gaussian_filter(rho, 1.5) >= 0.5
    np.save(O / "binary.npy", mask)
    export_layout_gds(mask, O / "region.gds", dx_um=0.04)
    export_layout_svg(mask, O / "region.svg", dx=0.04)
    records = {}
    for key, x in [
        ("nominal", mask),
        ("eroded", binary_erosion(mask)),
        ("dilated", binary_dilation(mask)),
    ]:
        a = project(forward(rho=x, waves=waves), waves=waves)
        t = abs(a[:, 2:] / ref[:, 1, None]) ** 2
        refl = abs(a[:, 0] / ref[:, 0] - 1) ** 2
        main = t[[10, 20, 30, 40]]
        held = np.array(
            [t[i + j, k] for k, i in enumerate([10, 20, 30, 40]) for j in [-1, 1]]
        )
        records[key] = {
            "matrix": main.tolist(),
            "min_target": float(main.diagonal().min()),
            "max_cross": float(main[~np.eye(4, dtype=bool)].max()),
            "min_holdout": float(held.min()),
            "max_reflection": float(refl.max()),
        }
        np.savez(O / f"{key}.npz", waves=waves, t=t, refl=refl)
        print(key, records[key], flush=True)
    (O / "metrics.json").write_text(json.dumps(records, indent=2))
    a = records["nominal"]
    note(
        "E05",
        f"二值化、±1 格形态扰动与 51 波长完成。名义最弱目标 {a['min_target']:.2%}、最大串扰 {a['max_cross']:.2%}，三状态 ±5 nm 留出最差 {min(v['min_holdout'] for v in records.values()):.2%}。metrics.json。反射为输入截面减直导参考的模投影估计。仅导出设计区，未认证 120 nm 工艺。",
    )


def e6():
    from scipy.ndimage import zoom

    rows = []
    for s in [1, 2, 4]:
        x = zoom(np.load(O / "binary.npy"), s, order=0)
        for backend in ["cpu", "gpu"] if s == 1 else ["gpu"]:
            mx.set_default_device(getattr(mx, backend))
            mx.clear_cache()
            forward(s, x, backend=backend, steps=32)
            mx.reset_peak_memory()
            start = time.perf_counter()
            r = forward(s, x, backend=backend)
            dt = time.perf_counter() - start
            peak = mx.get_peak_memory() / 2**20
            assert np.isfinite(r.final_fields["Ez"]).all()
            rows.append(
                {
                    "s": s,
                    "backend": backend,
                    "seconds": dt,
                    "peak_MiB": peak,
                    "mcells": r.throughput_mcells_s,
                }
            )
            print(rows[-1], flush=True)
            np.save(O / f"field{s}_{backend}.npy", r.final_fields["Ez"])
            del r
            (O / "cost.json").write_text(json.dumps(rows, indent=2))
    note(
        "E06",
        f"三档前向实测完成。Large 8000 步 {dt:.2f} s，峰值 {peak:.1f} MiB。cost.json。按当前前向单次估计 300 轮仅正向约 {dt * 300 / 3600:.2f} 小时，不含伴随。",
    )


def capture():
    x = np.load(O / "binary.npy")
    for w in L:
        r = forward(rho=x, w=w, band=0.065, snap=25)
        np.save(
            O / f"wave{int(w * 1000)}.npy",
            np.stack(r.snapshots)[:, 120:392:2, 96:288:2],
        )
    waves = np.arange(1400, 1651, 5) / 1000
    r = forward(rho=x, snap=2)
    a = np.stack([z[120:392:2, 96:288:2] for z in r.snapshots])
    phase = (
        np.exp(
            -2j * np.pi * r.dt * np.array(r.snapshot_steps)[None, :] / waves[:, None]
        )
        * 2
        * r.dt
    )
    field = (phase @ a.reshape(len(a), -1)).reshape(len(waves), *a.shape[1:])
    np.save(O / "sweep.npy", field)


def crosscheck():
    from maxwell_mlx.pngf.fdfd2d import FDFDGrid2D, solve_tmz_fdfd

    x = np.load(O / "binary.npy")
    rows = []
    for w in L:
        g = FDFDGrid2D(300, 240, 0.04, npml_x=24, npml_y=24)
        b = np.zeros((300, 240), complex)
        u = mode(0.04, w)[1]
        b[39, 90:150] = u
        for straight in [True, False]:
            eps = setup(rho=x, straight=straight)[1][106:406, 72:312]
            field = solve_tmz_fdfd(g, 1 / w, eps, b)
            if straight:
                norm = abs(field[239, 90:150] @ u) ** 2
            else:
                rows.append(
                    [
                        abs(field[239, 90 + j : 150 + j] @ u) ** 2 / norm
                        for j in (-54, -18, 18, 54)
                    ]
                )
    np.savetxt(O / "frequency.csv", rows, delimiter=",")
    diff = np.max(
        abs(
            np.array(rows)
            - np.array(
                json.loads((O / "metrics.json").read_text())["nominal"]["matrix"]
            )
        )
    )
    note(
        "E05 复核",
        f"300×240 截短引线、独立单频线源、直导归一 FDFD 全解与宽带 FDTD 传输矩阵最大绝对差 {diff:.5f}，见 frequency.csv。不同激励与边界，非等价验证。",
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    O = args.out
    O.mkdir(parents=True)
    mx.set_default_device(mx.gpu)
    e1()
    e2()
    e3()
    optimize()
    e5()
    crosscheck()
    e6()
    capture()
