"""Genetic synthesis on a mirrored lattice, checked against independent FDFD fields."""

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

beam = runpy.run_path(str(Path(__file__).with_name("beam.py")))
a = beam["array"]
theta = a["THETA"]
db = beam["db"]
base = beam["drives"]()[-1]
y0 = a["Y"][4:]
v = base[4:] / beam["steering"](20)[4:]
initial = np.r_[16 * y0[:3], v.real, v.imag]


def decode(g):
    g = np.atleast_2d(g)
    y = np.column_stack((g[:, :3], np.full(len(g), 28))) / 16
    w = (g[:, 3:7] + 1j * g[:, 7:]) * np.exp(-2j * np.pi * y * np.sin(np.deg2rad(20)))
    w *= 2 / np.linalg.norm(w, axis=1)[:, None]
    return np.c_[-y[:, ::-1], y], np.c_[w[:, ::-1].conj(), w]


def basis(t):
    rad = np.deg2rad(t)
    return np.exp(2j * np.pi * np.arange(29)[:, None] / 16 * np.sin(rad)) * np.sin(
        np.pi / 2 * np.cos(rad)
    )


def response(g, table):
    y, w = decode(g)
    f = sum(
        (w[:, i, None] * table[np.rint(16 * y[:, i]).astype(int)]).real
        for i in range(4, 8)
    )
    return (f / np.max(abs(f), axis=1, keepdims=True)) ** 2


def evolve(fixed=False, seed=26, steps=220, offset=0):
    rng = np.random.default_rng(seed)
    t = theta[::5]
    table = basis(t)
    pop = np.tile(initial, (96, 1))
    pop[:, :3] += offset
    history = []
    for k in range(steps + 1):
        p = response(pop, table)
        side = db(
            p[:, abs(np.sin(np.deg2rad(t)) - np.sin(np.deg2rad(20))) >= 0.36].max(
                axis=1
            )
        )
        stop = db(p[:, abs(t + 12) <= 3].max(axis=1))
        width = (p >= 0.5).sum(axis=1) * 0.5
        score = (
            stop
            + 0.55 * side
            + 6 * np.maximum(side + 28, 0)
            + 12 * np.maximum(width - 17.5, 0)
            + 12 * abs(t[p.argmax(axis=1)] - 20)
        )
        order = np.argsort(score)
        history.append(np.r_[score[order[0]], pop[order[0]]])
        parents = pop[rng.choice(order[:24], (2, 88))]
        alpha = rng.uniform(-0.15, 1.15, (88, 11))
        children = parents[0] + alpha * (parents[1] - parents[0])
        children[:, :3] = np.rint(children[:, :3]) + rng.choice(
            [-1, 0, 1], (88, 3), p=[0.07, 0.86, 0.07]
        )
        if fixed:
            children[:, :3] = initial[:3] + offset
        else:
            for j in range(3):
                low = 3 if j == 0 else children[:, j - 1] + 6
                children[:, j] = np.clip(children[:, j], low, 10 + 6 * j)
        noise = rng.normal(size=(88, 8)) * (rng.random((88, 8)) < 0.42)
        children[:, 3:] += noise * (0.1 * 0.008 ** (k / steps))
        children[:, 3:7] = np.clip(children[:, 3:7], 0.12, 2)
        pop = np.vstack((pop[order[:8]], children))
    return np.array(history)


def check(g, ppw):
    y, w = decode(g)
    ez = a["solve"](ppw, y[0]).fields["Ez"]
    p = a["power"](a["far_field"](ez, ppw) @ w[0])
    return p, {**a["metrics"](p), "worst_db": float(db(p[abs(theta + 12) <= 3].max()))}


def search(out):
    out.mkdir(parents=True)
    for name, fixed in [("fixed", True), ("joint", False)]:
        h = evolve(fixed)
        np.savetxt(out / f"{name}.csv", h, delimiter=",")
        print(name, h[-1], flush=True)
    candidates = []
    for i, offset in enumerate(np.vstack((np.eye(3), -np.eye(3)))):
        h = evolve(True, offset=offset)
        np.savetxt(out / f"island{i}.csv", h, delimiter=",")
        candidates.append(h)
        print(i, h[-1, :4])
    best = min(candidates, key=lambda h: h[-1, 0])
    np.savetxt(out / "selected.csv", best, delimiter=",")


def validate(out):
    models = [initial] + [
        np.loadtxt(out / f"{n}.csv", delimiter=",")[-1, 1:]
        for n in ("fixed", "selected")
    ]
    report = {}
    data = [theta]
    for name, g in zip(["Taylor", "Fixed GA", "Layout GA"], models):
        coarse, c = check(g, 16)
        p, m = check(g, 32)
        y, w = decode(g)
        m.update(
            grid_delta=float(abs(p - coarse).max()),
            coarse=c,
            y_mm=(y[0] * a["WAVELENGTH"] * 1000).tolist(),
            amp=abs(w[0]).tolist(),
            phase_deg=np.angle(w[0], deg=True).tolist(),
        )
        report[name] = m
        print(name, list(m.values())[:6], flush=True)
        data.append(p)
    np.savetxt(
        out / "patterns.csv",
        np.column_stack(data),
        delimiter=",",
        header="angle_deg,taylor_null,fixed_ga,layout_ga",
        comments="",
    )
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


def render(out):
    import matplotlib.pyplot as plt
    from PIL import Image

    h = np.loadtxt(out / "selected.csv", delimiter=",")
    data = np.loadtxt(out / "patterns.csv", delimiter=",", skiprows=1)[:, 1:].T
    report = json.loads((out / "metrics.json").read_text())
    ink, blue, teal, orange = "#132d46", "#145fc0", "#098477", "#bf531f"
    fig = plt.figure(figsize=(13, 7.6), facecolor="#f4f8fc")
    fig.text(
        0.065,
        0.94,
        "MAXWELL    /    2.45 GHz     •     8 ELEMENTS     /     GENETIC OPTIMIZATION",
        color=blue,
        weight="bold",
    )
    fig.text(
        0.065,
        0.86,
        "Beam shaping across a 6° sector",
        fontsize=23,
        weight="bold",
        color=ink,
    )
    tag = fig.text(0.95, 0.87, "", ha="right", color=blue, weight="bold", fontsize=14)
    full = fig.add_axes([0.068, 0.415, 0.515, 0.34])
    zoom = fig.add_axes([0.673, 0.415, 0.28, 0.34])
    pos = fig.add_axes([0.068, 0.107, 0.515, 0.17])
    cost = fig.add_axes([0.673, 0.107, 0.28, 0.17])
    for ax in [full, zoom, pos, cost]:
        ax.grid(color="#dee7ef")
        ax.set_axisbelow(True)
        ax.tick_params(colors=ink, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#cbd9e6")
    lines = []
    for ax, span, ticks, ylim, title in [
        (full, (-90, 90), np.arange(-90, 91, 15), (-65, 2), "Radiation pattern"),
        (zoom, (-16, -8), np.arange(-16, -7), (-66, -22), "Suppression sector"),
    ]:
        ax.set(
            xlim=span,
            xticks=ticks,
            ylim=ylim,
            xlabel="Angle from +x (°)",
            ylabel="Relative power (dB)",
        )
        ax.set_title(title, loc="left", weight="bold", color=ink, pad=10)
        ax.axvspan(-15, -9, color="#ffe4c5", alpha=0.62)
        for color, label, ls in zip(
            [orange, teal, blue],
            ["Taylor + null", "Fixed GA", "Layout GA"],
            [":", "--", "-"],
        ):
            (line,) = ax.plot(theta, theta, color=color, label=label, ls=ls, lw=2)
            lines.append(line)
    full.legend(ncol=3, loc="lower right", fontsize=9, framealpha=0.95)
    full.axvline(20, color=ink, lw=0.9, ls=":")
    label = zoom.text(
        0.5,
        0.06,
        "",
        transform=zoom.transAxes,
        ha="center",
        weight="bold",
        color=ink,
        bbox={"fc": "white", "ec": "none", "alpha": 0.93},
    )
    pos.set(
        xlim=(-240, 240),
        ylim=(-0.45, 1.65),
        yticks=[0, 1],
        yticklabels=["New", "Old"],
        xticks=np.arange(-200, 201, 50),
        xlabel="Element centre y (mm)",
    )
    pos.set_title(
        "Elements 3 and 6 move 7.65 mm inward",
        loc="left",
        weight="bold",
        color=ink,
        pad=9,
    )
    for k, key in enumerate(("Layout GA", "Taylor")):
        yy = report[key]["y_mm"]
        pos.scatter(yy, [k] * 8, s=75, c=blue if not k else "#859bb0")
        if k:
            for i, y in enumerate(yy):
                pos.text(y, 1.31, str(i + 1), ha="center", fontsize=9)
        for i in (2, 5):
            pos.scatter(yy[i], k, s=130, facecolor="none", edgecolor=orange, lw=1.6)
    cost.set(xlim=(0, 220), xlabel="Generation", ylabel="Score")
    cost.set_title(
        "Best score  /  lower is better", loc="left", weight="bold", color=ink, pad=9
    )
    (trace,) = cost.plot(h[:, 0], color=blue, lw=2)
    frames = []
    idx = np.unique(np.r_[np.arange(10), np.arange(10, 221, 7)])
    analytic = response(h[idx, 1:], basis(theta))
    controls = response(
        np.stack([initial, np.loadtxt(out / "fixed.csv", delimiter=",")[-1, 1:]]),
        basis(theta),
    )
    for i, gen in enumerate([*idx, None]):
        curves = data if gen is None else [*controls, analytic[i]]
        tag.set_text(
            "FDFD   /   32 cells per λ"
            if gen is None
            else f"Array model   /   Gen {gen:03d}"
        )
        for j, line in enumerate(lines):
            line.set_ydata(db(curves[j % 3]))
        level = db(curves[-1][abs(theta + 12) <= 3].max())
        label.set_text(f"Sector max   {level:.2f} dB")
        n = len(h) if gen is None else gen + 1
        trace.set_data(np.arange(n), h[:n, 0])
        fig.canvas.draw()
        frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        frames.append(frame.quantize(256))
    frame.save(out / "summary.png")
    frames[0].save(
        out / "evolution.gif",
        save_all=True,
        append_images=frames[1:],
        duration=[150] * len(idx) + [2800],
        loop=0,
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    search(out)
    validate(out)
    render(out)
