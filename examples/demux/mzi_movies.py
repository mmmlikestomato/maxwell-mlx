"""Render M63h solver arrays at 40 nm per display pixel."""

import sys
from pathlib import Path

import numpy as np
from matplotlib import colormaps, get_data_path
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.ndimage import binary_dilation, binary_erosion

BG = "#081427"
WHITE = "#edf5ff"
BLUE = "#83dafa"


def label(im, x, y, s, size=21, color=WHITE):
    font = ImageFont.truetype(
        str(Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), size
    )
    ImageDraw.Draw(im).text((x, y), s, font=font, fill=color, anchor="lm")


def reduce_field(a):
    return a[112:-112, 40:440].reshape(1200, 2, 200, 2).mean((1, 3)).T[::-1]


def panel(im, top, eps, light):
    core = reduce_field(eps) > 4
    edge = binary_dilation(core) ^ binary_erosion(core)
    base = np.full(core.shape, 247 if light else 0, dtype=np.uint8)
    base[core] = 237 if light else 14
    base[edge] = 194 if light else 40
    tile = Image.fromarray(base).convert("RGB")
    if not light:
        tile = ImageOps.colorize(Image.fromarray(base), BG, "#e2faff", whitepoint=150)
    im.paste(tile, (36, top))
    for k in (1, 2):
        label(im, 1250, top + 200 - 40 * k, str(k), 20, BLUE)


def overlay(im, top, values, lut):
    ix = np.rint(values * (127 if len(lut) == 255 else 254)).astype(int)
    rgb = lut[ix + (127 if len(lut) == 255 else 0)]
    mask = abs(ix) > 1
    im.paste(Image.fromarray(rgb), (36, top), Image.fromarray(mask))


def save(frames, path, ms):
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=ms,
        optimize=False,
    )
    with Image.open(path) as gif:
        assert gif.n_frames == len(frames)
        for i in range(len(frames)):
            gif.seek(i)
            gif.load()
    print(path, len(frames))


def header(h, title, sub):
    im = Image.new("RGB", (1296, h), BG)
    label(im, 36, 37, title, 29)
    label(im, 36, 77, sub, 19, BLUE)
    d = ImageDraw.Draw(im)
    d.line((1111, 74, 1236, 74), WHITE, 3)
    label(im, 1151, 48, "5 µm", 17)
    return im


def steady(src, dest):
    lut = (colormaps["RdBu_r"](np.linspace(0, 1, 255))[:, :3] * 255).astype("uint8")
    data = [np.load(src / f"field{i}{j}.npz") for i in range(2) for j in range(2)]
    fields = [reduce_field(d["ez"]) for d in data]
    scale = max(abs(f).max() for f in fields)
    for i, name in enumerate(("original", "adjusted")):
        base = header(
            680,
            f"MZI    /    {name.upper()}     •     20 nm",
            "TMz    /    Re(Ez)    •    blue  −1      white  0      red  +1    /    common field scale",
        )
        for j, w in enumerate((1500, 1550)):
            d = data[2 * i + j]
            p, q = d["power"] * 100
            label(base, 36, 128 + 275 * j, f"{w} nm", 24)
            label(
                base,
                812,
                128 + 275 * j,
                f"Port 1   {p:5.2f}%       Port 2   {q:5.2f}%",
                20,
                BLUE,
            )
            panel(base, 156 + 275 * j, d["eps"], True)
        frames = []
        for k in range(40):
            im = base.copy()
            label(im, 836, 38, f"Phase   {9 * k:03d}°", 22, BLUE)
            for j in range(2):
                v = (fields[2 * i + j] * np.exp(2j * np.pi * k / 40)).real / scale
                overlay(im, 156 + 275 * j, v, lut)
            frames.append(im.quantize(256, dither=Image.Dither.NONE))
        save(frames, dest / f"{name}.gif", 50)


def transient(src, dest):
    a, b = [np.load(src / f"pulse{k}.npy", mmap_mode="r") for k in range(2)]
    fs = np.load(src / "fs.npy")
    env = np.stack([reduce_field(np.hypot(u, v)) for u, v in zip(a, b, strict=True)])
    env /= env.max()
    assert np.isfinite(env).all() and len(env) == len(fs)
    base = header(
        530,
        "MZI    /    PULSE PROPAGATION",
        "Original    /    1500 nm center    /    TMz FDTD    /    20 nm    /    normalized |Ez|",
    )
    panel(base, 111, np.load(src / "field00.npz")["eps"], False)
    lut = (colormaps["inferno"](np.linspace(0.22, 1, 256))[:, :3] * 255).astype("uint8")
    lut[:24] = np.linspace([8, 20, 39], lut[24], 24)
    base.paste(Image.fromarray(np.repeat(lut[None], 10, axis=0)), (922, 332))
    label(base, 897, 336, "0", 16)
    label(base, 1190, 336, "1", 16)
    label(base, 36, 340, "Output probes    /    |Ez|", 19)
    traces = env[:, [159, 119], -11]
    print("Probe peaks", traces.max(0), fs[traces.argmax(0)])
    frames = []
    for k, t in enumerate(fs):
        im = base.copy()
        overlay(im, 111, env[k], lut)
        label(im, 825, 38, f"{t:6.1f} fs", 26, BLUE)
        draw = ImageDraw.Draw(im)
        for j, c in enumerate((BLUE, "#ffc471")):
            y = 407 + j * 69
            label(im, 36, y - 14, f"Port {j + 1}", 18, c)
            draw.line((130, y, 1236, y), "#35526b", 1)
            pts = [
                (130 + 1106 * x / fs[-1], y - 54 * v)
                for x, v in zip(fs[: k + 1], traces[: k + 1, j])
            ]
            draw.line(pts, c, 3)
            x, z = pts[-1]
            draw.ellipse((x - 4, z - 4, x + 4, z + 4), fill=c)
        label(im, 130, 503, "0 fs", 16)
        label(im, 1164, 503, f"{fs[-1]:.0f} fs", 16)
        frames.append(im.quantize(256, dither=Image.Dither.NONE))
    save(frames, dest / "pulse.gif", 50)


if __name__ == "__main__":
    (transient if "--pulse" in sys.argv else steady)(
        Path(sys.argv[1]), Path(sys.argv[2])
    )
