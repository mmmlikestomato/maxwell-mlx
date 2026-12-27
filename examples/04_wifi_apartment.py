"""A two-band apartment experiment. Run from a checkout with maxwell-mlx installed."""
import argparse
import base64
import json
import time
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import uniform_filter

import maxwell_mlx
from maxwell_mlx._examples import time_domain
from maxwell_mlx.core import (
    C0_SI,
    GaussianPulse,
    LineDFTMonitor2D,
    PointSource2D,
    YeeGrid2D,
)

# Coordinates in metres, origin at the lower left. All edges on a 4 cm lattice.
W, H = 6.0, 4.8
GHZ = np.array([2.4, 5.0])
PTS = dict(A=(0.60, 0.60), B=(2.20, 1.20), C=(3.00, 1.96),
           D=(1.52, 3.60), E=(4.48, 3.60), F=(5.20, 1.20))
WALLS = [(0, 0, W, .08), (0, H-.08, W, H), (0, 0, .08, H), (W-.08, 0, W, H),
         (0, 2.36, 1.84, 2.44), (2.64, 2.36, 3.36, 2.44), (4.16, 2.36, W, 2.44),
         (2.96, 2.40, 3.04, H), (4.28, 0, 4.36, 1.04), (4.28, 1.84, 4.36, 2.40)]
DOOR = (1.84, 2.36, 2.64, 2.44)
PITCH = .02
X = np.arange(round(W/PITCH))[:, None] * PITCH
Y = np.arange(round(H/PITCH))[None, :] * PITCH


def masks():
    # Keep the identical receiver set in all layouts, including the closed-door run.
    clear = np.ones((X.size, Y.size), dtype=bool)
    for x0, y0, x1, y1 in WALLS + [DOOR]:
        clear &= ~((X >= x0-.08) & (X < x1+.08) & (Y >= y0-.08) & (Y < y1+.08))
    return dict(all=clear, left=clear & (Y>2.44) & (X<2.96),
                right=clear & (Y>2.44) & (X>3.04),
                living=clear & (Y<2.36) & (X<4.28), kitchen=clear & (Y<2.36) & (X>4.36))


def solve(pos, scene="open", dx=.005, length=12., frames=False):
    """The solver uses one metre as its length unit. length is c0 times duration."""
    step = round(PITCH/dx)
    if not np.isclose(step*dx, PITCH):
        raise ValueError("Receiver pitch must be an integer multiple of dx")
    pad = round(.16/dx)
    nx, ny = X.size*step, Y.size*step
    grid = YeeGrid2D(nx+2*pad, ny+2*pad, dx, courant=.95, npml_x=16, npml_y=16)
    eps = np.ones((grid.nx, grid.ny))
    loss = np.zeros_like(eps)
    if scene not in ("open", "closed", "air"):
        raise ValueError(scene)
    if scene != "air":
        for rect in WALLS + ([DOOR] if scene == "closed" else []):
            i, j, k, l = [pad+round(v/dx) for v in rect]
            eps[i:k, j:l], loss[i:k, j:l] = (2., 9.) if rect == DOOR else (2.25, 16.)
    tx, ty = [pad+round(v/dx) for v in pos]
    if eps[tx, ty] != 1:
        raise ValueError("Source inside material")
    pulse = GaussianPulse(f0=3.7e9/C0_SI, fwidth=3.e9/C0_SI)
    src = PointSource2D(tx, ty, pulse)
    # A two-axis strided slice makes this a plane of receivers.
    monitor = LineDFTMonitor2D("map", slice(pad, pad+nx, step),
                               slice(pad, pad+ny, step), GHZ*1e9/C0_SI)
    n = round(length/grid.dt)
    solver = time_domain(grid, eps, [src], sigma=loss, monitors=[monitor], length_unit_m=1.)
    start = time.perf_counter()
    res = solver.run(n_steps=n, snapshot_every=max(1, n//72) if frames else None)
    elapsed = time.perf_counter()-start
    meta = dict(grid=[grid.nx, grid.ny], dx_m=dx, steps=n, dt_ps=grid.dt/C0_SI*1e12,
                solve_s=elapsed, loop_s=res.performance["wall_time_s"], Mcell_s=res.performance["throughput_mcells_s"])
    print(scene, pos, str(mx.default_device()), meta, flush=True)
    field = res.monitors["map"].values
    if not np.isfinite(field).all():
        raise FloatingPointError("Nonfinite field")
    return field, meta, res if frames else None


def reference(air):
    ring = np.abs(np.hypot(X-W/2, Y-H/2)-1) <= .02
    return np.mean(np.abs(air[:, ring])**2, axis=1)


def db_map(field, ref):
    p = uniform_filter(np.abs(field)**2, size=(1, 7, 7), mode="nearest")
    return 10*np.log10(np.maximum(p/ref[:, None, None], 1e-14))


def metrics(db):
    result = {}
    for room, mask in masks().items():
        result[room] = dict(p10=np.percentile(db[:, mask], 10, axis=1).tolist(),
                            median=np.median(db[:, mask], axis=1).tolist())
    result["score"] = min(result["all"]["p10"])
    return result


def search(out):
    start = time.perf_counter()
    air, cal, _ = solve((W/2, H/2), "air")
    ref = reference(air)
    data = dict(package=maxwell_mlx.__version__, device=maxwell_mlx.device_summary(),
                frequencies_GHz=GHZ.tolist(), candidates_m=PTS, calibration=cal,
                reference_power=ref.tolist(), receivers=int(masks()["all"].sum()), open={})
    fields = {}
    for key, pt in PTS.items():
        field, timing, _ = solve(pt)
        fields[key] = field
        data["open"][key] = dict(timing=timing, **metrics(db_map(field, ref)))
    data["search_s_including_calibration"] = time.perf_counter()-start
    win = max(PTS, key=lambda k: data["open"][k]["score"])
    data["winner"] = win
    print("Ranking", [(k, round(data["open"][k]["score"], 3)) for k in PTS], flush=True)
    field, timing, _ = solve(PTS[win], "closed")
    fields["closed"] = field
    data["closed"] = dict(timing=timing, **metrics(db_map(field, ref)))
    np.savez_compressed(out/"fields.npz", air=air, **fields)
    (out/"results.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    return data


def timed_pair(win, reverse=False):
    """Fixed geometry, step count, source and DFT. Exclude assembly, warmup and plots."""
    devices = {}
    fields = {}
    order = [(mx.gpu, "Metal"), (mx.cpu, "CPU")]
    for device, name in (order[::-1] if reverse else order):
        mx.set_default_device(device)
        if mx.default_device() != device:
            raise RuntimeError(f"Unexpected MLX backend: {mx.default_device()}")
        solve(PTS[win], length=.24)
        fields[name], devices[name], _ = solve(PTS[win])
    diff = fields["Metal"] - fields["CPU"]
    rel = [float(np.linalg.norm(d)/np.linalg.norm(r)) for d, r in zip(diff, fields["CPU"])]
    report = dict(point=win, runs=devices, speed_ratio=devices["CPU"]["solve_s"]/devices["Metal"]["solve_s"],
                  relative_L2_complex=rel)
    if max(rel) > 1e-3:
        raise ArithmeticError("CPU and Metal maps disagree")
    mx.set_default_device(mx.gpu)
    return report


def benchmark(out, win):
    """Report each paired run plus the ratio of per-device median solve times."""
    pairs = [timed_pair(win, reverse=i == 1) for i in range(3)]
    median = {d: float(np.median([p["runs"][d]["solve_s"] for p in pairs]))
              for d in ("CPU", "Metal")}
    record = dict(pairs=pairs, median_seconds=median,
                  speed_ratio=median["CPU"]/median["Metal"],
                  max_relative_L2=max(max(p["relative_L2_complex"]) for p in pairs))
    (out/"benchmark.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")


def refine(out, win):
    # Recalibrate when changing the mesh. The discrete source scaling changes with dx.
    air, cal, _ = solve((W/2, H/2), "air", dx=.004)
    ref = reference(air)
    refined = {}
    for k, pt in PTS.items():
        field, timing, _ = solve(pt, dx=.004)
        refined[k] = dict(timing=timing, **metrics(db_map(field, ref)))
    air, _, _ = solve((W/2, H/2), "air", length=18.)
    long = {}
    for k in ("A", win):
        field, timing, _ = solve(PTS[k], length=18.)
        long[k] = dict(timing=timing, **metrics(db_map(field, reference(air))))
    check = dict(finer_calibration=cal, finer=refined, longer=long)
    (out/"checks.json").write_text(json.dumps(check, indent=2, allow_nan=False)+"\n")


def capture(out, win):
    _, _, result = solve(PTS[win], length=8., frames=True)
    # Peak |Ez| in each 4 x 4 cell block. Sampled snapshots are not a spectral map.
    frames = np.stack([np.abs(a[32:-32,32:-32]).reshape(300,4,240,4).max(axis=(1,3))
                       for a in result.snapshots])
    np.savez_compressed(out/"pulse.npz", frames=frames,
                        ns=result.time[result.snapshot_steps]/C0_SI*1e9)


# The figures use standard macOS system fonts and real simulated arrays.
INK, MUTED, TEAL, PAPER = "#122e3d", "#496473", "#006e6a", "#f5f6f1"
NAMES = dict(A="客厅左下角", B="客厅中部", C="两扇卧室门之间", D="左卧室", E="右卧室", F="厨房")
ROOMS = [("左卧室", 1.48, 4.42), ("右卧室", 4.52, 4.42),
         ("客厅", 2.1, .34), ("厨房", 5.13, .34)]
HEAT = ["#2a235e", "#304d96", "#117f9c", "#24b4a2", "#99d883", "#f8e477", "#f79a49", "#df4932"]
PULSE = ["#0a1d32", "#113a5d", "#126590", "#159eb4", "#56ded0", "#fbefa1", "#ffffff"]


@lru_cache(None)
def font(size, bold=False, latin=False):
    if latin:
        return ImageFont.truetype("/System/Library/Fonts/Avenir Next.ttc", size, 0 if bold else 5)
    return ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc", size, 2 if bold else 0)


def label(draw, pos, s, size, color=INK, bold=False, anchor="lm", latin=False):
    draw.text(pos, s, fill=color, font=font(size, bold, latin), anchor=anchor)


def colorize(values, palette, size):
    stops = np.linspace(0, 1, len(palette))
    colors = np.array([list(bytes.fromhex(c[1:])) for c in palette])
    rgb = np.stack([np.interp(values, stops, col) for col in colors.T], axis=-1)
    return Image.fromarray(rgb.astype("uint8")).resize(size, Image.Resampling.BILINEAR)


def plan(v, key, width=660, closed=False, pulse=False):
    h = round(width*H/W)
    a = v.T[::-1]
    if pulse:
        im = colorize(a, PULSE, (width,h))
    else:
        im = colorize((a+20)/28, HEAT, (width,h))
    d = ImageDraw.Draw(im, "RGBA")
    def xy(x, y):
        return round(x*width/W), round((1-y/H)*h)
    for x0,y0,x1,y1 in WALLS:
        d.rectangle((*xy(x0,y1),*xy(x1,y0)), fill="#d2dfdf" if pulse else "#172736")
    if closed:
        x0,y0,x1,y1 = DOOR
        d.rectangle((*xy(x0,y1),*xy(x1,y0)), fill="#ed5a44", outline="white", width=2)
    for name,x,y in ROOMS:
        u,w = xy(x,y)
        d.rounded_rectangle((u-42,w-16,u+42,w+16),9,fill=(8,23,41,176))
        label(d,(u,w-1),name,19,"white",True,"mm")
    u,w = xy(*PTS[key])
    d.ellipse((u-21,w-21,u+21,w+21),fill=INK,outline="white",width=4)
    label(d,(u,w),key,22,"white",True,"mm",True)
    return im


def render_animation(out, win):
    with np.load(out/"pulse.npz") as p:
        waves, times = p["frames"], p["ns"]
    scale = np.percentile(waves, 99.96)
    movie = []
    for frame, ns in zip(waves, times):
        im = Image.new("RGB",(820,780),"#0a1d32")
        d = ImageDraw.Draw(im)
        label(d,(35,36),"MAXWELL  /  MLX    +    TMz",16,"#69d6c6",True,latin=True)
        label(d,(35,80),"无线电波怎样穿过房间？",31,"white",True)
        label(d,(781,80),f"{ns:05.2f} ns",25,"#82e5d5",True,"rm",True)
        im.paste(plan(np.log1p(25*frame/scale)/np.log(26),win,750,pulse=True),(35,117))
        d.rectangle((35,727,785,730),fill="#25425b")
        d.rectangle((35,727,35+750*ns/times[-1],730),fill="#65decb")
        label(d,(35,751),f"{win} 点发射宽带脉冲   ·   亮度表示瞬时电场强弱，时间已放慢",18,"#dae8ed")
        movie.append(im.quantize(colors=128,method=Image.Quantize.FASTOCTREE))
    movie[0].save(out/"pulse.gif",save_all=True,append_images=movie[1:],loop=0,
                  duration=[90]*(len(movie)-1)+[550],optimize=False)


def render(out, data):
    win = data["winner"]
    with np.load(out/"fields.npz") as pack:
        maps = {k:db_map(pack[k], np.asarray(data["reference_power"])) for k in (*PTS,"closed")}
    im = Image.new("RGB",(1480,1588),PAPER)
    d = ImageDraw.Draw(im)
    label(d,(60,49),"MAXWELL  /  MLX      04    APARTMENT STUDY",21,TEAL,True,latin=True)
    label(d,(1420,49),"6.0 m × 4.8 m    /    2D FDTD",22,MUTED,True,"rm",True)
    label(d,(58,121),"路由器放在哪里，家里信号更均匀？",54,INK,True)
    a, b = data["open"]["A"], data["open"][win]
    label(d,(60,193),f"六个候选点中，{win} 点的弱区得分最高。与客厅角落 A 相比，提升 {b['score']-a['score']:.2f} dB。",30,TEAL,True)
    for i, ghz in enumerate(("2.4 GHz","5 GHz")):
        x = (60,760)[i]
        label(d,(x,262),ghz,34,INK,True,latin=True)
        for k,y,title,r in [("A",305,"客厅角落",a),(win,900,NAMES[win],b)]:
            label(d,(x,y),f"{k}    {title}",24,INK,True)
            label(d,(x+660,y),f"P10   {r['all']['p10'][i]:.2f} dB",23,MUTED,True,"rm",True)
            im.paste(plan(maps[k][i],k),(x,y+27))
    im.paste(colorize(np.linspace(0,1,1360)[None,:],HEAT,(1360,18)),(60,1473))
    for j in range(8):
        value = -20+4*j
        label(d,(round(60+1360*j/7),1515),f"{value} dB",19,INK,False,
              "lm" if j==0 else "rm" if j==7 else "mm",True)
    label(d,(60,1556),"颜色从弱到强。各频点均以空场 1 米为 0 dB。P10 为全屋有效采样点的第 10 百分位，得分取两频点中较低的一项。",21,MUTED)
    im.save(out/"coverage.png")
    if (out/"pulse.npz").exists():
        render_animation(out,win)
    return maps


def write_report(out, data, maps):
    """Self-contained report. The selectors switch between precomputed simulations."""
    win = data["winner"]
    rows = data["open"]
    keys = list(PTS)+["closed"]
    html = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>路由器放哪里？ · maxwell-mlx</title>
<style>
*{box-sizing:border-box} body{background:#f5f6f1;margin:0;color:#122e3d;font:16px/1.65 -apple-system,"PingFang SC",sans-serif}
main{width:min(1100px,93%);margin:38px auto}h1{font-size:clamp(28px,4.5vw,47px);line-height:1.2;margin:16px 0}
h2{font-size:24px;margin:32px 0 8px}b,em{color:#006e6a;font-style:normal}small{color:#466475}
aside{display:flex;justify-content:space-between;font-size:13px;font-weight:650;letter-spacing:1.1px}
label{cursor:pointer;display:inline-block;background:white;border:1px solid #cad7d6;border-radius:8px;
padding:6px 12px;margin:4px 5px 4px 0;font-size:15px}label:hover{border-color:#006e6a}
input{position:absolute;opacity:0;width:1px;height:1px}.panel{display:none}
.grid{display:grid;grid-template-columns:repeat(2,1fr);gap:20px}img{width:100%;display:block}
header{display:flex;justify-content:space-between;align-items:center;margin:15px 0 7px}
header strong{font-size:23px}.legend{margin-top:16px;height:10px;border-radius:2px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-bottom:1px solid #d2dcdc;padding:7px 10px}
th:first-child,td:first-child{text-align:left}tr.win{background:#dcefe9;font-weight:700}
.note{padding:10px 18px;background:#e6eeed;border-radius:8px}summary{cursor:pointer;font-weight:bold}
@media(max-width:670px){.grid{grid-template-columns:1fr;gap:6px}table{font-size:13px}td,th{padding:6px 3px}aside{font-size:10px}}
</style><main><aside><b>MAXWELL / MLX　 04</b><span>6.0 m × 4.8 m　·　两室一厅</span></aside>
<h1>路由器放在哪里，家里信号更均匀？</h1>''']
    gain = rows[win]["score"]-rows["A"]["score"]
    html.append(f'<p>六点中首选 <b>{win} · {NAMES[win]}</b>，比客厅角落 A 的弱区得分高 <b>{gain:.2f} dB</b>。'
                '点击下面的位置，对照两个频点的实算结果。</p>')
    for key in keys:
        title = f"{key}　{NAMES[key]}" if key != "closed" else f"{win}　关左卧室门"
        checked = "checked" if key == win else ""
        html.append(f'<style>#opt{key}:checked~#map{key}{{display:block}}'
                    f'#opt{key}:checked+label{{color:white;background:#006e6a}}'
                    f'#opt{key}:focus-visible+label{{outline:3px solid #bf6321}}</style>'
                    f'<input type="radio" name="loc" id="opt{key}" {checked}>'
                    f'<label for="opt{key}">{title}</label>')
    for key in keys:
        closed = key == "closed"
        row = data["closed"] if closed else rows[key]
        html.append(f'<section class="panel" id="map{key}"><div class="grid">')
        for j, freq in enumerate(("2.4", "5")):
            buf = BytesIO()
            plan(maps[key][j], win if closed else key, closed=closed).save(buf,"JPEG",quality=94)
            src = base64.b64encode(buf.getvalue()).decode()
            html.append(f'<div><header><strong>{freq} GHz</strong><b>全屋 P10　{row["all"]["p10"][j]:.2f} dB</b></header>'
                        f'<img alt="{key} 位置 {freq} GHz 场强分布" src="data:image/jpeg;base64,{src}"></div>')
        html.append(f'</div><div class="legend" style="background:linear-gradient(90deg,{",".join(HEAT)})"></div>'
                    '<aside><span>弱　−20 dB</span><span>−6 dB</span><span>+8 dB　强</span></aside>')
        left = row["left"]["median"]
        html.append(f'<p>左卧室中位值　2.4 GHz <b>{left[0]:.2f} dB</b>　/　5 GHz <b>{left[1]:.2f} dB</b></p></section>')
    html.append('<p class="note">每个频点都以空场距源 1 米的平均场强平方为 0 dB。数值越高越强。'
                'P10 表示约 90% 的有效位置至少达到的水平。两频点中较低的 P10 决定排名。'
                '这是一组二维相对场强，不能换算成网速、手机信号格数或实际接收功率。</p>'
                '<h2>六个位置的开门对照</h2><table><tr><th>位置</th><th>2.4 GHz</th><th>5 GHz</th><th>得分</th></tr>')
    for k in sorted(PTS, key=lambda x:-rows[x]["score"]):
        a,b = rows[k]["all"]["p10"]
        style = "win" if k == win else ""
        html.append(f'<tr class="{style}"><td>{k}　{NAMES[k]}</td><td>{a:.2f}</td>'
                    f'<td>{b:.2f}</td><td>{min(a,b):.2f} dB</td></tr>')
    change = np.subtract(data["closed"]["left"]["median"],rows[win]["left"]["median"])
    html.append(f'</table><h2>关门后，左卧室发生了什么？</h2><p>固定 {win} 点，关门后左卧室中位值变化为 '
                f'<b>{change[0]:+.2f} dB</b>（2.4 GHz）和 <b>{change[1]:+.2f} dB</b>（5 GHz）。'
                '红色短线代表模拟门板。反射与干涉会重新分配局部场强，各处变化方向可能不同。</p>')
    if (out/"pulse.gif").exists():
        encoded = base64.b64encode((out/"pulse.gif").read_bytes()).decode()
        html.append(f'<details><summary>展开看电波传播动画</summary><img style="max-width:760px;margin:18px auto" '
                    f'alt="宽带脉冲的时域快照" src="data:image/gif;base64,{encoded}"></details>')
    html.append(f'<h2>软件实测</h2><p>一次宽带激励，同步提取两个频点。网格 1,264 × 1,024，'
                f'每个场景 3,573 步。空场标定加六个位置搜索共 {data["search_s_including_calibration"]:.1f} 秒。'
                f'参与评分的接收点共 {data["receivers"]:,} 个。</p>')
    if (out/"benchmark.json").exists():
        perf = json.loads((out/"benchmark.json").read_text())
        m = perf["median_seconds"]
        html.append(f'<p>同机同场景，预热后三次求解中位数，Metal 用时 {m["Metal"]:.2f} 秒，CPU 用时 {m["CPU"]:.2f} 秒，'
                    f'比值 <b>{perf["speed_ratio"]:.2f}×</b>。复电场最大相对 L2 差异 {perf["max_relative_L2"]:.2e}。'
                    '单次求解计时包括时域推进、频谱累加及返回场数组，不含构建场景和制图。</p>')
    if (out/"checks.json").exists():
        fine = json.loads((out/"checks.json").read_text())["finer"]
        best = max(fine, key=lambda k:fine[k]["score"])
        html.append(f'<p>将 5 mm 网格细化到 4 mm 后重新搜索，排名第一的是 <b>{best} 点</b>。'
                    f'细网格下 {win} 相对 A 的得分变化为 {fine[win]["score"]-fine["A"]["score"]:+.2f} dB。</p>')
    html.append('<small>示例户型与墙体参数均为假设。使用 TMz 二维线源，不含天线方向性、家具、楼层、网络负载或干扰。'
                '同一频点共用一份空场标定，只能比较相对覆盖分布。</small></main></html>')
    (out/"report.html").write_text("".join(html), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("wifi-results"), help="New directory")
    parser.add_argument("--cpu", action="store_true", help="Use MLX CPU for the search")
    parser.add_argument("--audit", action="store_true", help="Compare Metal and CPU and refine mesh/time")
    parser.add_argument("--no-animation", action="store_true")
    parser.add_argument("--render-only", action="store_true", help="Rebuild plots from an existing output")
    args = parser.parse_args()
    out = args.out
    if args.render_only:
        data = json.loads((out/"results.json").read_text())
    else:
        if args.audit and (args.cpu or not mx.metal.is_available()):
            parser.error("--audit needs Metal and the default GPU search")
        out.mkdir(parents=True, exist_ok=False)
        mx.set_default_device(mx.cpu if args.cpu else mx.gpu)
        data = search(out)
        if not args.no_animation:
            capture(out,data["winner"])
        if args.audit:
            benchmark(out, data["winner"])
            refine(out, data["winner"])
    if (out/"benchmark.json").exists() and (out/"checks.json").exists():
        combined = dict(experiment=data,
                        backend_comparison=json.loads((out/"benchmark.json").read_text()),
                        verification=json.loads((out/"checks.json").read_text()))
        (out/"wifi_apartment.json").write_text(json.dumps(combined, indent=2, allow_nan=False)+"\n")
    maps = render(out, data)
    write_report(out, data, maps)
    print("Report:", (out/"report.html").resolve())


if __name__ == "__main__":
    main()
