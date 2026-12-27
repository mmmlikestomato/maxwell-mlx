"""Parametric layers in micrometres. Array order matches Yee Ez nodes."""

import ast
import math
import operator
import re

import numpy as np

MATERIALS = {"Air": 1.0, "Glass": 1.45, "Nitride": 2.0, "Silicon": 3.48}
KINDS = ("Box", "Disk", "Arc", "Polygon", "Region")
OPS = ("Union", "Cut", "Intersect")
FIELDS = (
    "Kind",
    "X",
    "Y",
    "Width",
    "Height",
    "Angle",
    "Index",
    "Operation",
    "Count",
    "Step X",
    "Step Y",
    "Group",
    "Points",
    "Show",
    "Lock",
)
BASE = dict(
    zip(
        FIELDS,
        (
            "Box",
            "6",
            "4",
            "2",
            "500nm",
            "0",
            "Glass",
            "Union",
            "1",
            "1",
            "0",
            "",
            "",
            "1",
            "0",
        ),
    )
)
BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def number(source, env):
    if not isinstance(source, str) or len(source) > 160:
        raise ValueError("Expected a short numeric expression")

    def visit(t):
        if isinstance(t, ast.Constant) and type(t.value) in (float, int):
            v = float(t.value)
        elif isinstance(t, ast.Name) and t.id in env:
            v = env[t.id]
        elif isinstance(t, ast.UnaryOp) and isinstance(t.op, (ast.USub, ast.UAdd)):
            v = visit(t.operand) * (-1 if isinstance(t.op, ast.USub) else 1)
        elif isinstance(t, ast.BinOp) and type(t.op) in BINARY:
            v = BINARY[type(t.op)](visit(t.left), visit(t.right))
        else:
            raise ValueError(f"Unknown name or operator in {source}")
        if not math.isfinite(v) or abs(v) > 1e8:
            raise ValueError("Expression out of range")
        return v

    try:
        s = re.sub(
            r"((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(nm|um|µm|μm|mm)\b",
            lambda m: f"({m[1]}*{ {'nm': 0.001, 'mm': 1000}.get(m[2], 1) })",
            source.strip(),
        )
        return visit(ast.parse(s, mode="eval").body)
    except (SyntaxError, ArithmeticError) as e:
        raise ValueError(f"Invalid expression: {source}") from e


def parameters(text):
    if not isinstance(text, str) or len(text) > 4096:
        raise ValueError("Invalid parameters")
    env = dict(MATERIALS)
    for line in text.replace(";", "\n").splitlines():
        if line.strip():
            k, _, v = line.partition("=")
            k = k.strip()
            if not k.isidentifier() or k in env:
                raise ValueError(f"Invalid or duplicate name: {k}")
            env[k] = number(v, env)
    return env


def layers(cad):
    if (
        not isinstance(cad, dict)
        or not isinstance(cad.get("rows"), list)
        or len(cad["rows"]) > 128
    ):
        raise ValueError("Use up to 128 layers")
    env = parameters(cad.get("params"))
    total = 0
    for i, r in enumerate(cad["rows"], 1):
        try:
            if (
                not isinstance(r, dict)
                or set(r) != set(FIELDS)
                or any(not isinstance(v, str) or len(v) > 2048 for v in r.values())
            ):
                raise ValueError("Invalid layer")
            kind = r["Kind"]
            if (
                kind not in KINDS
                or r["Operation"] not in OPS
                or any(r[k] not in ("0", "1") for k in ("Show", "Lock"))
            ):
                raise ValueError("Invalid shape, operation or flag")
            x, y, w, h, a, n, count, sx, sy = [
                number(r[k], env) for k in (*FIELDS[1:7], *FIELDS[8:11])
            ]
            if not (
                w > 0
                and h > 0
                and 1 <= n <= 12
                and 1 <= count <= 128
                and int(count) == count
            ):
                raise ValueError(
                    "Positive dimensions, n=1…12 and integer count=1…128 required"
                )
            total += int(count)
            if total > 256:
                raise ValueError("Maximum 256 instances")
            pts = []
            if kind == "Polygon":
                for pair in r["Points"].split(";"):
                    px, py = pair.split(",")
                    pts.append((number(px, env), number(py, env)))
                if (
                    not 3 <= len(pts) <= 128
                    or abs(
                        sum(
                            x1 * y2 - x2 * y1
                            for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1])
                        )
                    )
                    < 1e-14
                ):
                    raise ValueError("Use 3…128 local vertices enclosing area")
            if kind == "Arc":
                pts = number(r["Points"], env)
                if not 0 < abs(pts) <= 360 or h >= w:
                    raise ValueError("Arc needs sweep ±360° and thickness < diameter")
            if r["Show"] == "1":
                for j in range(int(count)):
                    yield (
                        i,
                        kind,
                        x + j * sx,
                        y + j * sy,
                        w,
                        h,
                        a,
                        n,
                        r["Operation"],
                        pts,
                    )
        except ValueError as exc:
            raise ValueError(f"Layer {i}: {exc}") from exc


def raster(d, e, *, offset=(0.0, 0.0)):
    """Apply ordered Boolean operations. Return a separate design mask."""
    dx = d["dx"]
    x, y = np.ogrid[: e.shape[0], : e.shape[1]]
    region = np.zeros_like(e, dtype=bool)
    masks = {}
    for i, k, cx, cy, w, h, a, n, op, pts in layers(d["cad"]):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        xx, yy = x * dx + offset[0] - cx, y * dx + offset[1] - cy
        u, v = c * xx + s * yy, c * yy - s * xx
        if k == "Polygon":
            m = np.zeros_like(region)
            edge = np.zeros_like(region)
            for (p, q), (r, t) in zip(pts, pts[1:] + pts[:1]):
                cross = (u - p) * (t - q) - (v - q) * (r - p)
                edge |= (abs(cross) < 1e-12) & (
                    (u - p) * (u - r) + (v - q) * (v - t) <= 1e-12
                )
                if q != t:
                    m ^= ((v > q) != (v > t)) & (cross * (t - q) < 0)
            m |= edge
        elif k == "Disk":
            m = u * u + v * v <= (w / 2) ** 2 + 1e-12
        elif k == "Arc":
            angle = np.degrees(np.arctan2(v, u)) * np.sign(pts)
            m = (abs(np.hypot(u, v) - w / 2) <= h / 2 + 1e-12) & (
                ((angle + 1e-10) % 360) <= abs(pts) + 2e-10
            )
        else:
            m = (abs(u) <= w / 2 + 1e-12) & (abs(v) <= h / 2 + 1e-12)
        if not m.any():
            raise ValueError(f"Layer {i} misses all nodes. Check pitch and position.")
        if k == "Region":
            region |= m
        elif op == "Intersect":
            if i not in masks:
                masks.clear()
                masks[i] = m.copy()
                before = e.copy()
            else:
                masks[i] |= m
            e[:] = np.where(masks[i], before, 1.0)
        else:
            e[m] = 1.0 if op == "Cut" else n * n
    return region
