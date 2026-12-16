"""Zero-dependency SVG and spec-compliant binary GDSII (Stream Format v6.0) layout exporters."""

from __future__ import annotations

import datetime as dt
import struct
from pathlib import Path

import numpy as np


def _extract_merged_rects(mask: np.ndarray, dx: float, dy: float) -> list[tuple[float, float, float, float]]:
    """Run-length merge contiguous True pixels along x into compact rectangles (x0, y0, x1, y1)."""
    m = np.asarray(mask, dtype=bool)
    nx, ny = m.shape
    rects: list[tuple[float, float, float, float]] = []
    for j in range(ny):
        col = m[:, j]
        if not np.any(col):
            continue
        i = 0
        while i < nx:
            if not col[i]:
                i += 1
                continue
            start = i
            while i < nx and col[i]:
                i += 1
            rects.append((start * dx, j * dy, i * dx, (j + 1) * dy))
    return rects


def export_layout_svg(
    mask: np.ndarray,
    out_path: str | Path,
    *,
    dx: float = 0.04,
    dy: float | None = None,
    fill_color: str = "#111827",
    bg_color: str = "#ffffff",
    scale_px_per_unit: float = 120.0,
) -> Path:
    """Export a 2D binary device mask to a crisp, scalable SVG file."""
    dy = dx if dy is None else dy
    nx, ny = mask.shape
    width_u = nx * dx
    height_u = ny * dy
    w_px = width_u * scale_px_per_unit
    h_px = height_u * scale_px_per_unit
    rects = _extract_merged_rects(mask, dx, dy)

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_px:.1f}" height="{h_px:.1f}" '
        f'viewBox="0 0 {width_u:.4f} {height_u:.4f}">',
        f'  <rect x="0" y="0" width="{width_u:.4f}" height="{height_u:.4f}" fill="{bg_color}"/>',
        f'  <g fill="{fill_color}" stroke="none">',
    ]
    for x0, y0, x1, y1 in rects:
        # Flip y so SVG top-down matches mathematical bottom-up origin
        y_svg = height_u - y1
        lines.append(
            f'    <rect x="{x0:.5f}" y="{y_svg:.5f}" width="{x1 - x0:.5f}" height="{y1 - y0:.5f}"/>'
        )
    lines.extend(["  </g>", "</svg>", ""])

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Pure-Python GDSII Stream Format v6.0 binary writer (opens directly in KLayout)
# ---------------------------------------------------------------------------


def _gds_record(header_word: int, payload: bytes = b"") -> bytes:
    length = 4 + len(payload)
    return struct.pack(">HH", length, header_word) + payload


def _gds_real8(val: float) -> bytes:
    """Encode an IEEE 754 float into 8-byte GDSII excess-64 base-16 floating point."""
    if val == 0.0:
        return b"\x00" * 8
    sign = 0x80 if val < 0 else 0x00
    v = abs(val)
    exp = 64
    while v >= 1.0:
        v /= 16.0
        exp += 1
    while v < 1.0 / 16.0:
        v *= 16.0
        exp -= 1
    mantissa = int(round(v * (1 << 56)))
    if mantissa == (1 << 56):
        mantissa >>= 4
        exp += 1
    b0 = sign | (exp & 0x7F)
    return bytes([b0]) + mantissa.to_bytes(7, byteorder="big")


def _gds_ascii(text: str) -> bytes:
    raw = text.encode("ascii")
    return raw + (b"\x00" if len(raw) % 2 == 1 else b"")


def export_layout_gds(
    mask: np.ndarray,
    out_path: str | Path,
    *,
    dx_um: float = 0.04,
    dy_um: float | None = None,
    cell_name: str = "MAXWELL_MLX_DEVICE",
    layer: int = 1,
    datatype: int = 0,
    db_unit_um: float = 0.001,  # 1 nm database grid
) -> Path:
    """Export a 2D binary photonic/RF device mask to standard binary GDSII (.gds).

    Coordinates are written in micrometers with 1 nm database precision (user unit = 1 um,
    database unit = 1e-9 m), ready for KLayout, Lumerical, or foundry DRC inspection.
    """
    dy_um = dx_um if dy_um is None else dy_um
    rects = _extract_merged_rects(mask, dx_um, dy_um)
    now = dt.datetime.now()
    ts = struct.pack(
        ">12H",
        now.year, now.month, now.day, now.hour, now.minute, now.second,
        now.year, now.month, now.day, now.hour, now.minute, now.second,
    )

    chunks = [
        _gds_record(0x0002, struct.pack(">H", 600)),  # HEADER v6.0
        _gds_record(0x0102, ts),  # BGNLIB
        _gds_record(0x0206, _gds_ascii("MAXWELL_MLX")),  # LIBNAME
        _gds_record(0x0305, _gds_real8(db_unit_um) + _gds_real8(db_unit_um * 1e-6)),  # UNITS
        _gds_record(0x0502, ts),  # BGNSTR
        _gds_record(0x0606, _gds_ascii(cell_name)),  # STRNAME
    ]

    scale = 1.0 / db_unit_um
    for x0, y0, x1, y1 in rects:
        ix0, iy0 = int(round(x0 * scale)), int(round(y0 * scale))
        ix1, iy1 = int(round(x1 * scale)), int(round(y1 * scale))
        xy = struct.pack(">10i", ix0, iy0, ix1, iy0, ix1, iy1, ix0, iy1, ix0, iy0)
        chunks.extend([
            _gds_record(0x0800),  # BOUNDARY
            _gds_record(0x0D02, struct.pack(">H", layer)),  # LAYER
            _gds_record(0x0E02, struct.pack(">H", datatype)),  # DATATYPE
            _gds_record(0x1003, xy),  # XY (5 closed polygon vertices)
            _gds_record(0x1100),  # ENDEL
        ])

    chunks.extend([
        _gds_record(0x0700),  # ENDSTR
        _gds_record(0x0400),  # ENDLIB
    ])

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"".join(chunks))
    return out
