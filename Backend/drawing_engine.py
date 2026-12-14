import math
import re
import xml.etree.ElementTree as ET
from typing import Iterable

Point2D = dict[str, float]
Stroke = list[Point2D]

# Single-stroke vector glyphs on a unit cell [0..1] x [0..1] (y=0 top, y=1 bottom).
_GLYPHS: dict[str, list[list[tuple[float, float]]]] = {
    "A": [[(0.0, 1.0), (0.5, 0.0), (1.0, 1.0)], [(0.2, 0.65), (0.8, 0.65)]],
    "B": [[(0.0, 1.0), (0.0, 0.0), (0.7, 0.0), (0.9, 0.2), (0.7, 0.48), (0.0, 0.48)], [(0.7, 0.48), (0.95, 0.72), (0.7, 1.0), (0.0, 1.0)]],
    "C": [[(1.0, 0.18), (0.7, 0.0), (0.3, 0.0), (0.0, 0.25), (0.0, 0.75), (0.3, 1.0), (0.7, 1.0), (1.0, 0.82)]],
    "D": [[(0.0, 0.0), (0.0, 1.0), (0.65, 1.0), (1.0, 0.72), (1.0, 0.28), (0.65, 0.0), (0.0, 0.0)]],
    "E": [[(1.0, 0.0), (0.0, 0.0), (0.0, 1.0), (1.0, 1.0)], [(0.0, 0.5), (0.75, 0.5)]],
    "F": [[(1.0, 0.0), (0.0, 0.0), (0.0, 1.0)], [(0.0, 0.5), (0.75, 0.5)]],
    "G": [[(0.95, 0.2), (0.65, 0.0), (0.3, 0.0), (0.0, 0.25), (0.0, 0.75), (0.3, 1.0), (0.85, 1.0), (1.0, 0.75), (1.0, 0.55), (0.55, 0.55)]],
    "H": [[(0.0, 0.0), (0.0, 1.0)], [(1.0, 0.0), (1.0, 1.0)], [(0.0, 0.5), (1.0, 0.5)]],
    "I": [[(0.2, 0.0), (0.8, 0.0)], [(0.5, 0.0), (0.5, 1.0)], [(0.2, 1.0), (0.8, 1.0)]],
    "J": [[(0.2, 0.0), (0.9, 0.0)], [(0.7, 0.0), (0.7, 0.8), (0.45, 1.0), (0.15, 0.9), (0.0, 0.7)]],
    "K": [[(0.0, 0.0), (0.0, 1.0)], [(1.0, 0.0), (0.0, 0.55), (1.0, 1.0)]],
    "L": [[(0.1, 0.0), (0.1, 1.0), (0.95, 1.0)]],
    "M": [[(0.0, 1.0), (0.0, 0.0), (0.5, 0.6), (1.0, 0.0), (1.0, 1.0)]],
    "N": [[(0.0, 1.0), (0.0, 0.0), (1.0, 1.0), (1.0, 0.0)]],
    "O": [[(0.3, 0.0), (0.7, 0.0), (1.0, 0.25), (1.0, 0.75), (0.7, 1.0), (0.3, 1.0), (0.0, 0.75), (0.0, 0.25), (0.3, 0.0)]],
    "P": [[(0.0, 1.0), (0.0, 0.0), (0.75, 0.0), (1.0, 0.22), (0.75, 0.5), (0.0, 0.5)]],
    "Q": [[(0.3, 0.0), (0.7, 0.0), (1.0, 0.25), (1.0, 0.75), (0.7, 1.0), (0.3, 1.0), (0.0, 0.75), (0.0, 0.25), (0.3, 0.0)], [(0.6, 0.7), (1.0, 1.05)]],
    "R": [[(0.0, 1.0), (0.0, 0.0), (0.75, 0.0), (1.0, 0.22), (0.75, 0.5), (0.0, 0.5)], [(0.45, 0.5), (1.0, 1.0)]],
    "S": [[(0.95, 0.15), (0.65, 0.0), (0.25, 0.0), (0.0, 0.2), (0.15, 0.45), (0.85, 0.55), (1.0, 0.8), (0.7, 1.0), (0.25, 1.0), (0.0, 0.85)]],
    "T": [[(0.0, 0.0), (1.0, 0.0)], [(0.5, 0.0), (0.5, 1.0)]],
    "U": [[(0.0, 0.0), (0.0, 0.75), (0.3, 1.0), (0.7, 1.0), (1.0, 0.75), (1.0, 0.0)]],
    "V": [[(0.0, 0.0), (0.5, 1.0), (1.0, 0.0)]],
    "W": [[(0.0, 0.0), (0.25, 1.0), (0.5, 0.45), (0.75, 1.0), (1.0, 0.0)]],
    "X": [[(0.0, 0.0), (1.0, 1.0)], [(1.0, 0.0), (0.0, 1.0)]],
    "Y": [[(0.0, 0.0), (0.5, 0.5), (1.0, 0.0)], [(0.5, 0.5), (0.5, 1.0)]],
    "Z": [[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]],
    "0": [[(0.3, 0.0), (0.7, 0.0), (1.0, 0.25), (1.0, 0.75), (0.7, 1.0), (0.3, 1.0), (0.0, 0.75), (0.0, 0.25), (0.3, 0.0)], [(0.15, 0.85), (0.85, 0.15)]],
    "1": [[(0.25, 0.2), (0.55, 0.0), (0.55, 1.0)], [(0.2, 1.0), (0.85, 1.0)]],
    "2": [[(0.05, 0.22), (0.35, 0.0), (0.75, 0.0), (0.95, 0.22), (0.85, 0.48), (0.0, 1.0), (1.0, 1.0)]],
    "3": [[(0.1, 0.15), (0.4, 0.0), (0.8, 0.0), (1.0, 0.22), (0.7, 0.48), (0.35, 0.48)], [(0.7, 0.48), (1.0, 0.75), (0.75, 1.0), (0.35, 1.0), (0.05, 0.85)]],
    "4": [[(0.8, 1.0), (0.8, 0.0), (0.0, 0.68), (1.0, 0.68)]],
    "5": [[(0.95, 0.0), (0.1, 0.0), (0.05, 0.45), (0.75, 0.45), (1.0, 0.7), (0.75, 1.0), (0.25, 1.0), (0.0, 0.85)]],
    "6": [[(0.85, 0.1), (0.45, 0.0), (0.1, 0.25), (0.0, 0.75), (0.3, 1.0), (0.75, 1.0), (1.0, 0.75), (0.75, 0.5), (0.05, 0.5)]],
    "7": [[(0.0, 0.0), (1.0, 0.0), (0.35, 1.0)]],
    "8": [[(0.5, 0.48), (0.15, 0.35), (0.15, 0.12), (0.5, 0.0), (0.85, 0.12), (0.85, 0.35), (0.5, 0.48), (0.1, 0.65), (0.1, 0.88), (0.5, 1.0), (0.9, 0.88), (0.9, 0.65), (0.5, 0.48)]],
    "9": [[(0.95, 0.5), (0.25, 0.5), (0.0, 0.25), (0.25, 0.0), (0.75, 0.0), (1.0, 0.25), (0.9, 0.8), (0.55, 1.0), (0.15, 0.92)]],
    "-": [[(0.15, 0.5), (0.85, 0.5)]],
    "+": [[(0.5, 0.2), (0.5, 0.8)], [(0.2, 0.5), (0.8, 0.5)]],
    ".": [[(0.45, 0.92), (0.55, 0.92), (0.55, 1.0), (0.45, 1.0), (0.45, 0.92)]],
    ",": [[(0.55, 0.88), (0.4, 1.08)]],
    "!": [[(0.5, 0.0), (0.5, 0.72)], [(0.5, 0.9), (0.5, 1.0)]],
    "?": [[(0.15, 0.2), (0.45, 0.0), (0.8, 0.0), (0.95, 0.22), (0.5, 0.55), (0.5, 0.72)], [(0.5, 0.9), (0.5, 1.0)]],
    ":": [[(0.5, 0.28), (0.5, 0.36)], [(0.5, 0.78), (0.5, 0.86)]],
    "/": [[(0.1, 1.0), (0.9, 0.0)]],
    "_": [[(0.0, 1.0), (1.0, 1.0)]],
    " ": [],
}


def resample_strokes(strokes: list[Stroke], max_step: float = 0.025) -> list[Stroke]:
    """Subdivide long straight segments so 3-DOF IK traces linear paths smoothly."""
    out: list[Stroke] = []
    step_lim = max(0.004, float(max_step))
    for stroke in strokes:
        if not stroke:
            continue
        dense: Stroke = [{"x": float(stroke[0]["x"]), "y": float(stroke[0]["y"])}]
        for pt in stroke[1:]:
            x0, y0 = dense[-1]["x"], dense[-1]["y"]
            x1, y1 = float(pt["x"]), float(pt["y"])
            dist = math.hypot(x1 - x0, y1 - y0)
            if dist > step_lim:
                n_seg = int(math.ceil(dist / step_lim))
                for k in range(1, n_seg + 1):
                    t = k / n_seg
                    dense.append({"x": x0 + (x1 - x0) * t, "y": y0 + (y1 - y0) * t})
            else:
                dense.append({"x": x1, "y": y1})
        out.append(dense)
    return out


def normalize_strokes(
    strokes: Iterable[list[tuple[float, float]]],
    margin: float = 0.12,
    preserve_aspect: bool = True,
) -> list[Stroke]:
    """Fit arbitrary 2D stroke coordinates into [margin, 1 - margin]^2."""
    raw = [list(s) for s in strokes if len(s) >= 1]
    pts = [p for s in raw for p in s]
    if not pts:
        return []

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(1e-6, max_x - min_x)
    span_y = max(1e-6, max_y - min_y)
    target = 1.0 - 2.0 * margin

    if preserve_aspect:
        scale = target / max(span_x, span_y)
        off_x = margin + (target - span_x * scale) * 0.5
        off_y = margin + (target - span_y * scale) * 0.5
        sx, sy = scale, scale
    else:
        sx, sy = target / span_x, target / span_y
        off_x, off_y = margin, margin

    normalized: list[Stroke] = []
    for s in raw:
        normalized.append(
            [
                {
                    "x": round(max(0.0, min(1.0, off_x + (x - min_x) * sx)), 4),
                    "y": round(max(0.0, min(1.0, off_y + (y - min_y) * sy)), 4),
                }
                for x, y in s
            ]
        )
    return normalized


def text_to_strokes(
    text: str,
    max_cols: int = 8,
    margin: float = 0.12,
) -> list[Stroke]:
    """Compile arbitrary text into multi-stroke normalized [0..1]x[0..1] handwriting paths."""
    cleaned = text.upper()
    raw_lines = [line for line in cleaned.splitlines() if line.strip() != ""]
    if not raw_lines:
        return []

    wrapped_lines: list[str] = []
    cols = max(1, int(max_cols))
    for line in raw_lines:
        for i in range(0, len(line), cols):
            wrapped_lines.append(line[i : i + cols])

    raw_strokes: list[list[tuple[float, float]]] = []
    char_advance_x = 1.35
    line_advance_y = 1.55

    for row_idx, line in enumerate(wrapped_lines):
        y_off = row_idx * line_advance_y
        for col_idx, ch in enumerate(line):
            glyph = _GLYPHS.get(ch)
            if glyph is None:
                glyph = _GLYPHS["-"]
            x_off = col_idx * char_advance_x
            for poly in glyph:
                raw_strokes.append([(x_off + gx, y_off + gy) for gx, gy in poly])

    return resample_strokes(normalize_strokes(raw_strokes, margin=margin))


def preset_strokes(name: str) -> list[Stroke]:
    """Return built-in multi-stroke geometric shapes."""
    key = name.strip().lower()
    if key == "l":
        return resample_strokes([[{"x": 0.35, "y": 0.2}, {"x": 0.35, "y": 0.75}, {"x": 0.7, "y": 0.75}]])
    if key == "square":
        return resample_strokes([
            [
                {"x": 0.3, "y": 0.3},
                {"x": 0.7, "y": 0.3},
                {"x": 0.7, "y": 0.7},
                {"x": 0.3, "y": 0.7},
                {"x": 0.3, "y": 0.3},
            ]
        ])
    if key == "triangle":
        return resample_strokes([
            [
                {"x": 0.5, "y": 0.22},
                {"x": 0.78, "y": 0.75},
                {"x": 0.22, "y": 0.75},
                {"x": 0.5, "y": 0.22},
            ]
        ])
    if key == "circle":
        pts = [
            {
                "x": round(0.5 + 0.26 * math.cos((i / 48) * math.tau), 4),
                "y": round(0.5 + 0.26 * math.sin((i / 48) * math.tau), 4),
            }
            for i in range(49)
        ]
        return [pts]
    if key == "star":
        pts: list[tuple[float, float]] = []
        for i in range(11):
            ang = -math.pi / 2 + i * (math.pi / 5)
            rad = 0.32 if i % 2 == 0 else 0.13
            pts.append((0.5 + rad * math.cos(ang), 0.5 + rad * math.sin(ang)))
        return resample_strokes([[{"x": x, "y": y} for x, y in pts]])
    if key == "spiral":
        pts = []
        for i in range(90):
            t = i / 89.0
            ang = t * 3.0 * math.tau
            rad = 0.03 + 0.30 * t
            pts.append({"x": round(0.5 + rad * math.cos(ang), 4), "y": round(0.5 + rad * math.sin(ang), 4)})
        return [pts]
    if key == "house":
        return resample_strokes([
            [{"x": 0.25, "y": 0.45}, {"x": 0.25, "y": 0.82}, {"x": 0.75, "y": 0.82}, {"x": 0.75, "y": 0.45}],
            [{"x": 0.2, "y": 0.45}, {"x": 0.5, "y": 0.18}, {"x": 0.8, "y": 0.45}, {"x": 0.2, "y": 0.45}],
            [{"x": 0.44, "y": 0.82}, {"x": 0.44, "y": 0.6}, {"x": 0.56, "y": 0.6}, {"x": 0.56, "y": 0.82}],
        ])
    return []


_SVG_TOKEN_RE = re.compile(r"[MmLlHhVvCcQqZz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _sample_cubic(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 12,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for k in range(1, steps + 1):
        t = k / steps
        mt = 1.0 - t
        x = (mt**3) * p0[0] + 3 * (mt**2) * t * p1[0] + 3 * mt * (t**2) * p2[0] + (t**3) * p3[0]
        y = (mt**3) * p0[1] + 3 * (mt**2) * t * p1[1] + 3 * mt * (t**2) * p2[1] + (t**3) * p3[1]
        pts.append((x, y))
    return pts


def _sample_quad(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    steps: int = 10,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for k in range(1, steps + 1):
        t = k / steps
        mt = 1.0 - t
        x = (mt**2) * p0[0] + 2 * mt * t * p1[0] + (t**2) * p2[0]
        y = (mt**2) * p0[1] + 2 * mt * t * p1[1] + (t**2) * p2[1]
        pts.append((x, y))
    return pts


def parse_svg_path_d(d: str) -> list[list[tuple[float, float]]]:
    """Parse an SVG path `d` attribute into polylines."""
    tokens = _SVG_TOKEN_RE.findall(d)
    idx = 0
    cmd = ""
    curr = (0.0, 0.0)
    start = (0.0, 0.0)
    strokes: list[list[tuple[float, float]]] = []
    active: list[tuple[float, float]] = []

    def is_num(tok: str) -> bool:
        return not (len(tok) == 1 and tok.isalpha())

    def next_num() -> float:
        nonlocal idx
        val = float(tokens[idx])
        idx += 1
        return val

    while idx < len(tokens):
        if not is_num(tokens[idx]):
            cmd = tokens[idx]
            idx += 1
            if cmd in ("Z", "z"):
                if active and active[-1] != start:
                    active.append(start)
                curr = start
                continue
        if not cmd:
            break

        if cmd in ("M", "m"):
            rel = cmd == "m"
            x = next_num() + (curr[0] if rel else 0.0)
            y = next_num() + (curr[1] if rel else 0.0)
            if len(active) >= 2:
                strokes.append(active)
            curr = (x, y)
            start = curr
            active = [curr]
            cmd = "l" if rel else "L"
        elif cmd in ("L", "l"):
            rel = cmd == "l"
            x = next_num() + (curr[0] if rel else 0.0)
            y = next_num() + (curr[1] if rel else 0.0)
            curr = (x, y)
            active.append(curr)
        elif cmd in ("H", "h"):
            rel = cmd == "h"
            x = next_num() + (curr[0] if rel else 0.0)
            curr = (x, curr[1])
            active.append(curr)
        elif cmd in ("V", "v"):
            rel = cmd == "v"
            y = next_num() + (curr[1] if rel else 0.0)
            curr = (curr[0], y)
            active.append(curr)
        elif cmd in ("Q", "q"):
            rel = cmd == "q"
            cx = next_num() + (curr[0] if rel else 0.0)
            cy = next_num() + (curr[1] if rel else 0.0)
            x = next_num() + (curr[0] if rel else 0.0)
            y = next_num() + (curr[1] if rel else 0.0)
            active.extend(_sample_quad(curr, (cx, cy), (x, y)))
            curr = (x, y)
        elif cmd in ("C", "c"):
            rel = cmd == "c"
            c1x = next_num() + (curr[0] if rel else 0.0)
            c1y = next_num() + (curr[1] if rel else 0.0)
            c2x = next_num() + (curr[0] if rel else 0.0)
            c2y = next_num() + (curr[1] if rel else 0.0)
            x = next_num() + (curr[0] if rel else 0.0)
            y = next_num() + (curr[1] if rel else 0.0)
            active.extend(_sample_cubic(curr, (c1x, c1y), (c2x, c2y), (x, y)))
            curr = (x, y)
        else:
            idx += 1

    if len(active) >= 2:
        strokes.append(active)
    return strokes


def svg_to_strokes(svg_or_path: str, margin: float = 0.12) -> list[Stroke]:
    """Convert raw SVG XML or a standalone path `d` string into normalized strokes."""
    text = svg_or_path.strip()
    if not text:
        return []

    raw_strokes: list[list[tuple[float, float]]] = []
    if text.startswith("<"):
        try:
            root = ET.fromstring(text)
            for elem in root.iter():
                tag = elem.tag.split("}")[-1].lower()
                if tag == "path" and elem.attrib.get("d"):
                    raw_strokes.extend(parse_svg_path_d(elem.attrib["d"]))
        except ET.ParseError:
            return []
    else:
        raw_strokes = parse_svg_path_d(text)

    return resample_strokes(normalize_strokes(raw_strokes, margin=margin))
