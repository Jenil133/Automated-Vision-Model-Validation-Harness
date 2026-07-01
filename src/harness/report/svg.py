"""Dependency-free SVG chart primitives — pure string builders.
Every text node is escaped here, which is what makes `| safe` acceptable for this
module's output (and ONLY this module's output) in the Jinja2 templates."""
from __future__ import annotations

_MARGIN_L, _MARGIN_R, _MARGIN_T, _MARGIN_B = 52, 16, 30, 34
_GRIDLINES = 4


def _esc(s: str) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def _y_scale(values: list[float], height: int) -> tuple[float, float, float, float]:
    """Returns (lo, hi, y0, yspan) with 8% padding; flat series get a ±1 band."""
    lo, hi = min(values), max(values)
    if lo == hi:
        lo, hi = lo - 1.0, hi + 1.0
    pad = (hi - lo) * 0.08
    lo, hi = lo - pad, hi + pad
    y0 = _MARGIN_T
    yspan = height - _MARGIN_T - _MARGIN_B
    return lo, hi, y0, yspan


def _thin(labels: list[str], keep: int) -> list[str]:
    if len(labels) <= keep:
        return labels
    step = (len(labels) - 1) / (keep - 1)
    picks = {round(i * step) for i in range(keep)}
    return [lab if i in picks else "" for i, lab in enumerate(labels)]


def line_chart(values: list[float], labels: list[str], *, width: int = 720,
               height: int = 220, title: str = "",
               point_colors: list[str] | None = None) -> str:
    if not values:
        return f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg"></svg>'
    lo, hi, y0, yspan = _y_scale(values, height)
    xspan = width - _MARGIN_L - _MARGIN_R

    def x(i: int) -> float:
        return _MARGIN_L + (xspan * i / max(len(values) - 1, 1))

    def y(v: float) -> float:
        return y0 + yspan * (1 - (v - lo) / (hi - lo))

    parts = [f'<svg width="{width}" height="{height}" '
             f'xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="11">']
    if title:
        parts.append(f'<text x="{_MARGIN_L}" y="18" font-size="13" '
                     f'font-weight="600">{_esc(title)}</text>')
    for g in range(_GRIDLINES + 1):
        gv = lo + (hi - lo) * g / _GRIDLINES
        gy = y(gv)
        parts.append(f'<line x1="{_MARGIN_L}" y1="{gy:.1f}" x2="{width - _MARGIN_R}" '
                     f'y2="{gy:.1f}" stroke="#ddd" stroke-width="1"/>')
        parts.append(f'<text x="{_MARGIN_L - 6}" y="{gy + 4:.1f}" '
                     f'text-anchor="end" fill="#666">{gv:.3g}</text>')
    pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(values))
    parts.append(f'<polyline points="{pts}" fill="none" stroke="#2563eb" stroke-width="2"/>')
    for i, v in enumerate(values):
        color = point_colors[i] if point_colors and i < len(point_colors) else "#2563eb"
        parts.append(f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="4" fill="{_esc(color)}"/>')
    for i, lab in enumerate(_thin(labels, 10)):
        if lab:
            parts.append(f'<text x="{x(i):.1f}" y="{height - 10}" text-anchor="middle" '
                         f'fill="#666">{_esc(lab)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def bar_chart(labels: list[str], values: list[float], *, width: int = 720,
              height: int = 220, title: str = "") -> str:
    if not values:
        return f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg"></svg>'
    hi = max(max(values), 1e-9)
    xspan = width - _MARGIN_L - _MARGIN_R
    yspan = height - _MARGIN_T - _MARGIN_B
    n = len(values)
    slot = xspan / n
    bar_w = slot * 0.7

    parts = [f'<svg width="{width}" height="{height}" '
             f'xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="11">']
    if title:
        parts.append(f'<text x="{_MARGIN_L}" y="18" font-size="13" '
                     f'font-weight="600">{_esc(title)}</text>')
    for i, v in enumerate(values):
        h = yspan * v / hi
        bx = _MARGIN_L + slot * i + (slot - bar_w) / 2
        by = _MARGIN_T + yspan - h
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" '
                     f'height="{h:.1f}" fill="#2563eb"/>')
        parts.append(f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" '
                     f'text-anchor="middle" fill="#333">{v:.4g}</text>')
    for i, lab in enumerate(_thin(labels, 12)):
        if lab:
            cx = _MARGIN_L + slot * i + slot / 2
            parts.append(f'<text x="{cx:.1f}" y="{height - 10}" text-anchor="middle" '
                         f'fill="#666">{_esc(lab)}</text>')
    parts.append("</svg>")
    return "".join(parts)
