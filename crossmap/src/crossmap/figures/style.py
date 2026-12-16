"""Estilo único das figuras (figures/STYLE.md): larguras Elsevier, STIX, paleta validada, tinta e grade."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MM = 1 / 25.4
# EAAI exige coluna única: elsarticle preprint 12pt, \textwidth = 390 pt (137,6 mm).
# DOUBLE = largura total do texto; SINGLE = meia largura para dois painéis lado a lado (12 pt de espaço entre eles).
TEXTW_PT, GAP_PT = 390, 12
DOUBLE = TEXTW_PT / 72.27          # pt do TeX (1/72,27 pol.), não bp
SINGLE = (TEXTW_PT - GAP_PT) / 2 / 72.27
ONEHALF = (SINGLE + DOUBLE) / 2
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARK = ["o", "s", "^", "D"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def apply():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "xtick.minor.width": 0.5, "ytick.minor.width": 0.5, "legend.handlelength": 1.8, "legend.columnspacing": 1.4,
        "axes.titlelocation": "center", "axes.titlepad": 4,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False, "lines.linewidth": 1.5,
        "errorbar.capsize": 2, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
        "figure.constrained_layout.use": True, "axes.formatter.use_mathtext": True})


def text_overlaps(fig):
    """Pares de textos visíveis cujas caixas se sobrepõem (conferência de colisão sem abrir a imagem)."""
    from matplotlib.text import Text
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = t.get_window_extent(r)
        if bb.width > 0 and bb.height > 0:
            boxes.append((t.get_text().replace("\n", " ")[:30], bb))
    hits = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            ov = max(0, min(a.x1, b.x1) - max(a.x0, b.x0)) * max(0, min(a.y1, b.y1) - max(a.y0, b.y0))
            if ov > 0.15 * min(a.width * a.height, b.width * b.height):
                hits.append((boxes[i][0], boxes[j][0]))
    return hits


def _data_boxes_and_points(ax, renderer):
    """Pontos (amostrados ao longo de linhas e segmentos) e retângulos de dados de um eixo, em pixels."""
    import numpy as np
    from matplotlib.collections import LineCollection, PathCollection, PolyCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    pts, rects = [], []

    def add_path(xy):
        xy = np.asarray(xy, float)
        xy = xy[np.isfinite(xy).all(axis=1)]
        if len(xy) == 1:
            pts.append(xy)
        for a, b in zip(xy[:-1], xy[1:]):
            n = max(2, int(np.hypot(*(b - a)) / 1.5))
            pts.append(a + (b - a) * np.linspace(0, 1, n)[:, None])

    for ln in ax.get_lines():
        if not ln.get_visible() or ln.get_label() == "_nolegend_grid":
            continue
        xy = ln.get_transform().transform(ln.get_xydata())
        if ln.get_linestyle() in ("None", "", " ") or len(xy) == 1:
            ms = ln.get_markersize() * renderer.points_to_pixels(1) / 2
            for p in xy:
                if np.isfinite(p).all():
                    rects.append((p[0] - ms, p[1] - ms, p[0] + ms, p[1] + ms))
        else:
            add_path(xy)
    for col in ax.collections:
        if not col.get_visible():
            continue
        if isinstance(col, LineCollection):
            for seg in col.get_segments():
                add_path(col.get_transform().transform(seg))
        elif isinstance(col, PathCollection):
            off = col.get_offset_transform().transform(col.get_offsets())
            for p in off:
                rects.append((p[0] - 2, p[1] - 2, p[0] + 2, p[1] + 2))
        elif isinstance(col, PolyCollection):
            for pth in col.get_paths():
                bb = pth.transformed(col.get_transform()).get_extents()
                rects.append((bb.x0, bb.y0, bb.x1, bb.y1))
    for p in ax.patches:
        if isinstance(p, Rectangle) and p.get_visible() and p.get_fill():
            bb = p.get_window_extent(renderer)
            rects.append((bb.x0, bb.y0, bb.x1, bb.y1))
    import numpy as np  # noqa: F811
    P = np.vstack(pts) if pts else np.zeros((0, 2))
    return P, rects


def data_overlaps(fig, ignore_axes=()):
    """Legendas e textos que cobrem dados (linhas, marcadores, barras, barras de erro). Sem abrir a imagem."""
    from matplotlib.text import Text
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    hits = []
    for ax in fig.axes:
        if ax in ignore_axes or not ax.get_visible():
            continue
        P, rects = _data_boxes_and_points(ax, r)
        boxes = []
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            boxes.append(("legend", leg.get_window_extent(r)))
        for t in ax.texts:
            if t.get_visible() and t.get_text().strip():
                boxes.append((t.get_text().replace("\n", " ")[:25], t.get_window_extent(r)))
        for name, bb in boxes:
            inside = ((P[:, 0] > bb.x0) & (P[:, 0] < bb.x1) & (P[:, 1] > bb.y0) & (P[:, 1] < bb.y1)).any() if len(P) else False
            over = any(min(bb.x1, x1) - max(bb.x0, x0) > 0.5 and min(bb.y1, y1) - max(bb.y0, y0) > 0.5
                       for x0, y0, x1, y1 in rects)
            if inside or over:
                hits.append(name)
    return hits
