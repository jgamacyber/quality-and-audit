"""Passo 8.10 - Figura 1 (arquitetura), no mesmo estilo das demais figuras (figures/STYLE.md).

  python -m crossmap.figures.architecture -> figures/fig_architecture.pdf, results/fig_architecture.json

Só números já reportados no método (pool de 24,4 candidatos, top-20 de dois recuperadores). Conferência por código:
cada texto cabe na sua caixa, nenhum texto se sobrepõe e nada sai da área da figura.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from crossmap.config import ROOT
from crossmap.figures import style as S

W_MM, H_MM = S.DOUBLE / S.MM, 74.0


def main():
    S.apply()
    plt.rcParams["figure.constrained_layout.use"] = False
    fig = plt.figure(figsize=(S.DOUBLE, H_MM * S.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_MM)
    ax.set_ylim(0, H_MM)
    ax.axis("off")
    blue, orange, green, gold = S.C
    boxes = {}

    def box(key, x, y, w, h, title, body, color, fill=True):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", lw=0.8, ec=color,
                                    fc=(color + "14") if fill else "white"))
        t1 = ax.text(x + w / 2, (y + h - 1.6) if body else (y + h / 2), title, ha="center",
                     va="top" if body else "center", fontsize=7.5, fontweight="bold", color=S.INK, linespacing=1.1)
        t2 = ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=6.8, color=S.INK,
                     linespacing=1.2) if body else None
        boxes[key] = (x, y, w, h, [t for t in (t1, t2) if t is not None])

    def arrow(p0, p1, color=S.INK2, ls="-"):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=6.5, lw=0.8, color=color,
                                     linestyle=ls, shrinkA=0, shrinkB=0))

    def band(y, h, label, lx=2.6):
        ax.add_patch(FancyBboxPatch((1.0, y), W_MM - 2.0, h, boxstyle="round,pad=0,rounding_size=1.5", lw=0.5,
                                    ec=S.GRID, fc="#fafafa"))
        ax.text(lx, y + h - 1.4, label, ha="left", va="top", fontsize=7.5, color=S.INK2, fontstyle="italic")

    # faixa 1: mapeamento entre normas
    band(38.5, 34.5, "Crosswalk mapping")
    y1, h1, w = 42.0, 21.5, 19.6
    gap = (W_MM - 4.0 - 6 * w) / 5
    xs = [2.0 + i * (w + gap) for i in range(6)]
    box("in", xs[0], y1, w, h1, "Query", "requirement a\nof standard A;\ncandidates in\nstandard B", S.INK2)
    box("pool", xs[1], y1, w, h1, "Candidate pool", "union of top-20\nfrom two dense\nretrievers", S.INK2)
    box("llm", xs[2], y1, w, h1, "Local LLM", "log-odds of\n\"yes\" vs \"no\"\nper candidate", blue)
    box("m2", xs[3], y1, w, h1, "M2", "reconciliation\nover the graph\nof standards", blue)
    box("m1", xs[4], y1, w, h1, "M1", "conformal set\nwith coverage\nguarantee", blue)
    box("m3", xs[5], y1, w, h1, "M3", "calibrated p;\naccept, reject\nor defer by cost", orange)
    for a, b in zip(["in", "pool", "llm", "m2", "m1"], ["pool", "llm", "m2", "m1", "m3"]):
        xa, ya, wa, ha, _ = boxes[a]
        xb = boxes[b][0]
        arrow((xa + wa + 0.3, ya + ha / 2), (xb - 0.3, ya + ha / 2))

    # faixa 2: verificação de evidência
    band(1.0, 31.0, "Evidence verification", lx=16.0)
    y2, h2 = 5.0, 20.0
    box("ctl", xs[0], y2, w, h2, "Technical\ncontrol", None, S.INK2)
    box("hosts", xs[1], y2, w, h2, "Hosts", "hardened Ubuntu\nand HPC cluster\n(testbed)", S.INK2)
    box("oscap", xs[2] + 2.0, y2 + h2 / 2 + 0.6, 2 * w + gap - 4.0, h2 / 2 - 0.6, "OpenSCAP (SCAP rule exists)",
        None, green)
    box("judge", xs[2] + 2.0, y2, 2 * w + gap - 4.0, h2 / 2 - 0.6, "Local LLM judge (no rule)", None, green)
    box("m3e", xs[4] + 3.0, y2, w - 3.0, h2, "M3", "defer uncertain\nverdicts", orange)
    box("out", xs[5], y2, w, h2, "Auditor", "reviews deferred\nlinks and\nverdicts", S.INK2, fill=False)
    # ligações: M3 aceita (linha cheia, para o controle técnico) ou defere (tracejada, para o auditor)
    xm3, ym3, wm3, hm3, _ = boxes["m3"]
    xo, yo, wo, ho, _ = boxes["out"]
    xc, yc, wc, hc, _ = boxes["ctl"]
    ylane = 34.8
    xa = xm3 + wm3 * 0.30
    ax.plot([xa, xa, xc + wc / 2], [ym3 - 0.3, ylane, ylane], color=S.INK2, lw=0.8, solid_capstyle="butt")
    arrow((xc + wc / 2, ylane), (xc + wc / 2, yc + hc + 0.3))
    ax.text(xc + wc / 2 + 25.0, ylane + 0.4, "accepted links", ha="left", va="bottom", fontsize=6.8, color=S.INK2)
    xd = xm3 + wm3 * 0.70
    arrow((xd, ym3 - 0.3), (xd, yo + ho + 0.3), color=orange, ls=(0, (3, 2)))
    ax.text(xd - 1.0, 29.0, "deferred", ha="right", va="center", fontsize=6.8, color=orange)
    xh, yh, wh, hh, _ = boxes["hosts"]
    arrow((xc + wc + 0.3, yc + hc / 2), (xh - 0.3, yh + hh / 2))
    xs_, ys_, ws_, hs_, _ = boxes["oscap"]
    xj, yj, wj, hj, _ = boxes["judge"]
    arrow((xh + wh + 0.3, yh + hh / 2 + 3.0), (xs_ - 0.3, ys_ + hs_ / 2))
    arrow((xh + wh + 0.3, yh + hh / 2 - 3.0), (xj - 0.3, yj + hj / 2))
    xe, ye, we, he, _ = boxes["m3e"]
    arrow((xj + wj + 0.3, yj + hj / 2), (xe - 0.3, yj + hj / 2))
    arrow((xs_ + ws_ + 0.3, ys_ + hs_ / 2), (xo - 0.3, ys_ + hs_ / 2))
    arrow((xe + we + 0.3, ye + he / 2 - 4.0), (xo - 0.3, ye + he / 2 - 4.0))

    # conferências (sem abrir a imagem)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    not_fit = []
    for k, (x, y, w_, h_, ts) in boxes.items():
        for t in ts:
            bb = inv.transform(t.get_window_extent(r))
            if bb[0][0] < x + 0.6 or bb[1][0] > x + w_ - 0.6 or bb[0][1] < y + 0.4 or bb[1][1] > y + h_ - 0.4:
                not_fit.append((k, t.get_text()[:20]))
    hits = S.text_overlaps(fig)
    fw, fh = fig.bbox.width, fig.bbox.height
    out = [t.get_text()[:20] for t in fig.findobj(plt.Text) if t.get_text().strip() and not (
        lambda b: b.x0 >= -0.5 and b.y0 >= -0.5 and b.x1 <= fw + 0.5 and b.y1 <= fh + 0.5)(t.get_window_extent(r))]
    fig.savefig(ROOT / "figures" / "fig_architecture.pdf")
    plt.close(fig)
    rep = {"size_mm": [round(W_MM, 1), H_MM], "text_not_in_box": not_fit, "text_overlaps": hits, "text_outside": out}
    (ROOT / "results" / "fig_architecture.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
