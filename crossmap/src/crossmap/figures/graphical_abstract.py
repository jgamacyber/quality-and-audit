"""Passo 8.9 - resumo gráfico (13 x 5 cm, legível nesse tamanho), só com números lidos de results/.

  python -m crossmap.figures.graphical_abstract -> figures/graphical_abstract.{pdf,png}, results/graphical_abstract.json

Conferência sem abrir a imagem: colisões de texto (style.text_overlaps) e textos dentro da área da figura.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from crossmap.figures import style as S

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results"
W_MM, H_MM = 130.0, 50.0


def rows(name):
    with open(RES / name, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def numbers():
    h = rows("hypotheses.csv")
    cov = {r["spec"]: float(r["estimate"]) for r in h if r["hypothesis"] == "H1"}
    ev = {(r["llm"], r["subset"], r["method"]): float(r["MCC"]) for r in rows("evidence.csv")}
    cr = rows("stats_cost_ratio.csv")
    sav = [float(r["saving_vs_human"]) for r in cr]
    return {"cov95": cov["alpha=0.05"], "cov90": cov["alpha=0.1"],
            "mcc_oscap": ev[("granite8b", "com_scap", "oscap")], "mcc_llm": ev[("granite8b", "com_scap", "llm")],
            "sav_lo": min(sav), "sav_hi": max(sav)}


def box(ax, x, y, w, h, title, lines, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", lw=0.8,
                                ec=color, fc=color + "14"))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=8, fontweight="bold", color=S.INK)
    ax.text(x + w / 2, y + h - 7.6, "\n".join(lines), ha="center", va="top", fontsize=7, color=S.INK,
            linespacing=1.25)


def arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=7, lw=0.9, color=S.INK2))


def main():
    S.apply()
    plt.rcParams["figure.constrained_layout.use"] = False
    n = numbers()
    fig = plt.figure(figsize=(W_MM * S.MM, H_MM * S.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_MM)
    ax.set_ylim(0, H_MM)
    ax.axis("off")

    bw, bh, y0, x0 = 21.5, 25.0, 17.0, 2.0
    gap = (W_MM - 2 * x0 - 5 * bw) / 4
    blue, orange, green, gold = S.C
    specs = [
        ("Requirement", ["of standard A", "+ candidates", "in standard B"], S.INK2),
        ("Local LLM", ["scores each", "candidate", "(no data leaves)"], blue),
        ("Conformal set", ["bounds missed", "official links", "on unseen pairs"], blue),
        ("Deferral", ["accept, reject", "or send to the", "auditor by cost"], orange),
        ("Evidence", ["OpenSCAP leads;", "LLM covers checks", "without a rule"], green),
    ]
    xs = [x0 + i * (bw + gap) for i in range(len(specs))]
    for x, (t, ls, c) in zip(xs, specs):
        box(ax, x, y0, bw, bh, t, ls, c)
    for i in range(len(xs) - 1):
        arrow(ax, xs[i] + bw + 0.4, xs[i + 1] - 0.4, y0 + bh / 2)

    ax.text(W_MM / 2, H_MM - 2.0, "Conformal crosswalks between security standards", ha="center", va="top",
            fontsize=8.5, fontweight="bold", color=S.INK)
    res = [
        (xs[2] + bw / 2, f"Coverage {n['cov95']:.3f} / {n['cov90']:.3f}\nat targets 0.95 / 0.90", blue),
        (xs[3] + bw / 2, f"Cost {100 * (1 - n['sav_hi']):.0f}-{100 * (1 - n['sav_lo']):.0f}% of\nfull human review", orange),
        (xs[4] + bw / 2, f"MCC: OpenSCAP {n['mcc_oscap']:.2f},\nLLM alone {n['mcc_llm']:.2f}", green),
    ]
    for x, t, c in res:
        ax.text(x, y0 - 2.0, t, ha="center", va="top", fontsize=7, color=c, linespacing=1.2)
    ax.text(xs[0] + bw / 2, y0 - 2.0, "533 requirements\n14 standards", ha="center", va="top", fontsize=7,
            color=S.INK2, linespacing=1.2)
    ax.text(xs[1] + bw / 2, y0 - 2.0, "pairs held out of\ncalibration", ha="center", va="top", fontsize=7,
            color=S.INK2, linespacing=1.2)

    hits = S.text_overlaps(fig)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fw, fh = fig.bbox.width, fig.bbox.height
    out = [t.get_text()[:25] for t in fig.findobj(plt.Text) if t.get_text().strip()
           and not (lambda b: b.x0 >= -0.5 and b.y0 >= -0.5 and b.x1 <= fw + 0.5 and b.y1 <= fh + 0.5)(t.get_window_extent(r))]
    dst = ROOT / "figures"
    fig.savefig(dst / "graphical_abstract.pdf")
    fig.savefig(dst / "graphical_abstract.png", dpi=600)
    plt.close(fig)
    rep = {"size_mm": [W_MM, H_MM], "png_px": [round(W_MM / 25.4 * 600), round(H_MM / 25.4 * 600)],
           "text_overlaps": hits, "text_outside": out, "numbers": n}
    (RES / "graphical_abstract.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
