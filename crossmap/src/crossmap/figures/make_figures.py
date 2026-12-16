"""Fase 7/8 — figuras finais do artigo, só a partir de results/, no padrão de figures/STYLE.md.

  python -m crossmap.figures.make_figures  -> figures/*.pdf + results/figures_manifest.json
"""
from __future__ import annotations

import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from crossmap.config import ROOT
from crossmap.figures import style as S

RES, FIG = ROOT / "results", ROOT / "figures"
S.apply()


def rows(name):
    return list(csv.DictReader(open(RES / name, encoding="utf-8")))


def save(fig, name, report, data, width):
    FIG.mkdir(exist_ok=True)
    hits = S.text_overlaps(fig)
    over = S.data_overlaps(fig)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    report[name] = {"width_mm": round(width / S.MM, 1), "text_overlaps": hits, "legend_or_text_over_data": over,
                    "data": data}


def fig_coverage(report):
    r = [x for x in rows("m1_by_norm.csv") if x["source"] == "B5_llm-granite8b__default" and x["variant"] == "scp"]
    norms = sorted({x["norm"] for x in r})
    fig, ax = plt.subplots(figsize=(S.DOUBLE, 55 * S.MM))
    w, data = 0.24, {}
    for i, a in enumerate(["0.05", "0.1", "0.2"]):
        xs = np.arange(len(norms)) + (i - 1) * w
        sel = [next(v for v in r if v["norm"] == n and float(v["alpha"]) == float(a)) for n in norms]
        ys = np.array([float(v["covered_all"]) for v in sel])
        lo, hi = np.array([float(v["cp_lo"]) for v in sel]), np.array([float(v["cp_hi"]) for v in sel])
        ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt=S.MARK[i], ms=3.5, color=S.C[i], lw=1.0,
                    label=rf"$\alpha$ = {float(a):.2f} (target {1 - float(a):.2f})")
        ax.hlines(1 - float(a), -0.5, len(norms) - 0.5, colors=S.C[i], linestyles=(0, (3, 2)), lw=0.8)
        data[a] = dict(zip(norms, ys.round(3).tolist()))
    ax.set_xlim(-0.5, len(norms) - 0.5)
    ax.set_xticks(np.arange(len(norms)), norms)
    ax.set_ylabel("Query-level coverage")
    ax.set_ylim(0.3, 1.03)
    ax.minorticks_on()
    ax.tick_params(axis="x", which="minor", bottom=False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=3,
               title="Dashed lines: target coverage", title_fontsize=7)
    save(fig, "fig_coverage_by_norm", report, data, S.DOUBLE)


def fig_risk_coverage(report):
    rc = rows("m3_risk_coverage.csv")
    h = rows("h3.csv")[0]
    fig, ax = plt.subplots(figsize=(S.SINGLE, 62 * S.MM))
    data = {}
    for i, (pol, lab, aurc) in enumerate([("m3p", "M3 (expected cost)", h["aurc_m3p"]),
                                         ("maxconf_p", "Max. confidence", h["aurc_maxconf_p"])]):
        pts = sorted((float(x["coverage"]), float(x["risk"])) for x in rc if x["policy"] == pol)
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=S.C[i], lw=1.5, ls="-" if i == 0 else (0, (4, 2)),
                label=f"{lab}, AURC {float(aurc):.2f}")
        data[pol] = {"n": len(xs), "risk_at_full": round(ys[-1], 3), "aurc": float(aurc)}
    ax.set_xlabel("Coverage (share decided automatically)")
    ax.set_ylabel("Mean cost per query")
    ax.set_xlim(-0.04, 1.0)
    ax.set_ylim(0, None)
    ax.minorticks_on()
    fig.suptitle("(a) Risk-coverage, central cell", fontsize=8.5)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=1)
    save(fig, "fig_risk_coverage", report, data, S.SINGLE)


def fig_cost_grid(report):
    g = rows("m3_grid.csv")
    rfn = sorted({float(x["r_fn"]) for x in g})
    rfp = sorted({float(x["r_fp"]) for x in g})
    M = np.zeros((len(rfn), len(rfp)))
    for x in g:
        best = min(float(x[k]) for k in x if k.startswith("cost_") and k.endswith("_p") and k != "cost_human_p")
        M[rfn.index(float(x["r_fn"])), rfp.index(float(x["r_fp"]))] = float(x["cost_m3pk"]) - best
    lim = float(np.abs(M).max())
    fig, ax = plt.subplots(figsize=(S.SINGLE, 62 * S.MM))
    cmap = LinearSegmentedColormap.from_list("div", [S.C[0], "#f2f2f2", S.C[1]])
    im = ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, origin="lower", aspect="auto")
    for i in range(len(rfn)):
        for j in range(len(rfp)):
            ax.text(j, i, f"{M[i, j]:+.2f}".replace("-", "\u2212"), ha="center", va="center", fontsize=6.5, color=S.INK)
    ax.add_patch(plt.Rectangle((rfp.index(2.0) - 0.5, rfn.index(5.0) - 0.5), 1, 1, fill=False, ec=S.INK, lw=1.0))
    ax.set_xticks(range(len(rfp)), [f"{v:g}" for v in rfp])
    ax.set_yticks(range(len(rfn)), [f"{v:g}" for v in rfn])
    ax.set_xlabel(r"$c_{FP}/c_{rev}$")
    ax.set_ylabel(r"$c_{FN}/c_{rev}$")
    ax.grid(False)
    fig.suptitle("(b) M3 minus best comparator", fontsize=8.5)
    cb = fig.colorbar(im, ax=ax, location="top", shrink=0.8, pad=0.03, aspect=30)
    cb.set_label("Cost per query (negative favours M3)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7, direction="in")
    cb.outline.set_linewidth(0.4)
    save(fig, "fig_cost_grid", report, {"min": round(float(M.min()), 3), "max": round(float(M.max()), 3),
                                        "cells_m3_le_best": int((M <= 1e-9).sum())}, S.SINGLE)


def fig_ablation(report):
    a = [x for x in rows("ablation.csv") if x["source"] == "granite_grafo"]
    order = ["so_baseline", "sem_M2", "sem_M3", "sem_M1", "completo", "controle_percentil"]
    lab = {"so_baseline": "Baseline only", "sem_M2": "Without M2", "sem_M3": "Without M3", "sem_M1": "Without M1",
           "completo": "Full system", "controle_percentil": "Percentile control\n(exploratory)"}
    a = sorted(a, key=lambda x: order.index(x["variant"]))
    ys = np.array([float(x["cost"]) for x in a])
    lo = np.array([float(x["cost"]) + float(x["ci_lo"]) - float(x["d_cost_vs_baseline"]) if x["ci_lo"] else np.nan for x in a])
    hi = np.array([float(x["cost"]) + float(x["ci_hi"]) - float(x["d_cost_vs_baseline"]) if x["ci_hi"] else np.nan for x in a])
    fig, ax = plt.subplots(figsize=(S.DOUBLE, 52 * S.MM))
    cols = [S.C[1] if x["variant"] == "controle_percentil" else S.C[0] for x in a]
    ax.barh(range(len(a)), ys, color=cols, height=0.62, edgecolor="white", linewidth=1.5)
    ok = ~np.isnan(lo)
    ax.errorbar(ys[ok], np.arange(len(a))[ok], xerr=[ys[ok] - lo[ok], hi[ok] - ys[ok]], fmt="none", ecolor=S.INK, lw=0.8)
    for i, y in enumerate(ys):
        ax.text((hi[i] if ok[i] else y) + 0.3, i, f"{y:.1f}", va="center", fontsize=7, color=S.INK)
    ax.set_yticks(range(len(a)), [lab[x["variant"]] for x in a])
    ax.invert_yaxis()
    ax.set_xlabel("Mean cost per query (central cell)")
    ax.set_xlim(0, max(ys) * 1.18)
    ax.grid(axis="x", visible=True)
    ax.grid(axis="y", visible=False)
    save(fig, "fig_ablation", report, {x["variant"]: round(float(x["cost"]), 3) for x in a}, S.DOUBLE)


def fig_evidence(report):
    e = rows("evidence.csv")
    llms = [("granite8b", "Granite\nv1"), ("qwen7b", "Qwen\nv1"), ("granite8b__v2", "Granite\nv2*"), ("qwen7b__v2", "Qwen\nv2*")]
    fig, axs = plt.subplots(1, 2, figsize=(S.DOUBLE, 60 * S.MM), sharey=True)
    data = {}
    for ax, subset, title in ((axs[0], "com_scap", "(a) Checks with an SCAP rule (n = 1260)"),
                              (axs[1], "sem_scap", "(b) HPC checks without an SCAP rule (n = 135)")):
        meth = ["llm", "hybrid_m3"] if subset == "sem_scap" else ["llm"]
        for i, (m, _) in enumerate(llms):
            for j, mm in enumerate(meth):
                x = next(r for r in e if r["llm"] == m and r["subset"] == subset and r["method"] == mm)
                y, lo, hi = float(x["MCC"]), float(x["MCC_lo"]), float(x["MCC_hi"])
                xp = i + (j - 0.5 * (len(meth) - 1)) * 0.28
                ax.errorbar([xp], [y], yerr=[[y - lo], [hi - y]], fmt=S.MARK[j], ms=4, color=S.C[j], lw=1.0,
                            label=("LLM judge" if mm == "llm" else "Hybrid + M3 deferral") if i == 0 else None)
                data[f"{subset}/{m}/{mm}"] = round(y, 3)
        if subset == "com_scap":
            osc = float(next(r for r in e if r["llm"] == "granite8b" and r["subset"] == "com_scap" and r["method"] == "oscap")["MCC"])
            ax.axhline(osc, color=S.INK2, lw=0.9, ls=(0, (4, 2)), label=f"OpenSCAP ({osc:.2f})")
            data["oscap"] = round(osc, 3)
        ax.axhline(0.8, color=S.C[3], lw=1.0, ls=(0, (1, 1.2)), label="H4 criterion (0.80)" if subset == "com_scap" else None)
        ax.set_xticks(range(len(llms)), [l for _, l in llms])
        ax.set_xlim(-0.5, 3.5)
        ax.set_title(title)
        ax.tick_params(axis="x", which="both", bottom=False)
    axs[0].set_ylabel("MCC (95% CI)")
    axs[0].set_ylim(0, 1.05)
    axs[0].minorticks_on()
    axs[0].tick_params(axis="x", which="minor", bottom=False)
    hs, ls = [], []
    for ax in axs:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in ls:
                hs.append(h); ls.append(l)
    order = [ls.index(k) for k in ("LLM judge", "Hybrid + M3 deferral") if k in ls] + \
            [i for i, k in enumerate(ls) if k not in ("LLM judge", "Hybrid + M3 deferral")]
    fig.legend([hs[i] for i in order], [ls[i] for i in order], loc="outside upper center", ncol=4)
    save(fig, "fig_evidence_mcc", report, data, S.DOUBLE)


def main():
    report = {}
    for f in (fig_coverage, fig_risk_coverage, fig_cost_grid, fig_ablation, fig_evidence):
        f(report)
    (RES / "figures_manifest.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps({k: [v["width_mm"], v["text_overlaps"]] for k, v in report.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
