"""Fase 7 — consolida H1–H4 em results/hypotheses.csv (teste pré-registrado, estatística, p ajustado, efeito, IC 95%,
veredito). Só lê arquivos de results/ gerados pelas Fases 4–5; nada é reajustado.

  python -m crossmap.stats.hypotheses
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict

import numpy as np

from crossmap.config import ROOT
from crossmap.method.conformal import clopper_pearson

RES = ROOT / "results"
B = 10000


def rows(name):
    return list(csv.DictReader(open(RES / name, encoding="utf-8")))


def boot_mean_ci(x, n=B, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(v) for v in np.percentile(bs, [2.5, 97.5])]


def h1():
    out = []
    h = rows("h1.csv")
    q = [r for r in rows("m1_queries.csv") if r["source"] == "B5_llm-granite8b__default" and r["variant"] == "scp"
         and r["run"] == "full"]
    for r in h:
        a = float(r["alpha"])
        qa = [x for x in q if abs(float(x["alpha"]) - a) < 1e-9]
        k, n = sum(x["covered"] == "True" for x in qa), len(qa)
        lo, hi = clopper_pearson(k, n)
        ok = r["coverage_ok"] == "True" and r["norms_ok"] == "True" and r["smaller_than_topk"] == "True"
        out.append({"hypothesis": "H1", "spec": f"alpha={a}", "test": "cobertura ≥ 1−α−0,02 (agregada e em ≥80% das normas)"
                    " + Wilcoxon pareado tamanho vs top-k", "estimate": float(r["coverage"]),
                    "ci_lo": lo, "ci_hi": hi, "ci_method": "Clopper-Pearson", "effect": float(r["size"]) - float(r["size_topk"]),
                    "effect_name": "Δ tamanho médio do conjunto vs top-k (candidatos)", "p": float(r["wilcoxon_p"]),
                    "p_adj": None, "criterion": f"cobertura ≥ {1 - a - 0.02:.2f}; normas OK ≥ 80%; conjunto menor",
                    "extra": f"normas OK {float(r['norms_ok_share']):.2f}", "n": n,
                    "verdict": "confirmada" if ok else "não confirmada", "source": "results/h1.csv; m1_queries.csv"})
    # Holm dentro da família H1 (Wilcoxon de eficiência nos 3 alfas)
    ps = np.array([o["p"] for o in out])
    order = np.argsort(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, ps[i] * (len(ps) - rank)))
        out[i]["p_adj"] = run
    return out


def h2():
    q = rows("m2_queries.csv")
    per = defaultdict(lambda: defaultdict(list))
    for r in q:
        per[(r["variant"], r["fold"], r["key"])]["MAP@10"].append(float(r["MAP@10"]))
        per[(r["variant"], r["fold"], r["key"])]["F1"].append(float(r["F1"]))
    out = []
    for r in rows("h2.csv"):
        v, m = r["variant"], r["metric"]
        keys = sorted({(f, k) for (vv, f, k) in per if vv == v})
        d = [np.mean(per[(v, f, k)][m]) - np.mean(per[("none", f, k)][m]) for f, k in keys]
        lo, hi = boot_mean_ci(d)
        out.append({"hypothesis": "H2", "spec": f"{v} / {m}", "test": "Wilcoxon pareado por consulta, Holm em {softr, ILP}×{MAP@10, F1}",
                    "estimate": float(r["delta"]), "ci_lo": lo, "ci_hi": hi, "ci_method": "bootstrap por consulta",
                    "effect": float(r["delta"]), "effect_name": f"Δ {m} (com − sem M2)", "p": float(r["p"]),
                    "p_adj": float(r["p_holm"]), "criterion": "as duas métricas significativas a favor do M2",
                    "extra": "", "n": int(r["n"]), "verdict": "confirmada" if r["significant"] == "True" else "não confirmada",
                    "source": "results/h2.csv; m2_queries.csv"})
    ok = all(o["verdict"] == "confirmada" for o in out if o["spec"].startswith("softr")) or \
        all(o["verdict"] == "confirmada" for o in out if o["spec"].startswith("ilp"))
    for o in out:
        o["verdict_family"] = "confirmada" if ok else "não confirmada"
    return out


def h3():
    r = rows("h3.csv")[0]
    return [{"hypothesis": "H3", "spec": f"{r['primary']} menos {r['central_best_comparator']}, célula central (5, 2)",
             "test": "menor custo em ≥70% das células + bootstrap pareado na célula central",
             "estimate": float(r["diff_mean"]), "ci_lo": float(r["diff_ci_lo"]), "ci_hi": float(r["diff_ci_hi"]),
             "ci_method": "bootstrap pareado (IC da diferença)", "effect": float(r["diff_mean"]),
             "effect_name": f"Δ custo vs {r['central_best_comparator']}", "p": None, "p_adj": None,
             "criterion": "≥ 70% das células e IC da diferença < 0", "extra": f"células vencidas {r['cells_won']}/{r['cells']}; "
             f"AURC m3p {float(r['aurc_m3p']):.2f} vs maxconf {float(r['aurc_maxconf_p']):.2f}", "n": int(r["n_test"]),
             "verdict": "confirmada" if (r["share_ok"] == "True" and r["central_significant"] == "True") else "não confirmada",
             "source": "results/h3.csv; m3_grid.csv"}]


def h4():
    out = []
    for r in rows("h4.csv"):
        expl = "__v2" in r["llm"]
        ok = float(r["MCC_llm_scap"]) >= 0.80 and float(r["ci_lo"]) >= 0.70
        out.append({"hypothesis": "H4a" + (" (exploratória)" if expl else ""), "spec": r["llm"],
                    "test": "MCC agregado nos itens com regra SCAP ≥ 0,80 e IC inferior ≥ 0,70",
                    "estimate": float(r["MCC_llm_scap"]), "ci_lo": float(r["ci_lo"]), "ci_hi": float(r["ci_hi"]),
                    "ci_method": "bootstrap por instância (desvio D5: pré-registro dizia por host; só há 5 hosts)",
                    "effect": float(r["MCC_llm_scap"]) - float(r["MCC_oscap"]), "effect_name": "Δ MCC vs OpenSCAP",
                    "p": None, "p_adj": None, "criterion": "MCC ≥ 0,80; IC inferior ≥ 0,70", "extra": "",
                    "n": 1260, "verdict": ("exploratória: " if expl else "") + ("confirmada" if ok else "não confirmada"),
                    "source": "results/h4.csv; evidence.csv"})
    return out


def main():
    allr = h1() + h2() + h3() + h4()
    with (RES / "hypotheses.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in allr for k in r)))
        w.writeheader()
        for r in allr:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else ("" if v is None else v)) for k, v in r.items()})
    print(json.dumps([{k: r[k] for k in ("hypothesis", "spec", "estimate", "verdict")} for r in allr], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
