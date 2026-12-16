"""Fase 7 — robustez à redação do prompt: o B4 Granite (prompt v1) e as paráfrases p1–p5, mesmas consultas e pool.

Métricas como nos baselines: por consulta (média de 5 seeds de desempate), média por fold e média dos folds (macro).
Dispersão entre as redações disponíveis (amplitude e desvio-padrão) e correlação de Spearman dos escores por par.

  python -m crossmap.stats.paraphrases -> results/stats_paraphrases.csv
"""
from __future__ import annotations

import csv
import json

import numpy as np
from scipy.stats import spearmanr

from crossmap.config import ROOT, load_config
from crossmap.eval.compare import per_query
from crossmap.eval.data import load_bench, preds_dir
from crossmap.eval.run_eval import load_preds

RES = ROOT / "results"


def main():
    cfg = load_config()
    bench = load_bench()
    qindex = {k: i for i, k in enumerate(sorted(bench.queries))}
    runs = {"v1": preds_dir() / "B4_llm-granite8b__default.csv"}
    for i in range(1, 6):
        p = RES / "robustness" / f"B4_llm-granite8b__p{i}.csv"
        if p.exists():
            runs[f"p{i}"] = p
    scores = {n: load_preds(p)[0] for n, p in runs.items()}
    rows = []
    for n, sc in scores.items():
        per_fold = []
        for f in bench.folds:
            pq = per_query(bench, sc, f["test"], cfg["seeds"], qindex)
            per_fold.append(np.mean(list(pq.values()), axis=0))
        m = np.mean(per_fold, axis=0)                    # [MAP@10, P@1]
        pairs = [(k, c) for k in scores["v1"] for c in scores["v1"][k] if c in sc.get(k, {}) and scores["v1"][k][c] > -500]
        rho = spearmanr([scores["v1"][k][c] for k, c in pairs], [sc[k][c] for k, c in pairs]).statistic if n != "v1" else 1.0
        man = RES / "robustness" / "runs" / f"B4_llm-granite8b__{n}.json"
        mass = json.loads(man.read_text())["option_mass"]["mean"] if man.exists() else ""
        rows.append({"prompt": n, "MAP@10": float(m[0]), "P@1": float(m[1]), "spearman_vs_v1": float(rho),
                     "option_mass_mean": mass})
    maps = np.array([r["MAP@10"] for r in rows])
    p1s = np.array([r["P@1"] for r in rows])
    rows.append({"prompt": f"dispersão ({len(maps)} redações)", "MAP@10": float(maps.max() - maps.min()),
                 "P@1": float(p1s.max() - p1s.min()), "spearman_vs_v1": "",
                 "option_mass_mean": f"dp MAP@10 {maps.std(ddof=1) if len(maps) > 1 else 0:.4f}; dp P@1 {p1s.std(ddof=1) if len(p1s) > 1 else 0:.4f}"})
    with (RES / "stats_paraphrases.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
