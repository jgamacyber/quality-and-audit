"""Fase 7 — análise de erros do melhor sistema de ranking (B5 Granite few-shot), por regras explícitas e reprodutíveis.

Erros: falso negativo = positivo do gabarito fora do top-10; falso positivo = top-1 que não é positivo.
Amostra de 50 + 50 com seed fixa. Categorias (primeira regra que casar), sem julgamento manual; a validação humana
de uma subamostra fica com a avaliação por especialistas (annotation/avaliacao_especialistas.md).

  python -m crossmap.stats.errors -> results/error_analysis.csv, results/error_summary.csv
"""
from __future__ import annotations

import csv
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np

from crossmap.config import ROOT
from crossmap.eval.data import doc_text, load_bench, preds_dir
from crossmap.eval.run_eval import load_preds

RES = ROOT / "results"
SOURCE = "B5_llm-granite8b__default"
SEED = 20261213
STOP = set("a o os as de da do das dos e em no na nos nas um uma para por com que se ao aos à às ou é são "
           "deve devem como sua seu suas seus este esta isso foi ser há mais pelo pela pelos pelas".split())


def toks(s):
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return {t for t in re.findall(r"[a-z]{4,}", s) if t not in STOP}


def jacc(a, b):
    return len(a & b) / max(1, len(a | b))


def family(uid):
    ident = uid.split("::", 1)[1]
    return re.split(r"[.(\s-]", ident)[0]


def main():
    bench = load_bench()
    sc = load_preds(preds_dir() / f"{SOURCE}.csv")[0]
    gold = defaultdict(set)
    for r in csv.DictReader(open(ROOT / "data" / "processed" / "gold_pairs.csv", encoding="utf-8")):
        gold[r["uid_a"]].add(r["uid_b"])
        gold[r["uid_b"]].add(r["uid_a"])
    text = {u: toks(doc_text(r)) for u, r in bench.reqs.items()}
    fns, fps = [], []
    for f in bench.folds:
        for k in f["test"]:
            if k not in sc:
                continue
            q = bench.queries[k]
            cands = bench.candidates(k)
            order = sorted(cands, key=lambda c: -sc[k].get(c, -1e9))
            rank = {c: i + 1 for i, c in enumerate(order)}
            for p in q["positives"]:
                if rank.get(p, 1e9) > 10:
                    fns.append((k, p, rank.get(p, -1)))
            if order[0] not in q["positives"]:
                fps.append((k, order[0], 1))
    rng = np.random.default_rng(SEED)
    pick = lambda xs: [xs[i] for i in sorted(rng.choice(len(xs), size=min(50, len(xs)), replace=False))]
    rows = []
    for kind, sample in (("FN", pick(fns)), ("FP", pick(fps))):
        for k, c, rk in sample:
            q = bench.queries[k]
            u = q["query_uid"]
            j = jacc(text[u], text[c])
            two_hop = any(c in gold[x] for x in gold[u])
            if kind == "FN":
                if len(q["positives"]) >= 4:
                    cat = "granularidade: requisito amplo (≥4 positivos)"
                elif j < 0.05:
                    cat = "terminologia: pouca sobreposição lexical"
                else:
                    cat = "outro (sobreposição lexical presente, ranking errado)"
            else:
                if any(family(c) == family(p) for p in q["positives"]):
                    cat = "proximidade: mesma família/cláusula de um positivo"
                elif two_hop:
                    cat = "gabarito possivelmente incompleto: caminho de 2 passos no gabarito"
                elif j >= 0.15:
                    cat = "terminologia: falso amigo (alta sobreposição lexical)"
                else:
                    cat = "outro"
            rows.append({"kind": kind, "query": k, "pair": q["pair"], "candidate": c, "rank": rk,
                         "n_pos": len(q["positives"]), "jaccard": round(j, 3), "two_hop": int(two_hop), "category": cat})
    with (RES / "error_analysis.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = Counter((r["kind"], r["category"]) for r in rows)
    with (RES / "error_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "category", "n", "share_within_kind", "population_errors"])
        for (kd, cat), n in sorted(summ.items()):
            w.writerow([kd, cat, n, round(n / 50, 3), len(fns) if kd == "FN" else len(fps)])
    print("populações: FN", len(fns), "FP", len(fps))
    for (kd, cat), n in sorted(summ.items()):
        print(kd, n, cat)


if __name__ == "__main__":
    main()
