"""Mudança de distribuição real (desvio D9): split temporal CSF 1.1 -> 2.0 e normas sem gabarito (zero-shot).

  python -m crossmap.stats.shift --stage lexical   # TF-IDF das consultas novas (CPU), para comparação
  python -m crossmap.stats.shift --stage analyze   # análise; usa as fontes presentes em results/shift/<split>/

Temporal (rótulo oficial do NIST): o M1 é calibrado nas 303 consultas do benchmark (todas as normas, nenhuma
consulta temporal) e avaliado nas 52 consultas CSF 1.1 -> CSF 2.0. Mede-se cobertura da consulta inteira
(IC de Clopper-Pearson), tamanho do conjunto e a ordenação (MAP@10, P@1), por fonte e variante.
Zero-shot (sem rótulo): mesmo limiar, aplicado às 345 consultas das normas sem gabarito; relata-se o que o
sistema faria (tamanho do conjunto, conjuntos vazios) ao lado das mesmas medidas no teste com gabarito.
Qualidade nesses pares depende da tarefa T1 dos especialistas (annotation/kit).
Saídas: results/shift_temporal.csv, results/shift_temporal_queries.csv, results/shift_zeroshot.csv,
        results/shift_summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict

import numpy as np

from crossmap.config import ROOT
from crossmap.eval.data import add_temporal, doc_text, load_bench, preds_dir
from crossmap.eval.metrics import ranking_metrics, rank_candidates
from crossmap.eval.run_eval import load_preds
from crossmap.method import conformal as M

SHIFT = ROOT / "results" / "shift"
RES = ROOT / "results"
SOURCES = ["B5_llm-granite8b__default", "B4_llm-granite8b__default", "B2_dense-bgem3__default",
           "B1b_tfidf__default"]
PRIMARY = "B5_llm-granite8b__default"
VARIANTS = ["scp", "mondrian", "weighted", "topk", "crc", "topk_fnr"]
ALPHAS = [0.05, 0.10, 0.20]


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def queries_from(bench, scores, keys, labelled=True) -> list[M.Query]:
    out = []
    for k in keys:
        if k not in scores:
            continue
        q = bench.queries.get(k) or bench.extra.get(k)
        cands = bench.candidates(k)
        s = np.array([scores[k].get(c, -1e9) for c in cands], dtype=float)
        if labelled:
            pos = np.array([c in q["positives"] for c in cands])
            if not pos.any():
                continue
            pair = q["pair"]
        else:
            pos = np.zeros(len(cands), bool)
            pos[int(np.argmax(s))] = True          # marcador sem significado: só para reaproveitar run_variant
            pair = f'{k.split("::")[0]}–{k.split("|")[1]}'
        out.append(M.Query(k, k.split("|")[1], pair, s, pos, M.query_features(s)))
    return out


# ------------------------------------------------------------------ TF-IDF das consultas novas
def lexical() -> None:
    from crossmap.baselines.lexical import Lexical, tokenize
    bench = load_bench()
    tkeys = add_temporal(bench)
    lex = Lexical({u: tokenize(doc_text(r)) for u, r in bench.reqs.items()})
    zkeys = sorted(f'{z["query_uid"]}|{z["target_norm"]}' for z in bench.zeroshot)
    for split, keys in (("temporal", tkeys), ("zeroshot", zkeys)):
        d = SHIFT / split
        d.mkdir(parents=True, exist_ok=True)
        with (d / "B1b_tfidf__default.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["query_key", "cand_uid", "score"])
            for k in keys:
                q = k.split("|")[0]
                for c in bench.candidates(k):
                    w.writerow([k, c, f"{lex.tfidf(q, c):.6f}"])
    print("TF-IDF gravado em", SHIFT)


# ------------------------------------------------------------------ análise
def analyze() -> dict:
    bench = load_bench()
    tkeys = add_temporal(bench)
    zkeys = sorted(f'{z["query_uid"]}|{z["target_norm"]}' for z in bench.zeroshot)
    gold_keys = sorted(bench.queries)
    m1 = {(r["source"], r["variant"], float(r["alpha"])): r
          for r in csv.DictReader(open(RES / "m1_summary.csv", encoding="utf-8"))}
    rows_t, rows_tq, rows_z, summary = [], [], [], {"sources": {}}
    for src in SOURCES:
        gpath, tpath, zpath = preds_dir() / f"{src}.csv", SHIFT / "temporal" / f"{src}.csv", \
            SHIFT / "zeroshot" / f"{src}.csv"
        if not gpath.exists():
            continue
        gscores = load_preds(gpath)[0]
        cal = queries_from(bench, gscores, gold_keys)
        r_cal = np.array([q.r for q in cal])
        info = {"n_cal": len(cal), "cal_pos_outside_pool": int((r_cal < -500).sum()),
                "tau_scp": {str(a): M.scp_tau(r_cal, a) for a in ALPHAS}}
        # ---- temporal
        if tpath.exists():
            tscores = load_preds(tpath)[0]
            te = queries_from(bench, tscores, tkeys)
            info["n_temporal"] = len(te)
            rng = np.random.default_rng(0)
            rm = defaultdict(list)
            for q in te:
                cands = bench.candidates(q.key)
                ranked = rank_candidates(cands, q.scores, rng)
                for m, v in ranking_metrics(ranked, set(np.array(cands)[q.pos])).items():
                    rm[m].append(v)
            info["temporal_ranking"] = {m: float(np.mean(v)) for m, v in rm.items()}
            rel = {q.key: bench.extra[q.key]["relations"] for q in te}
            for v in VARIANTS:
                for a in ALPHAS:
                    res = M.run_variant(v, cal, te, a)
                    k = sum(r["covered"] for r in res)
                    lo, hi = M.clopper_pearson(k, len(res))
                    cov = (1 - float(np.mean([r["fnr"] for r in res]))) if v in M.FNR_LEVEL else k / len(res)
                    eq = [r for r in res if "subset" not in rel[r["query_key"]]]
                    sub = [r for r in res if "subset" in rel[r["query_key"]]]
                    ref = m1.get((src, v, a))
                    pool = {q.key: int((q.scores > -500).sum()) for q in te}
                    rows_t.append({"source": src, "variant": v, "alpha": a, "target": 1 - a, "n": len(res),
                                   "coverage": cov, "covered_all": k / len(res), "cp_lo": lo, "cp_hi": hi,
                                   "size": float(np.mean([r["size"] for r in res])),
                                   "size_rel": float(np.mean([r["size"] / r["n_cand"] for r in res])),
                                   "cov_equal": float(np.mean([r["covered"] for r in eq])) if eq else float("nan"),
                                   "n_equal": len(eq),
                                   "cov_subset": float(np.mean([r["covered"] for r in sub])) if sub else float("nan"),
                                   "n_subset": len(sub),
                                   "set_is_pool": float(np.mean([r["size"] == pool[r["query_key"]] for r in res]))
                                   if any(pool[k] < len(bench.candidates(k)) for k in pool) else float("nan"),
                                   "lopo_coverage": float(ref["coverage_full"]) if ref else float("nan"),
                                   "lopo_size": float(ref["size_full"]) if ref else float("nan"),
                               "lopo_size_rel": float(ref["size_rel_cands"]) if ref else float("nan")})
                    if src == PRIMARY and v == "scp":
                        for r in res:
                            rows_tq.append({"alpha": a, **r, "relations": ";".join(rel[r["query_key"]])})
        # ---- zero-shot (sem rótulo)
        if zpath.exists():
            zscores = load_preds(zpath)[0]
            zq = queries_from(bench, zscores, zkeys, labelled=False)
            info["n_zeroshot"] = len(zq)
            for a in ALPHAS:
                tau = M.scp_tau(np.array([q.r for q in cal]), a)
                for (src_norm, tgt), grp in sorted(_group(zq).items()):
                    sizes = np.array([int((q.scores >= tau).sum()) for q in grp])
                    ncand = np.array([len(q.scores) for q in grp])
                    rows_z.append({"source": src, "alpha": a, "source_norm": src_norm, "target_norm": tgt,
                                   "n": len(grp), "size_mean": float(sizes.mean()),
                                   "size_median": float(np.median(sizes)), "size_rel": float((sizes / ncand).mean()),
                                   "empty_share": float((sizes == 0).mean()),
                                   "all_share": float((sizes == ncand).mean()), "lopo_size": float("nan"),
                                   "lopo_size_rel": float("nan")})
                sizes = np.array([int((q.scores >= tau).sum()) for q in zq])
                ncand = np.array([len(q.scores) for q in zq])
                ref = m1.get((src, "scp", a))
                rows_z.append({"source": src, "alpha": a, "source_norm": "ALL", "target_norm": "ALL",
                               "n": len(zq), "size_mean": float(sizes.mean()), "size_median": float(np.median(sizes)),
                               "size_rel": float((sizes / ncand).mean()), "empty_share": float((sizes == 0).mean()),
                               "all_share": float((sizes == ncand).mean()),
                               "lopo_size": float(ref["size_full"]) if ref else float("nan"),
                               "lopo_size_rel": float(ref["size_rel_cands"]) if ref else float("nan")})
        summary["sources"][src] = info
    write_csv(RES / "shift_temporal.csv", rows_t)
    write_csv(RES / "shift_temporal_queries.csv", rows_tq)
    write_csv(RES / "shift_zeroshot.csv", rows_z)
    summary["temporal_split"] = json.loads((RES / "temporal_split_summary.json").read_text(encoding="utf-8"))
    (RES / "shift_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def _group(qs):
    g = defaultdict(list)
    for q in qs:
        g[(q.key.split("::")[0], q.key.split("|")[1])].append(q)
    return g


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["lexical", "analyze"], required=True)
    a = ap.parse_args()
    lexical() if a.stage == "lexical" else analyze()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
