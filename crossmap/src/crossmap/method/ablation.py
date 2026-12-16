"""Ablação da Fase 4 (análise no teste com os componentes já congelados; nenhum ajuste novo).

Sistema completo = M2 (softr congelado) -> recalibração de Platt -> M1 (scp, alpha 0,10) -> M3 (m3pk), célula central
de custos (r_FN = 5, r_FP = 2). Variantes: completo; sem M1; sem M2; sem M3; só baseline (decisão de Bayes sem conjunto e
sem encaminhamento). Fonte: Granite zero-shot no grafo (279 consultas, 5 folds; o único escore em que o M2 existe).
Troca do LLM: M1 + M3 (sem M2, que só tem escores do Granite) sobre as predições do gabarito de cada LLM (303 consultas).

  python -m crossmap.method.ablation   -> results/ablation.csv, results/ablation_queries.csv
"""
from __future__ import annotations

import csv
import json

import numpy as np
import yaml

from crossmap.config import ROOT
from crossmap.eval.data import load_bench, preds_dir
from crossmap.eval.metrics import rank_candidates, ranking_metrics
from crossmap.eval.run_eval import calibrate_platt, load_preds
from crossmap.method import conformal as M
from crossmap.method import cycle as C
from crossmap.method import deferral as D
from crossmap.method import run_m2 as R2

RES = ROOT / "results"
ALPHA, RFN, RFP = 0.10, 5.0, 2.0
LLM_SWAP = ["B5_llm-granite8b__default", "B4_llm-granite8b__default", "B5_llm-qwen7b__default",
            "B4_llm-qwen7b__default", "B5_llm-phi35mini__default", "B4_llm-phi35mini__default"]


def scores_from(R, raw, keys, bench):
    """Escores por consulta: valor refinado no pool; fora do pool, o escore original (≤ −500)."""
    out = {}
    for k in keys:
        if k not in raw:
            continue
        uid, B = k.split("|")
        ref = R.get((bench.reqs[uid]["norm"], B), {}).get(uid, {})
        out[k] = {c: ref.get(c, v) for c, v in raw[k].items()}
    return out


def decide(bench, sc, cal_keys, te_keys, use_m1, use_m3):
    """Custo por consulta de teste + cobertura/tamanho do conjunto (quando há M1)."""
    cal_q = M.make_queries(bench, sc, cal_keys)
    te_q = M.make_queries(bench, sc, te_keys)
    s_cal = np.concatenate([q.scores for q in cal_q])
    y_cal = np.concatenate([q.pos for q in cal_q]).astype(float)
    tau = M.scp_tau(np.array([q.r for q in cal_q]), ALPHA) if use_m1 else -np.inf

    def qp(qs):
        out = []
        for q in qs:
            p = calibrate_platt(s_cal, y_cal, q.scores)
            out.append(D.QP(q.key, q.group, p, q.pos, in_set=q.scores >= tau))
        return out

    cal_qp, te_qp = qp(cal_q), qp(te_q)
    rows = []
    if use_m3:
        sub = lambda qs: [D.QP(q.key, q.group, q.p[q.in_set], q.pos[q.in_set], q.in_set[q.in_set]) for q in qs]
        costs = {r["key"]: r for r in D.pair_policy_costs("m3pk", sub(cal_qp), sub(te_qp), RFP, RFN)}
    for q in te_qp:
        miss = float(q.pos[~q.in_set].sum()) * RFN             # positivos fora do conjunto: rejeitados sem revisão
        if use_m3:
            r = costs[q.key]
            cost, deferred = r["cost"] + miss, r["deferred_pairs"]
        else:
            p, ins = q.p[q.in_set], q.pos[q.in_set]
            acc = (1 - p) * RFP <= p * RFN
            cost = float(D.pair_realized(acc, np.zeros(len(p), bool), ins, RFP, RFN).sum()) + miss
            deferred = 0
        rows.append({"key": q.key, "cost": cost, "deferred_pairs": deferred, "n_cand": len(q.p),
                     "set_size": int(q.in_set.sum()), "covered": bool(q.pos[q.in_set].sum() == q.pos.sum())})
    return rows


def map10(bench, sc, keys, seeds=(0, 1, 2, 3, 4)):
    out = {}
    for i, k in enumerate(keys):
        cands = bench.candidates(k)
        s = np.array([sc[k].get(c, -1e9) for c in cands])
        out[k] = float(np.mean([ranking_metrics(rank_candidates(cands, s, np.random.default_rng([sd, i])),
                                                bench.queries[k]["positives"])["MAP@10"] for sd in seeds]))
    return out


VARIANTS = {"completo": (True, True, True), "sem_M1": (True, False, True), "sem_M2": (False, True, True),
            "sem_M3": (True, True, False), "so_baseline": (False, False, False),
            # controle: só a normalização por percentil do softr (λ = 0), sem nenhuma evidência de ciclo
            "controle_percentil": ("rank", True, True)}


def graph_ablation():
    cfg = yaml.safe_load((ROOT / "configs" / "method" / "m2.yaml").read_text(encoding="utf-8"))
    fr = json.loads((ROOT / "configs" / "method" / "m2.frozen.json").read_text())
    assert fr["config_sha256"] == R2.cfg_hash()
    method, params = R2.parse_tag(cfg, fr["chosen"]["softr"])
    bench = load_bench(include_p1b=True)
    raw = R2.load_graph_scores(cfg)
    qrows = []
    for fold in bench.folds:
        cal = [k for k in fold["calibration"] if k in raw]
        te = [k for k in fold["test"] if k in raw]
        if not te:
            continue
        P = R2.to_probs(bench, raw, cal)
        Rm2 = R2.apply_method(P, method, params)
        Rrank = C.soft_refine_rank(P, lam=0.0, iters=1)
        for name, (m2, m1, m3) in VARIANTS.items():
            sc = scores_from(Rrank if m2 == "rank" else (Rm2 if m2 else P), raw, cal + te, bench)
            mp = map10(bench, sc, te)
            for r in decide(bench, sc, cal, te, m1, m3):
                qrows.append({"source": "granite_grafo", "variant": name, "fold": fold["held_out_pair"],
                              "MAP@10": mp[r["key"]], **r})
    return qrows


def llm_swap():
    bench = load_bench()
    qrows = []
    for src in LLM_SWAP:
        path = preds_dir() / f"{src}.csv"
        if not path.exists():
            continue
        raw = load_preds(path)[0]
        for fold in bench.folds:
            cal = [k for k in fold["calibration"] if k in raw]
            te = [k for k in fold["test"] if k in raw]
            mp = map10(bench, raw, te)
            for name, (m1, m3) in {"M1+M3": (True, True), "so_baseline": (False, False)}.items():
                for r in decide(bench, raw, cal, te, m1, m3):
                    qrows.append({"source": src, "variant": name, "fold": fold["held_out_pair"],
                                  "MAP@10": mp[r["key"]], **r})
    return qrows


def summarize(qrows):
    out = []
    groups = sorted({(r["source"], r["variant"]) for r in qrows})
    for src, v in groups:
        rs = [r for r in qrows if r["source"] == src and r["variant"] == v]
        base = {r["key"]: r["cost"] for r in qrows if r["source"] == src and r["variant"] == "so_baseline"}
        d = np.array([r["cost"] - base[r["key"]] for r in rs])
        lo, hi = (np.nan, np.nan)
        if v != "so_baseline":
            rng = np.random.default_rng(0)
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
        out.append({"source": src, "variant": v, "n": len(rs), "MAP@10": np.mean([r["MAP@10"] for r in rs]),
                    "cost": np.mean([r["cost"] for r in rs]), "human_cost": np.mean([r["n_cand"] for r in rs]),
                    "coverage": np.mean([r["covered"] for r in rs]), "set_size": np.mean([r["set_size"] for r in rs]),
                    "deferred_pairs": np.mean([r["deferred_pairs"] for r in rs]),
                    "d_cost_vs_baseline": float(d.mean()), "ci_lo": lo, "ci_hi": hi})
    return out


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})


def main():
    q = graph_ablation() + llm_swap()
    write(RES / "ablation_queries.csv", q)
    s = summarize(q)
    write(RES / "ablation.csv", s)
    for r in s:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
