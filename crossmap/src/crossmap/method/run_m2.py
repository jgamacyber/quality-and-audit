"""M2 (consistência de ciclo) em duas etapas, como M1 e M3.

  python -m crossmap.method.run_m2 --stage validation   -> configs/method/m2.frozen.json, results/m2_validation.csv
  python -m crossmap.method.run_m2 --stage test         -> results/m2_queries.csv, m2_summary.csv, h2.csv

Escores: Granite zero-shot no grafo (results/graph/, Fase 4b). Por fold (6, com o P1b): Platt ajustado só nas
consultas de calibração do fold que estão no grafo; o grafo inteiro é convertido em probabilidades (sem rótulo nenhum)
e refinado pelo M2; avalia-se nas consultas de teste do fold. O par AIRMF–ISO42001 não está no grafo: o M2 é a
identidade ali e o fold fica fora de H2 (reportado à parte).
Validação: leave-one-pair-out dentro da calibração de cada fold (nenhuma consulta de teste é usada).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from collections import defaultdict

import numpy as np
import yaml
from scipy.stats import wilcoxon

from crossmap.config import ROOT
from crossmap.eval.data import load_bench
from crossmap.eval.metrics import rank_candidates, ranking_metrics
from crossmap.eval.run_eval import OUT_OF_POOL, calibrate_platt, load_preds
from crossmap.method import cycle as C

CFG = ROOT / "configs" / "method" / "m2.yaml"
FROZEN = ROOT / "configs" / "method" / "m2.frozen.json"
RES = ROOT / "results"


def cfg_hash():
    return hashlib.sha256(CFG.read_bytes()).hexdigest()


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})


# ---------------------------------------------------------------- dados
def load_graph_scores(cfg):
    return load_preds(RES / "graph" / cfg["source_file"])[0]


def to_probs(bench, scores, cal_keys):
    """Platt nas consultas de calibração; devolve P[(A,B)][a][b] só para candidatos do pool, e o mapa chave->aresta."""
    s, y = [], []
    for k in cal_keys:
        if k not in scores:
            continue
        pos = bench.queries[k]["positives"]
        for c, v in scores[k].items():
            s.append(v)
            y.append(c in pos)
    s, y = np.array(s), np.array(y, dtype=float)
    P = defaultdict(dict)
    for k, row in scores.items():
        uid, B = k.split("|")
        A = bench.reqs[uid]["norm"]
        cands = [c for c, v in row.items() if v > OUT_OF_POOL]
        if not cands:
            continue
        p = calibrate_platt(s, y, np.array([row[c] for c in cands]))
        P[(A, B)][uid] = dict(zip(cands, p.tolist()))
    return dict(P)


def apply_method(P, method, params):
    if method == "none":
        return P
    if method == "soft":
        return C.soft_refine(P, lam=params["lam"], iters=params["iters"])
    if method == "softr":
        return C.soft_refine_rank(P, lam=params["lam"], iters=params["iters"])
    if method == "ilp":
        return C.ilp_refine(P, t=params["t"], mu_sym=params["mu"], mu_trans=params["mu"], topk=params["topk"],
                            time_limit=params.get("time_limit", 120))[0]
    raise ValueError(method)


def query_eval(bench, scores, R, keys, t, seed=0):
    """MAP@10 (desempate com seed) e F1 por consulta com o limiar t sobre a probabilidade refinada."""
    out = []
    for i, k in enumerate(keys):
        if k not in scores:
            continue
        uid, B = k.split("|")
        A = bench.reqs[uid]["norm"]
        refined = R.get((A, B), {}).get(uid, {})
        cands = bench.candidates(k)
        # fora do pool: escore original (≤ −500) fica abaixo de qualquer probabilidade
        s = np.array([refined.get(c, scores[k].get(c, -1e9)) for c in cands])
        rng = np.random.default_rng([seed, i])
        pos = bench.queries[k]["positives"]
        m = ranking_metrics(rank_candidates(cands, s, rng), pos)
        pred = {c for c, v in refined.items() if v >= t}
        tp = len(pred & pos)
        f1 = 2 * tp / (len(pred) + len(pos)) if (pred or pos) else 1.0
        out.append({"key": k, "pair": bench.queries[k]["pair"], "MAP@10": m["MAP@10"], "F1": f1,
                    "tp": tp, "n_pred": len(pred), "n_pos": len(pos)})
    return out


def best_t(bench, scores, R, keys, grid):
    """Limiar de F1 micro escolhido nas consultas dadas (calibração)."""
    def micro(t):
        rows = query_eval(bench, scores, R, keys, t)
        tp = sum(r["tp"] for r in rows)
        return 2 * tp / max(1, sum(r["n_pred"] + r["n_pos"] for r in rows))
    return max(grid, key=micro)


def configs(cfg):
    yield "none", {}
    for lam, it in itertools.product(cfg["soft"]["lam"], cfg["soft"]["iters"]):
        yield "soft", {"lam": lam, "iters": it}
    for lam, it in itertools.product(cfg.get("softr", {}).get("lam", []), cfg.get("softr", {}).get("iters", [])):
        yield "softr", {"lam": lam, "iters": it}
    for t, mu, k in itertools.product(cfg["ilp"]["t"], cfg["ilp"]["mu"], cfg["ilp"]["topk"]):
        yield "ilp", {"t": t, "mu": mu, "topk": k, "time_limit": cfg["ilp"]["time_limit"]}


def tag(method, params):
    return method + "".join(f"_{k}{v}" for k, v in params.items() if k != "time_limit")


# ---------------------------------------------------------------- etapas
def validation(cfg):
    bench = load_bench(include_p1b=True)
    scores = load_graph_scores(cfg)
    rows, agg = [], defaultdict(list)
    for fold in bench.folds:
        cal = [k for k in fold["calibration"] if k in scores]
        for p in sorted({bench.queries[k]["pair"] for k in cal}):
            inner_cal = [k for k in cal if bench.queries[k]["pair"] != p]
            inner_te = [k for k in cal if bench.queries[k]["pair"] == p]
            if len(inner_te) < 3:
                continue
            P = to_probs(bench, scores, inner_cal)
            for method, params in configs(cfg):
                R = apply_method(P, method, params)
                t = best_t(bench, scores, R, inner_cal, cfg["t_grid"])
                q = query_eval(bench, scores, R, inner_te, t)
                m = float(np.mean([r[cfg["select_metric"]] for r in q]))
                agg[tag(method, params)].append(m)
                rows.append({"fold": fold["held_out_pair"], "inner_pair": p, "config": tag(method, params),
                             "metric": cfg["select_metric"], "value": m, "t": t})
    write_csv(RES / "m2_validation.csv", rows)
    mean = {k: float(np.mean(v)) for k, v in agg.items()}
    choice = {}
    for method in cfg.get("versions", ["soft", "ilp"]):
        cands = {k: v for k, v in mean.items() if k.split("_")[0] == method}
        choice[method] = max(cands, key=cands.get)
    FROZEN.write_text(json.dumps({"config_sha256": cfg_hash(), "chosen": choice, "validation_mean": mean,
                                  "rule": f"maior {cfg['select_metric']} médio na validação interna, por versão"},
                                 indent=2, ensure_ascii=False))
    print(json.dumps({"chosen": choice, "none": mean["none"], **{c: mean[c] for c in choice.values()}}, indent=2))


def parse_tag(cfg, s):
    for method, params in configs(cfg):
        if tag(method, params) == s:
            return method, params
    raise KeyError(s)


def test(cfg):
    fr = json.loads(FROZEN.read_text())
    assert fr["config_sha256"] == cfg_hash(), "m2.yaml mudou depois do congelamento"
    bench = load_bench(include_p1b=True)
    scores = load_graph_scores(cfg)
    variants = {"none": ("none", {}), **{m: parse_tag(cfg, t) for m, t in fr["chosen"].items()}}
    qrows, rates = [], []
    for fold in bench.folds:
        cal = [k for k in fold["calibration"] if k in scores]
        te = [k for k in fold["test"] if k in scores]
        if not te:
            continue
        P = to_probs(bench, scores, cal)
        for name, (method, params) in variants.items():
            R = apply_method(P, method, params)
            t = best_t(bench, scores, R, cal, cfg["t_grid"])
            for seed in cfg["seeds"]:
                for r in query_eval(bench, scores, R, te, t, seed):
                    qrows.append({"fold": fold["held_out_pair"], "variant": name, "seed": seed, "t": t, **r})
            X = C.threshold(R, t) if method != "ilp" else None
            if X is not None:
                rates.append({"fold": fold["held_out_pair"], "variant": name, **C.cycle_rates(X)})
    write_csv(RES / "m2_queries.csv", qrows)
    write_csv(RES / "m2_cycle_rates.csv", rates)
    # média sobre seeds por consulta; Wilcoxon pareado com vs sem M2, Holm sobre {versões} × {métricas}
    per = defaultdict(lambda: defaultdict(list))
    for r in qrows:
        for m in ("MAP@10", "F1"):
            per[(r["variant"], m)][(r["fold"], r["key"])].append(r[m])
    summ, tests = [], []
    for (v, m), d in per.items():
        summ.append({"variant": v, "metric": m, "mean": float(np.mean([np.mean(x) for x in d.values()])), "n": len(d)})
    for v in fr["chosen"]:
        for m in ("MAP@10", "F1"):
            a, b = per[(v, m)], per[("none", m)]
            ks = sorted(a)
            x = np.array([np.mean(a[k]) for k in ks])
            y = np.array([np.mean(b[k]) for k in ks])
            p = wilcoxon(x, y, zero_method="zsplit").pvalue if np.any(x != y) else 1.0
            tests.append({"variant": v, "metric": m, "delta": float(np.mean(x - y)), "p": float(p), "n": len(ks)})
    order = np.argsort([t["p"] for t in tests])
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, tests[i]["p"] * (len(tests) - rank)))
        tests[i]["p_holm"] = run
        tests[i]["significant"] = run < 0.05 and tests[i]["delta"] > 0
    write_csv(RES / "m2_summary.csv", summ)
    write_csv(RES / "h2.csv", tests)
    print(json.dumps(tests, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["validation", "test"], required=True)
    ap.add_argument("--smoke", help="arquivo em results/graph/ para teste de estrutura; grava em results/smoke/")
    a = ap.parse_args()
    global CFG, FROZEN, RES
    if a.smoke:
        import shutil
        smoke = ROOT / "results" / "smoke"
        (smoke / "graph").mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / "results" / "graph" / a.smoke, smoke / "graph" / a.smoke)
        c = yaml.safe_load(CFG.read_text(encoding="utf-8"))
        c.update(source_file=a.smoke, soft={"lam": [0.5, 1.0], "iters": [1]},
                 ilp={"t": [0.3], "mu": [1.0], "topk": [5], "time_limit": 60}, seeds=[0])
        CFG, FROZEN, RES = smoke / "m2.smoke.yaml", smoke / "m2.smoke.frozen.json", smoke
        CFG.write_text(yaml.safe_dump(c, allow_unicode=True), encoding="utf-8")
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    (validation if a.stage == "validation" else test)(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
