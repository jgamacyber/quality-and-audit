"""Avaliação leave-one-pair-out de todos os métodos com predições em results/preds/.

Uso: python -m crossmap.eval.run_eval
Para cada método (prefixo antes de '__') e cada fold:
  1. escolhe a configuração com maior MAP@10 médio no train_val do fold (média das seeds);
  2. reporta as métricas de ranking no teste do fold (média e desvio entre 5 seeds de desempate);
  3. calibra os escores com Platt no conjunto de calibração do fold e mede ECE e Brier no teste.
     Se o arquivo tiver a coluna 'prob' (LLMs), reporta também a calibração bruta.
Saídas: results/baselines_lopo.csv (por fold) e results/baselines_summary.csv (média dos folds).
"""
from __future__ import annotations

import json

import csv
from collections import defaultdict

import numpy as np

from crossmap.config import ROOT, load_config
from crossmap.eval.data import load_bench, preds_dir
from crossmap.eval.metrics import apply_platt, brier, ece, fit_platt, rank_candidates, ranking_metrics

METRICS = ["P@1", "P@5", "R@5", "R@10", "R@20", "MAP@10", "nDCG@10", "MRR"]


def load_fold_preds(path):
    """Predições por fold (coluna `fold`, ex.: B7 com um modelo por fold) -> {fold: {consulta: {cand: escore}}}.
    Retorna None se o arquivo não tiver a coluna."""
    with path.open(encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        if "fold" not in (rd.fieldnames or []):
            return None
        out = defaultdict(lambda: defaultdict(dict))
        for r in rd:
            out[r["fold"]][r["query_key"]][r["cand_uid"]] = float(r["score"])
    return out


def eval_fold_specific(bench, method, loaded, seeds, qindex):
    """Um modelo por fold e várias seeds de treino (configs): métricas = média sobre as seeds de treino;
    *_sd = desvio-padrão entre seeds de treino (variância do treino, não do desempate)."""
    rows = []
    for fold in bench.folds:
        per_cfg, cal = [], []
        for conf, by_fold in sorted(loaded.items()):
            sc = by_fold.get(fold["held_out_pair"])
            if not sc:
                continue
            m, n_used = query_metrics(bench, sc, fold["test"], seeds, qindex)
            if m is None:
                continue
            per_cfg.append(m.mean(0))
            s_cal, y_cal, _ = pairs_for(bench, sc, fold["calibration"])
            s_te, y_te, _ = pairs_for(bench, sc, fold["test"])
            if len(s_cal) and y_cal.sum() > 0 and len(s_te):
                p = calibrate_platt(s_cal, y_cal, s_te)
                cal.append((ece(p, y_te), brier(p, y_te), float(y_te.mean())))
        if not per_cfg:
            continue
        arr = np.array(per_cfg)
        row = {"method": method, "config": "mean(" + ";".join(sorted(loaded)) + ")",
               "held_out_pair": fold["held_out_pair"], "n_test_queries": n_used}
        for j, name in enumerate(METRICS):
            row[name] = round(float(arr[:, j].mean()), 4)
            row[name + "_sd"] = round(float(arr[:, j].std(ddof=1)), 4) if len(arr) > 1 else 0.0
        if cal:
            row["ECE_platt"] = round(float(np.mean([c[0] for c in cal])), 4)
            row["Brier_platt"] = round(float(np.mean([c[1] for c in cal])), 4)
            row["positive_rate_test"] = round(cal[0][2], 4)
        rows.append(row)
    return rows


def load_preds(path):
    scores, probs = defaultdict(dict), defaultdict(dict)
    with path.open(encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        has_prob = "prob" in (rd.fieldnames or [])
        for r in rd:
            scores[r["query_key"]][r["cand_uid"]] = float(r["score"])
            if has_prob and r["prob"] != "":
                probs[r["query_key"]][r["cand_uid"]] = float(r["prob"])
    return scores, (probs if has_prob else None)


OUT_OF_POOL = -500.0   # métodos de reordenação (B3–B6) põem candidatos fora do pool em -1000 + escore denso


def calibrate_platt(s_cal, y_cal, s_te):
    """Platt ajustado só dentro do pool; fora do pool recebe a taxa de positivos observada fora do pool na calibração.

    Sem isso, o deslocamento de -1000 domina a padronização do escore e o ajuste vira um preditor de dois valores
    (dentro/fora do pool), idêntico para todos os métodos que compartilham o pool.
    """
    out_cal, out_te = s_cal <= OUT_OF_POOL, s_te <= OUT_OF_POOL
    if not out_cal.any() and not out_te.any():
        return apply_platt(s_te, fit_platt(s_cal, y_cal))
    p = np.empty(len(s_te))
    rate_out = float((y_cal[out_cal].sum() + 0.5) / (out_cal.sum() + 1.0))   # suavização de Jeffreys
    p[out_te] = rate_out
    inn = ~out_cal
    if inn.any() and 0 < y_cal[inn].sum() < inn.sum():
        p[~out_te] = apply_platt(s_te[~out_te], fit_platt(s_cal[inn], y_cal[inn]))
    else:
        p[~out_te] = float((y_cal[inn].sum() + 0.5) / (inn.sum() + 1.0))
    return p


def query_metrics(bench, scores, qkeys, seeds, qindex):
    """Média por consulta das métricas, para cada seed -> array [seeds, metrics]."""
    out = np.zeros((len(seeds), len(METRICS)))
    used = [k for k in qkeys if k in scores]
    if not used:
        return None, 0
    for si, seed in enumerate(seeds):
        acc = np.zeros(len(METRICS))
        for k in used:
            cands = bench.candidates(k)
            s = np.array([scores[k].get(c, -1e9) for c in cands])
            rng = np.random.default_rng([seed, qindex[k]])
            m = ranking_metrics(rank_candidates(cands, s, rng), bench.queries[k]["positives"])
            acc += np.array([m[x] for x in METRICS])
        out[si] = acc / len(used)
    return out, len(used)


def pairs_for(bench, scores, qkeys, probs=None):
    s, y, p = [], [], []
    for k in qkeys:
        if k not in scores:
            continue
        pos = bench.queries[k]["positives"]
        for c in bench.candidates(k):
            s.append(scores[k].get(c, -1e9))
            y.append(1.0 if c in pos else 0.0)
            if probs is not None:
                p.append(probs[k].get(c, np.nan))
    return np.array(s), np.array(y), (np.array(p) if probs is not None else None)


def main() -> int:
    cfg = load_config()
    seeds = cfg["seeds"]
    bench = load_bench()
    qindex = {k: i for i, k in enumerate(sorted(bench.queries))}
    files = []
    for f in sorted(preds_dir().glob("*.csv")):
        man = preds_dir().parent / "runs" / f"{f.stem}.json"
        if man.exists():
            om = json.loads(man.read_text(encoding="utf-8")).get("option_mass") or {}
            if om.get("mean", 1.0) < 0.5:
                print(f"[ignorado] {f.stem}: massa média em '1'/'0' = {om['mean']} (< 0.5); rodada inválida, refaça")
                continue
        files.append(f)
    methods = defaultdict(list)
    for f in files:
        methods[f.stem.split("__")[0]].append(f)
    rows = []
    for method, fs in sorted(methods.items()):
        by_fold = {f.stem.split("__", 1)[1]: load_fold_preds(f) for f in fs}
        if any(v is not None for v in by_fold.values()):
            rows += eval_fold_specific(bench, method, {k: v for k, v in by_fold.items() if v is not None}, seeds, qindex)
            continue
        loaded = {f.stem.split("__", 1)[1]: load_preds(f) for f in fs}
        for fold in bench.folds:
            # 1) seleção da configuração no train_val
            best, best_map = None, -1.0
            for conf, (sc, _) in sorted(loaded.items()):
                m, _ = query_metrics(bench, sc, fold["train_val"], seeds, qindex)
                if m is None:
                    continue
                mp = m[:, METRICS.index("MAP@10")].mean()
                if mp > best_map + 1e-12:
                    best, best_map = conf, mp
            if best is None:
                continue
            sc, pr = loaded[best]
            # 2) teste
            m, n_used = query_metrics(bench, sc, fold["test"], seeds, qindex)
            if m is None:
                continue
            row = {"method": method, "config": best, "held_out_pair": fold["held_out_pair"], "n_test_queries": n_used}
            for j, name in enumerate(METRICS):
                row[name] = round(float(m[:, j].mean()), 4)
                row[name + "_sd"] = round(float(m[:, j].std(ddof=1)), 4) if len(seeds) > 1 else 0.0
            # 3) calibração
            s_cal, y_cal, _ = pairs_for(bench, sc, fold["calibration"])
            s_te, y_te, p_te = pairs_for(bench, sc, fold["test"], pr)
            if len(s_cal) and y_cal.sum() > 0 and len(s_te):
                p = calibrate_platt(s_cal, y_cal, s_te)
                row["ECE_platt"] = round(ece(p, y_te), 4)
                row["Brier_platt"] = round(brier(p, y_te), 4)
            if p_te is not None and np.isfinite(p_te).any():
                ok = np.isfinite(p_te)
                row["ECE_raw"] = round(ece(p_te[ok], y_te[ok]), 4)
                row["Brier_raw"] = round(brier(p_te[ok], y_te[ok]), 4)
            row["positive_rate_test"] = round(float(y_te.mean()), 4) if len(y_te) else ""
            rows.append(row)
    fields = ["method", "config", "held_out_pair", "n_test_queries"]
    for name in METRICS:
        fields += [name, name + "_sd"]
    fields += ["ECE_platt", "Brier_platt", "ECE_raw", "Brier_raw", "positive_rate_test"]
    out = ROOT / "results"
    with (out / "baselines_lopo.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    # resumo: média simples dos folds (macro) por método
    summ = []
    for method in sorted({r["method"] for r in rows}):
        rs = [r for r in rows if r["method"] == method]
        s = {"method": method, "folds": len(rs), "configs_selected": ";".join(sorted({r["config"] for r in rs}))}
        for name in METRICS + ["ECE_platt", "Brier_platt", "ECE_raw", "Brier_raw"]:
            vals = [r[name] for r in rs if r.get(name, "") != ""]
            s[name] = round(float(np.mean(vals)), 4) if vals else ""
        summ.append(s)
    with (out / "baselines_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    for s in summ:
        print({k: s[k] for k in ("method", "configs_selected", "P@1", "R@10", "MAP@10", "nDCG@10", "ECE_platt")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
