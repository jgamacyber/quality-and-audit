"""Execução do M1 em duas etapas, como manda o pré-registro.

  python -m crossmap.method.run_m1 --stage validation
      Validação interna (leave-one-pair-out dentro da calibração de cada fold), escolha da variante primária pela
      regra do config e congelamento: grava configs/method/m1.frozen.json com o hash SHA-256 do config e a escolha.
  python -m crossmap.method.run_m1 --stage test
      Só roda se m1.frozen.json existir e o hash do config bater. Uma execução no teste: todas as fontes, variantes,
      alphas, com a calibração inteira (veredito) e com 5 subamostras de 90% (variabilidade).
Saídas: results/m1_validation.csv, results/m1_queries.csv, results/m1_summary.csv, results/m1_by_norm.csv,
        results/h1.csv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict

import numpy as np
import yaml

from crossmap.config import ROOT
from crossmap.eval.data import load_bench, preds_dir
from crossmap.eval.run_eval import load_preds
from crossmap.method import conformal as M

CFG = ROOT / "configs" / "method" / "m1.yaml"
FROZEN = ROOT / "configs" / "method" / "m1.frozen.json"
RES = ROOT / "results"


def cfg_hash() -> str:
    return hashlib.sha256(CFG.read_bytes()).hexdigest()


def load_cfg() -> dict:
    return yaml.safe_load(CFG.read_text(encoding="utf-8"))


def sources(cfg) -> list[str]:
    return [cfg["primary_source"]] + list(cfg["secondary_sources"])


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def coverage_of(rows, variant):
    """Cobertura 'da consulta inteira'; para crc, a métrica controlada é 1 - FNR."""
    if variant in M.FNR_LEVEL:
        return 1 - float(np.mean([r["fnr"] for r in rows]))
    return float(np.mean([r["covered"] for r in rows]))


# ------------------------------------------------------------------ validação
def validation(cfg) -> dict:
    bench = load_bench()
    scores = load_preds(preds_dir() / f'{cfg["primary_source"]}.csv')[0]
    # só variantes com a mesma garantia de H1 (consulta inteira) concorrem a primária; crc é secundária (FNR)
    cand_variants = [v for v in cfg["variants"] if v in cfg["primary_candidates"]]
    others = [v for v in cfg["variants"] if v not in cand_variants]
    out = []
    agg = defaultdict(lambda: defaultdict(list))
    for fold in bench.folds:
        cal_all = M.make_queries(bench, scores, fold[cfg["calibration_split"]])
        pairs = sorted({q.pair for q in cal_all})
        for p in pairs:
            inner_cal = [q for q in cal_all if q.pair != p]
            inner_test = [q for q in cal_all if q.pair == p]
            if len(inner_test) < 3:
                continue
            for v in cand_variants + others:
                for a in cfg["alphas"]:
                    rows = M.run_variant(v, inner_cal, inner_test, a)
                    cov = coverage_of(rows, v)
                    size = float(np.mean([r["size"] for r in rows]))
                    out.append({"fold": fold["held_out_pair"], "inner_pair": p, "variant": v, "alpha": a,
                                "n": len(rows), "coverage": cov, "size": size})
                    agg[v][a].append((cov, size, len(rows)))
    write_csv(RES / "m1_validation.csv", out)
    summary = {}
    for v in cand_variants + others:
        summary[v] = {a: {"coverage": float(np.average([c for c, _, n in agg[v][a]], weights=[n for *_, n in agg[v][a]])),
                          "size": float(np.average([s for _, s, n in agg[v][a]], weights=[n for *_, n in agg[v][a]]))}
                      for a in cfg["alphas"]}
    tol = cfg["h1_tolerance"]
    ok = [v for v in cand_variants if all(summary[v][a]["coverage"] >= 1 - a - tol for a in cfg["alphas"])]
    if ok:
        choice = min(ok, key=lambda v: np.mean([summary[v][a]["size"] for a in cfg["alphas"]]))
        reason = "cobertura de validação ok nos 3 alphas; menor tamanho médio"
    else:
        choice = max(cand_variants, key=lambda v: min(summary[v][a]["coverage"] - (1 - a) for a in cfg["alphas"]))
        reason = "nenhuma variante atingiu a cobertura de validação; maior cobertura mínima relativa"
    frozen = {"config_sha256": cfg_hash(), "primary_variant": choice, "reason": reason, "validation": summary,
              "passing_variants": ok}
    FROZEN.write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(frozen, ensure_ascii=False, indent=2))
    return frozen


# ------------------------------------------------------------------ teste
def test(cfg) -> None:
    if not FROZEN.exists():
        raise SystemExit("rode --stage validation antes: o M1 precisa estar congelado")
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    if frozen["config_sha256"] != cfg_hash():
        raise SystemExit("o config mudou depois do congelamento; rode a validação de novo e registre como desvio")
    bench = load_bench()
    qrows, summ = [], []
    for src in sources(cfg):
        path = preds_dir() / f"{src}.csv"
        if not path.exists():
            print(f"[aviso] fonte ausente: {src}")
            continue
        scores = load_preds(path)[0]
        for fold in bench.folds:
            cal = M.make_queries(bench, scores, fold[cfg["calibration_split"]])
            te = M.make_queries(bench, scores, fold["test"])
            for v in cfg["variants"]:
                for a in cfg["alphas"]:
                    runs = [("full", cal)]
                    for s in cfg["seeds"]:
                        rng = np.random.default_rng([s, 7919])
                        idx = rng.choice(len(cal), int(round(cfg["subsample"] * len(cal))), replace=False)
                        runs.append((f"s{s}", [cal[i] for i in sorted(idx)]))
                    for tag, c in runs:
                        for r in M.run_variant(v, c, te, a):
                            qrows.append({"source": src, "variant": v, "alpha": a, "run": tag,
                                          "fold": fold["held_out_pair"], **r})
    write_csv(RES / "m1_queries.csv", qrows)

    # resumo por fonte × variante × alpha (full e média ± dp das seeds)
    by = defaultdict(list)
    for r in qrows:
        by[(r["source"], r["variant"], r["alpha"], r["run"])].append(r)
    for (src, v, a) in sorted({k[:3] for k in by}):
        full = by[(src, v, a, "full")]
        seed_cov = [coverage_of(by[(src, v, a, f"s{s}")], v) for s in cfg["seeds"]]
        seed_size = [np.mean([r["size"] for r in by[(src, v, a, f"s{s}")]]) for s in cfg["seeds"]]
        summ.append({"source": src, "variant": v, "alpha": a, "n_test": len(full),
                     "coverage_full": coverage_of(full, v), "coverage_seed_mean": float(np.mean(seed_cov)),
                     "coverage_seed_sd": float(np.std(seed_cov, ddof=1)),
                     "covered_all_full": float(np.mean([r["covered"] for r in full])),
                     "fnr_full": float(np.mean([r["fnr"] for r in full])),
                     "size_full": float(np.mean([r["size"] for r in full])),
                     "size_median_full": float(np.median([r["size"] for r in full])),
                     "size_seed_mean": float(np.mean(seed_size)),
                     "size_rel_cands": float(np.mean([r["size"] / r["n_cand"] for r in full]))})
    write_csv(RES / "m1_summary.csv", summ)

    # por norma-alvo (primária e todas as variantes, execução full)
    norm_rows = []
    for (src, v, a, run), rows in sorted(by.items()):
        if run != "full":
            continue
        g = defaultdict(list)
        for r in rows:
            g[r["group"]].append(r)
        for norm, rr in sorted(g.items()):
            k = sum(r["covered"] for r in rr)
            lo, hi = M.clopper_pearson(k, len(rr))
            norm_rows.append({"source": src, "variant": v, "alpha": a, "norm": norm, "n": len(rr),
                              "coverage": coverage_of(rr, v), "covered_all": k / len(rr), "cp_lo": lo, "cp_hi": hi,
                              "size": float(np.mean([r["size"] for r in rr]))})
    write_csv(RES / "m1_by_norm.csv", norm_rows)

    # H1 para a fonte e a variante primárias
    from scipy.stats import wilcoxon
    pv = frozen["primary_variant"]
    src = cfg["primary_source"]
    h1 = []
    for a in cfg["alphas"]:
        full = by[(src, pv, a, "full")]
        base = "topk_fnr" if pv in M.FNR_LEVEL else "topk"
        topk = {r["query_key"]: r for r in by[(src, base, a, "full")]}
        cov = coverage_of(full, pv)
        norms = [n for n in norm_rows if n["source"] == src and n["variant"] == pv and n["alpha"] == a]
        share = float(np.mean([n["coverage"] >= 1 - a - cfg["h1_tolerance"] for n in norms]))
        d = np.array([r["size"] - topk[r["query_key"]]["size"] for r in full])
        try:
            p = float(wilcoxon(d, zero_method="wilcox").pvalue) if np.any(d != 0) else 1.0
        except ValueError:
            p = 1.0
        h1.append({"source": src, "variant": pv, "alpha": a, "target": 1 - a, "coverage": cov,
                   "comparator": base, "coverage_topk": coverage_of(list(topk.values()), base),
                   "norms_ok_share": share, "n_norms": len(norms),
                   "coverage_ok": cov >= 1 - a - cfg["h1_tolerance"],
                   "norms_ok": share >= cfg["h1_norm_share"],
                   "size": float(np.mean([r["size"] for r in full])),
                   "size_topk": float(np.mean([r["size"] for r in topk.values()])),
                   "size_diff_median": float(np.median(d)), "wilcoxon_p": p,
                   "smaller_than_topk": bool(np.mean(d) < 0 and p < 0.05)})
    write_csv(RES / "h1.csv", h1)
    for r in h1:
        print(r)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["validation", "test"], required=True)
    a = ap.parse_args()
    cfg = load_cfg()
    (validation if a.stage == "validation" else test)(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
