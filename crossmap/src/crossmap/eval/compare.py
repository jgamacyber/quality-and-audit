"""Comparações pareadas por consulta entre métodos (Fase 3): MAP@10 e P@1 no teste de cada dobra LOPO.

Para cada consulta de teste, a métrica é a média sobre as 5 seeds de desempate. A diferença entre dois métodos é
testada com permutação por troca de sinal (pareada, 20.000 reamostras, bilateral) e o IC de 95% vem de bootstrap
percentil (10.000 reamostras). Correção de Holm sobre a família de comparações definida em COMPARISONS.

Uso: python -m crossmap.eval.compare   ->  results/phase3_paired.csv e results/phase3_by_pair.csv
"""
from __future__ import annotations

import csv

import numpy as np

from crossmap.config import ROOT, load_config
from crossmap.eval.data import load_bench, preds_dir
from crossmap.eval.metrics import rank_candidates, ranking_metrics
from crossmap.eval.run_eval import load_fold_preds, load_preds

METHODS = {
    "B1b_tfidf": "B1b_tfidf__default", "B2_bgem3": "B2_dense-bgem3__default", "B2_e5L": "B2_dense-e5L__default",
    "B3_rerank": "B3_rerank-bgerr__default",
    "B4_qwen": "B4_llm-qwen7b__default", "B5_qwen": "B5_llm-qwen7b__default", "B6_qwen": "B6_llm-qwen7b__default",
    "B4_granite": "B4_llm-granite8b__default", "B5_granite": "B5_llm-granite8b__default",
    "B6_granite": "B6_llm-granite8b__default",
    "B4_phi": "B4_llm-phi35mini__default", "B5_phi": "B5_llm-phi35mini__default", "B6_phi": "B6_llm-phi35mini__default",
}
# família de comparações fixada antes de olhar os números por consulta
COMPARISONS = [
    ("B2_bgem3", "B1b_tfidf"),        # denso vs léxico
    ("B3_rerank", "B2_bgem3"),        # reranker vs denso
    ("B4_qwen", "B2_bgem3"), ("B4_granite", "B2_bgem3"),   # LLM zero-shot vs melhor denso
    ("B5_qwen", "B4_qwen"), ("B5_granite", "B4_granite"),  # efeito do few-shot
    ("B6_qwen", "B4_qwen"), ("B6_granite", "B4_granite"),  # efeito do contexto oficial
]
# Fase 3b: família separada (Holm só dentro dela), fixada antes de existirem predições do B7
COMPARISONS_3B = [
    ("B7_bienc", "B2_bgem3"),          # ajuste contrastivo vs o mesmo modelo sem ajuste
    ("B7_bienc", "B4_granite"),        # bi-encoder ajustado vs melhor LLM zero-shot
]
FOLD_METHODS = {"B7_bienc": "B7_bienc-bgem3ft__s*"}   # um modelo por fold; média sobre as seeds de treino
METRICS = ["MAP@10", "P@1"]


def per_query(bench, scores, keys, seeds, qindex):
    out = {}
    for k in keys:
        if k not in scores:
            continue
        cands = bench.candidates(k)
        s = np.array([scores[k].get(c, -1e9) for c in cands])
        vals = []
        for seed in seeds:
            m = ranking_metrics(rank_candidates(cands, s, np.random.default_rng([seed, qindex[k]])),
                                bench.queries[k]["positives"])
            vals.append([m[x] for x in METRICS])
        out[k] = np.mean(vals, axis=0)
    return out


def signflip_p(d, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    flips = rng.choice([-1.0, 1.0], size=(n, len(d)))
    return float((np.abs((flips * d).mean(1)) >= obs - 1e-12).mean())


def boot_ci(d, n=10000, seed=1):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    return np.percentile(d[idx].mean(1), [2.5, 97.5])


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def main() -> int:
    cfg = load_config()
    seeds = cfg["seeds"]
    bench = load_bench()
    qindex = {k: i for i, k in enumerate(sorted(bench.queries))}
    test_keys, pair_of = [], {}
    for f in bench.folds:
        for k in f["test"]:
            test_keys.append(k)
            pair_of[k] = f["held_out_pair"]
    pq = {}
    for name, stem in METHODS.items():
        path = preds_dir() / f"{stem}.csv"
        if path.exists():
            pq[name] = per_query(bench, load_preds(path)[0], test_keys, seeds, qindex)
    fold_of_test = {k: f["held_out_pair"] for f in bench.folds for k in f["test"]}
    for name, pattern in FOLD_METHODS.items():
        files = sorted(preds_dir().glob(pattern + ".csv"))
        if not files:
            continue
        per_seed = []
        for path in files:
            by_fold = load_fold_preds(path)
            merged = {k: by_fold[fold_of_test[k]][k] for k in test_keys if k in by_fold.get(fold_of_test[k], {})}
            per_seed.append(per_query(bench, merged, test_keys, seeds, qindex))
        keys_ok = set.intersection(*[set(d) for d in per_seed])
        pq[name] = {k: np.mean([d[k] for d in per_seed], axis=0) for k in keys_ok}
    common = sorted(set.intersection(*[set(v) for v in pq.values()]))
    pairs = sorted(set(pair_of.values()))

    with (ROOT / "results" / "phase3_by_pair.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "metric", "ALL"] + pairs)
        for name in pq:
            for j, met in enumerate(METRICS):
                allv = np.mean([pq[name][k][j] for k in common])
                byp = [np.mean([pq[name][k][j] for k in common if pair_of[k] == p]) for p in pairs]
                w.writerow([name, met, f"{allv:.4f}"] + [f"{x:.4f}" for x in byp])

    rows = []
    for fam, comps in (("3a", COMPARISONS), ("3b", COMPARISONS_3B)):
        for a, b in comps:
            if a not in pq or b not in pq:
                continue
            for j, met in enumerate(METRICS):
                d = np.array([pq[a][k][j] - pq[b][k][j] for k in common])
                lo, hi = boot_ci(d)
                rows.append({"family": fam, "A": a, "B": b, "metric": met, "n": len(d),
                             "mean_A": np.mean([pq[a][k][j] for k in common]),
                             "mean_B": np.mean([pq[b][k][j] for k in common]), "diff": d.mean(), "ci_lo": lo,
                             "ci_hi": hi, "wins": int((d > 1e-9).sum()), "losses": int((d < -1e-9).sum()),
                             "p": signflip_p(d)})
    for fam, met in [(f, m) for f in ("3a", "3b") for m in METRICS]:
        sub = [r for r in rows if r["metric"] == met and r["family"] == fam]
        if not sub:
            continue
        for r, pa in zip(sub, holm(np.array([r["p"] for r in sub]))):
            r["p_holm"] = pa
    with (ROOT / "results" / "phase3_paired.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"consultas de teste comuns: {len(common)}")
    for r in rows:
        print(f'[{r["family"]}] {r["metric"]:7s} {r["A"]:11s} vs {r["B"]:10s} Δ={r["diff"]:+.4f} IC95=[{r["ci_lo"]:+.4f},{r["ci_hi"]:+.4f}] '
              f'V/D={r["wins"]}/{r["losses"]} p={r["p"]:.4f} p_Holm={r["p_holm"]:.4f}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
