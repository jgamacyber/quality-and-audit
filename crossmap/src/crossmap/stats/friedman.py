"""Fase 7 — comparação global dos baselines e do B7: Friedman (consultas como blocos, MAP@10) + Nemenyi.

  python -m crossmap.stats.friedman -> results/stats_friedman.csv, results/stats_nemenyi.csv, figures/cd_map10.pdf
"""
from __future__ import annotations

import csv
import json

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, studentized_range

from crossmap.config import ROOT, load_config
from crossmap.eval.compare import FOLD_METHODS, METHODS, METRICS, per_query
from crossmap.eval.data import load_bench, preds_dir
from crossmap.eval.run_eval import load_fold_preds, load_preds

RES = ROOT / "results"


def per_query_all():
    cfg = load_config()
    seeds = cfg["seeds"]
    bench = load_bench()
    qindex = {k: i for i, k in enumerate(sorted(bench.queries))}
    test_keys = [k for f in bench.folds for k in f["test"]]
    fold_of = {k: f["held_out_pair"] for f in bench.folds for k in f["test"]}
    pq = {}
    for name, stem in METHODS.items():
        path = preds_dir() / f"{stem}.csv"
        if path.exists():
            pq[name] = per_query(bench, load_preds(path)[0], test_keys, seeds, qindex)
    for name, pattern in FOLD_METHODS.items():
        per_seed = []
        for path in sorted(preds_dir().glob(pattern + ".csv")):
            by_fold = load_fold_preds(path)
            merged = {k: by_fold[fold_of[k]][k] for k in test_keys if k in by_fold.get(fold_of[k], {})}
            per_seed.append(per_query(bench, merged, test_keys, seeds, qindex))
        if per_seed:
            ok = set.intersection(*[set(d) for d in per_seed])
            pq[name] = {k: np.mean([d[k] for d in per_seed], axis=0) for k in ok}
    common = sorted(set.intersection(*[set(v) for v in pq.values()]))
    return pq, common


def cd_plot(names, avg, cd, path):
    import matplotlib.pyplot as plt
    from crossmap.figures import style as S
    S.apply()
    plt.rcParams["figure.constrained_layout.use"] = False
    k = len(names)
    order = np.argsort(avg)
    fig, ax = plt.subplots(figsize=(S.DOUBLE, (8 + 4.2 * k) * S.MM))
    lo, hi = 1, k
    ax.set_xlim(lo - 0.5, hi + 0.5)
    ax.set_ylim(-1.5, k + 0.5)
    ax.hlines(k, lo, hi, color=S.INK2, lw=0.6)
    for t in range(lo, hi + 1):
        ax.vlines(t, k - 0.1, k + 0.1, color=S.INK2, lw=0.6)
        ax.text(t, k + 0.3, str(t), ha="center", va="bottom", fontsize=7)
    for i, j in enumerate(order):
        y = k - 1 - i
        ax.plot([avg[j], avg[j], hi + 0.2], [k, y, y], color=S.INK2, lw=0.5)
        ax.text(hi + 0.25, y, f"{names[j].replace('_', ' ')}  {avg[j]:.2f}", va="center", fontsize=7, color=S.INK)
    # grupos não distinguíveis: barras horizontais entre métodos a menos de CD
    srt = sorted(avg)
    groups = []
    for i in range(k):
        j = i
        while j + 1 < k and srt[j + 1] - srt[i] < cd:
            j += 1
        if j > i and not any(g[0] <= i and g[1] >= j for g in groups):
            groups.append((i, j))
    for gi, (i, j) in enumerate(groups):
        ax.hlines(-0.4 - 0.3 * gi, srt[i], srt[j], color=S.C[0], lw=2.0)
    ax.hlines(-0.4 - 0.3 * len(groups) - 0.5, lo, lo + cd, color=S.INK, lw=0.8)
    ax.text(lo + cd + 0.1, -0.4 - 0.3 * len(groups) - 0.6, f"CD = {cd:.2f} (Nemenyi, $\\alpha$ = 0.05)", ha="left",
            va="bottom", fontsize=7)
    ax.text(lo, k + 1.6, "Average rank on MAP@10 (1 = best)", va="bottom", fontsize=7, color=S.INK2)
    ax.set_xlim(lo - 0.9, hi + 3.2)
    ax.set_ylim(-0.4 - 0.3 * len(groups) - 0.8, k + 2.9)
    ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    pq, common = per_query_all()
    names = sorted(pq)
    j = METRICS.index("MAP@10")
    X = np.array([[pq[m][k][j] for m in names] for k in common])        # consultas × métodos
    stat, p = friedmanchisquare(*[X[:, i] for i in range(len(names))])
    R = np.vstack([rankdata(-row) for row in X])                          # 1 = melhor; empates pela média
    avg = R.mean(0)
    k, n = len(names), len(common)
    q = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6.0 * n))
    with (RES / "stats_friedman.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "n_queries", "k_methods", "chi2", "p", "nemenyi_q", "cd"])
        w.writerow(["MAP@10", n, k, round(float(stat), 3), float(p), round(float(q), 4), round(float(cd), 4)])
    with (RES / "stats_nemenyi.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "avg_rank", "MAP@10_mean"])
        for i in np.argsort(avg):
            w.writerow([names[i], round(float(avg[i]), 4), round(float(X[:, i].mean()), 4)])
    cd_plot(names, avg, cd, ROOT / "figures" / "cd_map10.pdf")
    print(json.dumps({"chi2": float(stat), "p": float(p), "cd": float(cd), "n": n, "k": k,
                      "ranks": {names[i]: round(float(avg[i]), 2) for i in np.argsort(avg)}}, indent=1))


if __name__ == "__main__":
    main()
