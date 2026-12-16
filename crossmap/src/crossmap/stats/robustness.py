"""Fase 7 — robustez e custo (só reanálise de resultados já congelados; nenhum ajuste novo).

  python -m crossmap.stats.robustness -> results/stats_calibration_size.csv, stats_cost_ratio.csv,
                                         stats_cost.csv, stats_robustness_summary.csv
"""
from __future__ import annotations

import csv
import json

import numpy as np

from crossmap.config import ROOT
from crossmap.eval.data import load_bench, preds_dir
from crossmap.eval.run_eval import load_preds
from crossmap.method import conformal as M

RES = ROOT / "results"


def write(name, rows):
    with (RES / name).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def calibration_size(src="B5_llm-granite8b__default", alpha=0.10, fracs=(0.25, 0.5, 0.75, 1.0), reps=50, seed=0):
    """Cobertura e tamanho do scp quando a calibração de cada fold é subamostrada."""
    bench = load_bench()
    sc = load_preds(preds_dir() / f"{src}.csv")[0]
    rng = np.random.default_rng(seed)
    out = []
    folds = [(M.make_queries(bench, sc, f["calibration"]), M.make_queries(bench, sc, f["test"])) for f in bench.folds]
    for fr in fracs:
        covs, sizes, ns = [], [], []
        for _ in range(reps if fr < 1 else 1):
            cov = siz = tot = 0
            for cal, te in folds:
                m = max(5, int(round(fr * len(cal))))
                idx = rng.choice(len(cal), size=m, replace=False) if fr < 1 else np.arange(len(cal))
                tau = M.scp_tau(np.array([cal[i].r for i in idx]), alpha)
                rs = M.evaluate_sets(te, tau)
                cov += sum(r["covered"] for r in rs)
                siz += sum(r["size"] for r in rs)
                tot += len(rs)
                ns.append(m)
            covs.append(cov / tot)
            sizes.append(siz / tot)
        out.append({"source": src, "alpha": alpha, "calib_fraction": fr, "calib_n_mean": float(np.mean(ns)),
                    "coverage_mean": float(np.mean(covs)), "coverage_p05": float(np.percentile(covs, 5)),
                    "coverage_p95": float(np.percentile(covs, 95)), "share_below_target_minus_002":
                    float(np.mean(np.array(covs) < 1 - alpha - 0.02)), "size_mean": float(np.mean(sizes)), "reps": len(covs)})
    return out


def cost_ratio():
    """Resumo da grade de custos do M3 (results/m3_grid.csv): onde a primária vence e quanto se economiza vs revisão."""
    g = list(csv.DictReader(open(RES / "m3_grid.csv", encoding="utf-8")))
    out = []
    for r in g:
        prim = float(r["cost_m3pk"])
        out.append({"r_fn": float(r["r_fn"]), "r_fp": float(r["r_fp"]), "cost_m3pk": prim,
                    "best_comparator": r["best_comparator"], "primary_wins": r["primary_wins"],
                    "saving_vs_human": 1 - prim / float(r["cost_human_p"]), "defer_share_m3pk": float(r["defer_m3pk"])})
    return out


def compute_cost():
    """GPU-h e energia por requisito-consulta, dos manifestos em results/runs e results/graph/runs."""
    out = []
    for path in sorted(list((RES / "runs").glob("*.json")) + list((RES / "graph" / "runs").glob("*.json"))):
        d = json.loads(path.read_text())
        if "wall_time_s" not in d:
            continue
        nq = d.get("n_queries") or 1
        out.append({"run": ("graph/" if "graph" in str(path.parent) else "") + path.stem, "model": d.get("model", ""),
                    "n_queries": nq, "n_prompts": d.get("n_prompts", ""), "wall_h": d["wall_time_s"] / 3600,
                    "energy_kwh": d.get("energy_kwh", float("nan")), "co2_kg": d.get("emissions_kg_co2eq", float("nan")),
                    "gpu_s_per_query": d["wall_time_s"] / nq,
                    "wh_per_query": 1000 * d.get("energy_kwh", float("nan")) / nq})
    return out


def paraphrase_row():
    p = RES / "stats_paraphrases.csv"
    if not p.exists():
        return {"factor": "paráfrases do prompt (5 variantes)", "finding": "não executado", "file": ""}
    r = list(csv.DictReader(open(p, encoding="utf-8")))
    runs = [x for x in r if not x["prompt"].startswith("dispers")]
    maps = [float(x["MAP@10"]) for x in runs]
    p1s = [float(x["P@1"]) for x in runs]
    rho = [float(x["spearman_vs_v1"]) for x in runs if x["prompt"] != "v1"]
    return {"factor": f"paráfrases do prompt (B4 Granite, {len(runs)} redações)",
            "finding": f"MAP@10 {min(maps):.3f}–{max(maps):.3f} (dp {np.std(maps, ddof=1):.3f}); P@1 {min(p1s):.3f}–"
                       f"{max(p1s):.3f} (dp {np.std(p1s, ddof=1):.3f}); Spearman vs original {min(rho):.2f}–{max(rho):.2f}",
            "file": "stats_paraphrases.csv"}


def main():
    cs = calibration_size()
    write("stats_calibration_size.csv", cs)
    cr = cost_ratio()
    write("stats_cost_ratio.csv", cr)
    cc = compute_cost()
    write("stats_cost.csv", cc)
    ev = list(csv.DictReader(open(RES / "evidence_by_prevalence.csv", encoding="utf-8")))
    ab = list(csv.DictReader(open(RES / "ablation.csv", encoding="utf-8")))
    summ = [{"factor": "tamanho da calibração (M1, α 0,10)", "finding":
             "; ".join(f"{r['calib_fraction']:.0%}: cobertura {r['coverage_mean']:.3f} "
                       f"[{r['coverage_p05']:.3f}–{r['coverage_p95']:.3f}]" for r in cs), "file": "stats_calibration_size.csv"},
            {"factor": "razão de custos (M3)", "finding": f"m3pk vence {sum(r['primary_wins'] == 'True' for r in cr)}/{len(cr)} "
             f"células; economia vs revisão integral {min(r['saving_vs_human'] for r in cr):.0%}–"
             f"{max(r['saving_vs_human'] for r in cr):.0%}", "file": "stats_cost_ratio.csv"},
            {"factor": "prevalência de falhas (Fase 5, LLM)", "finding": "; ".join(
                f"{r['llm']} {r['prevalence']}: {float(r['MCC']):.2f}" for r in ev if r["method"] == "llm"),
             "file": "evidence_by_prevalence.csv"},
            {"factor": "troca de LLM (M1+M3 vs baseline)", "finding": "; ".join(
                f"{r['source'].split('_llm-')[-1].split('__')[0]}({r['source'][:2]}): Δ {float(r['d_cost_vs_baseline']):+.2f}"
                for r in ab if r["variant"] == "M1+M3"), "file": "ablation.csv"},
            paraphrase_row()]
    write("stats_robustness_summary.csv", summ)
    for s in summ:
        print(s["factor"], "→", s["finding"])
    tot = sum(r["wall_h"] for r in cc)
    print(f"GPU total registrado: {tot:.1f} h; energia {sum(r['energy_kwh'] for r in cc if r['energy_kwh'] == r['energy_kwh']):.2f} kWh")


if __name__ == "__main__":
    main()
