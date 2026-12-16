"""M3 em duas etapas (validação interna + congelamento; teste uma vez), como o M1.

  python -m crossmap.method.run_m3 --stage validation   -> configs/method/m3.frozen.json, results/m3_validation.csv
  python -m crossmap.method.run_m3 --stage test         -> results/m3_costs.csv, m3_grid.csv, m3_risk_coverage.csv, h3.csv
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
from crossmap.eval.run_eval import calibrate_platt, load_preds
from crossmap.method import conformal as M
from crossmap.method import deferral as D

CFG = ROOT / "configs" / "method" / "m3.yaml"
FROZEN = ROOT / "configs" / "method" / "m3.frozen.json"
RES = ROOT / "results"


def cfg_hash():
    return hashlib.sha256(CFG.read_bytes()).hexdigest()


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))      # linhas heterogêneas (ex.: kappa só no m3pk)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})


def prepare(bench, scores, cal_keys, test_keys, alpha):
    """Probabilidades calibradas (Platt na calibração) + conjunto conforme scp (alpha) para cada consulta."""
    cal_q = M.make_queries(bench, scores, cal_keys)
    te_q = M.make_queries(bench, scores, test_keys)
    s_cal = np.concatenate([q.scores for q in cal_q])
    y_cal = np.concatenate([q.pos for q in cal_q]).astype(float)
    tau = M.scp_tau(np.array([q.r for q in cal_q]), alpha)

    def to_qp(qs):
        out = []
        for q in qs:
            p = calibrate_platt(s_cal, y_cal, q.scores)
            out.append(D.QP(q.key, q.group, p, q.pos, in_set=q.scores >= tau))
        return out

    cal_qp, te_qp = to_qp(cal_q), to_qp(te_q)
    outside = np.concatenate([~q.in_set for q in cal_qp])
    pos = np.concatenate([q.pos for q in cal_qp])
    out_rate = float((pos[outside].sum() + 0.5) / (outside.sum() + 1.0)) if outside.any() else 0.0
    return cal_qp, te_qp, out_rate


def costs(pol, cal_qp, te_qp, rfp, rfn, out_rate):
    fn = D.pair_policy_costs if (pol.endswith("_p") or pol in ("m3p", "m3pk", "m3pc")) else D.policy_costs
    return fn(pol, cal_qp, te_qp, rfp, rfn, out_rate)


def validation(cfg):
    bench = load_bench()
    scores = load_preds(preds_dir() / f'{cfg["source"]}.csv')[0]
    rfn, rfp = cfg["central"]
    rows, agg = [], defaultdict(list)
    for fold in bench.folds:
        cal_keys = fold[cfg["calibration_split"]]
        pairs = sorted({bench.queries[k]["pair"] for k in cal_keys})
        for p in pairs:
            inner_cal = [k for k in cal_keys if bench.queries[k]["pair"] != p]
            inner_te = [k for k in cal_keys if bench.queries[k]["pair"] == p]
            if len(inner_te) < 3:
                continue
            cal_qp, te_qp, out_rate = prepare(bench, scores, inner_cal, inner_te, cfg["alpha_set"])
            for pol in cfg["policies"]:
                c = [r["cost"] for r in costs(pol, cal_qp, te_qp, rfp, rfn, out_rate)]
                rows.append({"fold": fold["held_out_pair"], "inner_pair": p, "policy": pol, "n": len(c),
                             "cost": float(np.mean(c))})
                agg[pol] += c
    write_csv(RES / "m3_validation.csv", rows)
    mean = {pol: float(np.mean(v)) for pol, v in agg.items()}
    cands = cfg["primary_candidates"]
    best = min(mean[c] for c in cands)
    choice = next(c for c in cands if mean[c] <= best * 1.005)
    frozen = {"config_sha256": cfg_hash(), "primary_policy": choice, "validation_central_cost": mean,
              "rule": "menor custo de validação na célula central; empate relativo < 0,5% -> primeira candidata"}
    FROZEN.write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(frozen, ensure_ascii=False, indent=2))


def test(cfg):
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    if frozen["config_sha256"] != cfg_hash():
        raise SystemExit("config do M3 mudou depois do congelamento")
    bench = load_bench()
    scores = load_preds(preds_dir() / f'{cfg["source"]}.csv')[0]
    prepared = []
    for fold in bench.folds:
        prepared.append((fold["held_out_pair"],) + prepare(bench, scores, fold[cfg["calibration_split"]],
                                                           fold["test"], cfg["alpha_set"]))
    cost_rows = []
    for rfn in cfg["r_fn"]:
        for rfp in cfg["r_fp"]:
            for pol in cfg["policies"] + cfg["secondary_query_policies"]:
                for fname, cal_qp, te_qp, out_rate in prepared:
                    for r in costs(pol, cal_qp, te_qp, rfp, rfn, out_rate):
                        cost_rows.append({"r_fn": rfn, "r_fp": rfp, "policy": pol, "fold": fname, **r})
    write_csv(RES / "m3_costs.csv", cost_rows)
    by = defaultdict(dict)
    for r in cost_rows:
        by[(r["r_fn"], r["r_fp"], r["policy"])][r["key"]] = r
    grid = []
    prim = frozen["primary_policy"]
    comps = [p for p in cfg["policies"] if p not in cfg["primary_candidates"]]
    wins = 0
    for rfn in cfg["r_fn"]:
        for rfp in cfg["r_fp"]:
            allp = cfg["policies"] + cfg["secondary_query_policies"]
            means = {p: float(np.mean([r["cost"] for r in by[(rfn, rfp, p)].values()])) for p in allp}
            defer = {p: float(np.mean([r["deferred"] for r in by[(rfn, rfp, p)].values()])) for p in allp}
            best_comp = min(comps, key=lambda p: means[p])
            win = means[prim] <= means[best_comp]
            wins += win
            grid.append({"r_fn": rfn, "r_fp": rfp, **{f"cost_{p}": means[p] for p in allp},
                         **{f"defer_{p}": defer[p] for p in allp}, "best_comparator": best_comp,
                         "primary_wins": bool(win)})
    write_csv(RES / "m3_grid.csv", grid)
    # risco-cobertura (célula central, por consulta): confiança = -custo esperado (m3p) ou a da política
    rfn, rfp = cfg["central"]
    rc_rows, aurc = [], {}
    auto = {}
    for fname, cal_qp, te_qp, out_rate in prepared:
        for q in te_qp:
            acc, dfr, ec = D.pair_decide(q.p, rfp, rfn)
            c = D.pair_realized(acc, np.zeros(len(q.p), bool), q.pos, rfp, rfn)   # custo se decidir tudo sozinho
            auto[q.key] = (float(c.sum()), float(-ec.sum()))
    keys_all = sorted(auto)
    for pol, conf in (("m3p", [auto[k][1] for k in keys_all]),
                      ("maxconf_p", [float(np.mean([r["conf"] for r in [by[(rfn, rfp, "maxconf_p")][k]]])) for k in keys_all])):
        cov, risk, a_ = D.risk_coverage(np.array(conf, dtype=float), np.array([auto[k][0] for k in keys_all]))
        aurc[pol] = a_
        rc_rows += [{"policy": pol, "coverage": float(c), "risk": float(r)} for c, r in zip(cov, risk)]
    write_csv(RES / "m3_risk_coverage.csv", rc_rows)
    # H3
    central_rows = [g for g in grid if g["r_fn"] == rfn and g["r_fp"] == rfp][0]
    bc = central_rows["best_comparator"]
    keys = sorted(by[(rfn, rfp, prim)])
    m, lo, hi = D.paired_bootstrap(np.array([by[(rfn, rfp, prim)][k]["cost"] for k in keys]),
                                   np.array([by[(rfn, rfp, bc)][k]["cost"] for k in keys]), n=cfg["bootstrap"])
    share = wins / len(grid)
    h3 = [{"primary": prim, "cells": len(grid), "cells_won": wins, "share_won": share,
           "share_ok": share >= cfg["h3_cell_share"], "central_r_fn": rfn, "central_r_fp": rfp,
           "central_cost_primary": central_rows[f"cost_{prim}"], "central_best_comparator": bc,
           "central_cost_comparator": central_rows[f"cost_{bc}"], "diff_mean": m, "diff_ci_lo": lo,
           "diff_ci_hi": hi, "central_significant": hi < 0, "aurc_m3p": aurc["m3p"],
           "aurc_maxconf_p": aurc["maxconf_p"], "n_test": len(keys)}]
    write_csv(RES / "h3.csv", h3)
    print(json.dumps(h3[0], ensure_ascii=False, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["validation", "test"], required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    (validation if a.stage == "validation" else test)(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
