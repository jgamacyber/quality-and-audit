"""Fase 5 — métricas e H4 a partir de results/evidence_gold.csv e results/evidence_preds/<llm>.csv.

  python -m crossmap.evidence.evaluate -> results/evidence.csv, evidence_by_prevalence.csv, evidence_by_control.csv, h4.csv
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict

import numpy as np
import yaml

from crossmap.config import ROOT
from crossmap.eval.metrics import apply_platt, fit_platt
from crossmap.method import deferral as D

CFG = ROOT / "configs" / "evidence.yaml"
RES = ROOT / "results"
RFN, RFP = 5.0, 2.0


def mcc(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp, tn = np.sum(y & p), np.sum(~y & ~p)
    fp, fn = np.sum(~y & p), np.sum(y & ~p)
    d = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return float((tp * tn - fp * fn) / d) if d else 0.0


def f1(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp = np.sum(y & p)
    return float(2 * tp / (2 * tp + np.sum(~y & p) + np.sum(y & ~p))) if (y.any() or p.any()) else 1.0


def bacc(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tpr = np.mean(p[y]) if y.any() else np.nan
    tnr = np.mean(~p[~y]) if (~y).any() else np.nan
    return float(np.nanmean([tpr, tnr]))


def boot_ci(rows, fn, n=10000, seed=0):
    """IC 95% por bootstrap de INSTÂNCIAS (itens da mesma instância não são independentes)."""
    by = defaultdict(list)
    for r in rows:
        by[r["instance"]].append(r)
    keys = sorted(by)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        smp = [r for k in rng.choice(keys, len(keys)) for r in by[k]]
        vals.append(fn(smp))
    return [float(x) for x in np.percentile(vals, [2.5, 97.5])]


def load(cfg, llm):
    gold = list(csv.DictReader(open(RES / "evidence_gold.csv", encoding="utf-8")))
    preds = {r["item"]: float(r["score"]) for r in csv.DictReader(open(RES / "evidence_preds" / f"{llm}.csv"))}
    rows = []
    for g in gold:
        item = f"{g['instance']}|{g['fault']}"
        rows.append({**g, "item": item, "y": int(g["noncompliant_gold"]), "s": preds[item],
                     "rep": int(g["replicate"]), "has_scap": g["oscap_noncompliant"] != ""})
    return rows


def predict(cfg, rows):
    cal = [r for r in rows if r["rep"] in cfg["split"]["calibration_replicates"]]
    pl = fit_platt(np.array([r["s"] for r in cal]), np.array([r["y"] for r in cal], float))
    for r in rows:
        r["p"] = float(apply_platt(np.array([r["s"]]), pl)[0])
        r["llm"] = int(r["p"] >= 0.5)
        r["oscap"] = int(r["oscap_noncompliant"]) if r["has_scap"] else None
        r["hybrid"] = r["oscap"] if r["has_scap"] else r["llm"]
    # M3 (m3pk) nos itens julgados pelo LLM no híbrido: kappa na calibração
    llm_cal = [r for r in cal if not r["has_scap"]]
    grid = np.round(np.linspace(0.25, 2.0, 15), 4)

    def cost(rs, kappa):
        p = np.array([r["p"] for r in rs])
        y = np.array([r["y"] for r in rs], bool)
        c_acc, c_rej = (1 - p) * RFP, p * RFN          # "aceitar" = declarar não conforme
        dfr = np.minimum(c_acc, c_rej) > kappa
        return D.pair_realized((c_acc <= c_rej) & ~dfr, dfr, y, RFP, RFN).sum(), dfr
    kappa = float(min(grid, key=lambda k: cost(llm_cal, k)[0])) if llm_cal else 1.0
    for r in rows:
        if r["has_scap"]:
            r["hybrid_m3"], r["deferred"] = r["oscap"], 0
        else:
            c_acc, c_rej = (1 - r["p"]) * RFP, r["p"] * RFN
            r["deferred"] = int(min(c_acc, c_rej) > kappa)
            r["hybrid_m3"] = r["y"] if r["deferred"] else int(c_acc <= c_rej)   # o auditor decide certo
    return kappa


def metrics(rows, method):
    rs = [r for r in rows if r.get(method) is not None]
    y = [r["y"] for r in rs]
    p = [r[method] for r in rs]
    return {"n": len(rs), "MCC": mcc(y, p), "F1": f1(y, p), "BA": bacc(y, p)}


def main():
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    out, by_prev, by_ctrl, h4 = [], [], [], []
    cat = yaml.safe_load((ROOT / cfg["catalog"]).read_text(encoding="utf-8"))
    ctrl_of = {f["id"]: [f"{n} {c}" for n, v in f["controls"].items() for c in v] for f in cat["faults"]}
    names = list(cfg["llms"]) + [f"{m}__v2" for m in cfg.get("exploratory", {}).get("llms", [])]
    for llm in names:
        path = RES / "evidence_preds" / f"{llm}.csv"
        if not path.exists():
            continue
        rows = load(cfg, llm)
        kappa = predict(cfg, rows)
        test = [r for r in rows if r["rep"] in cfg["split"]["test_replicates"]]
        for subset, rs in (("todos", test), ("com_scap", [r for r in test if r["has_scap"]]),
                           ("sem_scap", [r for r in test if not r["has_scap"]])):
            for m in cfg["methods"]:
                mm = metrics(rs, m)
                if mm["n"] == 0:
                    continue
                ci = boot_ci([r for r in rs if r.get(m) is not None],
                             lambda s, m=m: mcc([r["y"] for r in s], [r[m] for r in s]), n=cfg["bootstrap"])
                out.append({"llm": llm, "subset": subset, "method": m, **mm, "MCC_lo": ci[0], "MCC_hi": ci[1],
                            "deferred_share": float(np.mean([r["deferred"] for r in rs])) if m == "hybrid_m3" else 0.0,
                            "kappa": kappa if m == "hybrid_m3" else ""})
        for prev in sorted({r["prevalence"] for r in test}):
            for m in cfg["methods"]:
                mm = metrics([r for r in test if r["prevalence"] == prev], m)
                by_prev.append({"llm": llm, "prevalence": prev, "method": m, **mm})
        ctrls = sorted({c for r in test for c in ctrl_of[r["fault"]]})
        for c in ctrls:
            rs = [r for r in test if c in ctrl_of[r["fault"]]]
            for m in ("oscap", "llm", "hybrid"):
                mm = metrics(rs, m)
                if mm["n"]:
                    by_ctrl.append({"llm": llm, "control": c, "method": m, **mm})
        sc = [r for r in test if r["has_scap"]]
        a = metrics(sc, "llm")
        ci = boot_ci(sc, lambda s: mcc([r["y"] for r in s], [r["llm"] for r in s]), n=cfg["bootstrap"])
        h4.append({"llm": llm, "hypothesis": "H4a" if "__v2" not in llm else "H4a-exploratória (prompt v2)", "MCC_llm_scap": a["MCC"], "ci_lo": ci[0], "ci_hi": ci[1],
                   "MCC_oscap": metrics(sc, "oscap")["MCC"], "threshold": cfg["h4"]["scap_items_llm_mcc_min"],
                   "confirmed": a["MCC"] >= cfg["h4"]["scap_items_llm_mcc_min"]})
    for name, rows in (("evidence.csv", out), ("evidence_by_prevalence.csv", by_prev),
                       ("evidence_by_control.csv", by_ctrl), ("h4.csv", h4)):
        with (RES / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            for r in rows:
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(json.dumps(h4, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
