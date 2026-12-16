"""Análise da avaliação por especialistas (roda quando as três planilhas voltarem preenchidas).

  python -m crossmap.experts.analyze [--returned annotation/kit/returned]
    -> results/expert_eval.csv, results/expert_items.csv,
       paper/sections/experts_results.tex e paper/expert_flag.tex (liga \\expertresultstrue no manuscrito)

Nada é estimado ou preenchido por código: só agrega o que os avaliadores marcaram. Itens sem resposta de pelo menos
dois avaliadores ficam fora das medidas de maioria e entram na contagem de faltantes.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from crossmap.annotation.agreement import krippendorff_alpha_nominal as kalpha
from crossmap.config import ROOT
from crossmap.experts.kit import EVALUATORS, OUT

PAPER = ROOT / "paper"
RES_DIR = ROOT / "results"
OLIR_RELATED = {"equal to", "subset of", "superset of", "intersects with"}


def read(returned: Path):
    ans = defaultdict(dict)          # (task, item) -> {evaluator: (label, conf)}
    for e in EVALUATORS:
        p = returned / f"{e}.xlsx"
        if not p.exists():
            raise SystemExit(f"falta a planilha {p}")
        wb = load_workbook(p, read_only=True)
        for task in ("T1", "T2", "T3"):
            for row in wb[task].iter_rows(min_row=2, values_only=True):
                item, lab, conf = row[0], row[3], row[4]
                if item and lab:
                    ans[(task, item)][e] = (str(lab).strip(), conf)
    return ans


def majority(labels):
    c = Counter(labels).most_common()
    if len(labels) < 2 or (len(c) > 1 and c[0][1] == c[1][1]):
        return None
    return c[0][0]


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x)), replace=True).mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--returned", default=str(OUT / "returned"))
    ap.add_argument("--outdir", default=None, help="só para teste do código: grava tudo nesta pasta")
    a = ap.parse_args(argv)
    global RES_DIR, PAPER
    if a.outdir:
        RES_DIR = PAPER = Path(a.outdir)
        (PAPER / "sections").mkdir(parents=True, exist_ok=True)
    ans = read(Path(a.returned))
    key = {(r["task"], r["item"]): r for r in csv.DictReader(open(OUT / "key.csv", encoding="utf-8"))}
    out, items = [], []

    def units(task, f=lambda s: s):
        return [[f(ans.get((task, it), {}).get(e, (None,))[0]) if ans.get((task, it), {}).get(e) else None
                 for e in EVALUATORS] for (t, it) in key if t == task]

    # T1: relações OLIR (5 classes) e relacionado/não relacionado
    out.append({"task": "T1", "measure": "krippendorff_alpha_5class", "value": kalpha(units("T1"))})
    out.append({"task": "T1", "measure": "krippendorff_alpha_binary",
                "value": kalpha(units("T1", lambda s: None if s is None else (s in OLIR_RELATED)))})
    # T2: conjuntos do M1
    out.append({"task": "T2", "measure": "krippendorff_alpha", "value": kalpha(units("T2"))})
    rel = defaultdict(list)
    for (t, it), k in key.items():
        if t != "T2":
            continue
        m = majority([v[0] for v in ans.get((t, it), {}).values()])
        items.append({"task": t, "item": it, "stratum": k["_stratum"], "majority": m})
        if m is not None:
            rel[k["_stratum"]].append(m == "related")
    for s, v in sorted(rel.items()):
        lo, hi = boot_ci(v)
        out.append({"task": "T2", "measure": f"share_related::{s}", "value": float(np.mean(v)), "ci_lo": lo,
                    "ci_hi": hi, "n": len(v)})
    # T3: veredito técnico
    out.append({"task": "T3", "measure": "krippendorff_alpha", "value": kalpha(units("T3"))})
    agree_ref, agree_llm, cannot = defaultdict(list), defaultdict(list), []
    for (t, it), k in key.items():
        if t != "T3":
            continue
        m = majority([v[0] for v in ans.get((t, it), {}).values()])
        items.append({"task": t, "item": it, "stratum": k["_stratum"], "majority": m})
        if m is None:
            continue
        cannot.append(m == "cannot tell")
        if m == "cannot tell":
            continue
        y = 1 if m == "non-compliant" else 0
        agree_ref[k["_stratum"]].append(y == int(k["_y_ref"]))
        agree_llm[k["_stratum"]].append(y == int(k["_llm"]))
    for s in sorted(agree_ref):
        out.append({"task": "T3", "measure": f"agree_with_reference::{s}", "value": float(np.mean(agree_ref[s])),
                    "n": len(agree_ref[s])})
        out.append({"task": "T3", "measure": f"agree_with_llm::{s}", "value": float(np.mean(agree_llm[s])),
                    "n": len(agree_llm[s])})
    out.append({"task": "T3", "measure": "share_cannot_tell", "value": float(np.mean(cannot)) if cannot else float("nan"),
                "n": len(cannot)})
    out.append({"task": "all", "measure": "items_without_majority",
                "value": sum(1 for x in items if x["majority"] is None)})

    cols = ["task", "measure", "value", "ci_lo", "ci_hi", "n"]
    with open(RES_DIR / "expert_eval.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows([{c: r.get(c, "") for c in cols} for r in out])
    with open(RES_DIR / "expert_items.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["task", "item", "stratum", "majority"])
        w.writeheader()
        w.writerows(items)
    write_tex({r["measure"] if r["task"] != "T2" or "share" in r["measure"] else "T2_alpha": r for r in out}, out)
    (PAPER / "expert_flag.tex").write_text("\\expertresultstrue\n", encoding="utf-8")
    print(f"{len(out)} medidas -> results/expert_eval.csv; subseção gerada")


def write_tex(_, out):
    g = {(r["task"], r["measure"]): r for r in out}
    v = lambda t, m: g[(t, m)]["value"] if (t, m) in g else float("nan")  # noqa: E731
    ng = g.get(("T2", "share_related::set_not_in_gold"), {})
    ctl = g.get(("T2", "share_related::set_in_gold_control"), {})
    t3 = {s: g.get(("T3", f"agree_with_reference::{s}"), {}) for s in ("log_oscap_disagreement", "judge_wrong", "judge_right")}
    txt = rf"""% Gerado por crossmap.experts.analyze a partir das planilhas preenchidas; não editar à mão.
\subsection{{Expert assessment}}\label{{sec:res-experts}}
Agreement among the three experts (Krippendorff's $\alpha$, nominal) was {v('T1', 'krippendorff_alpha_5class'):.2f} for the
five relation types and {v('T1', 'krippendorff_alpha_binary'):.2f} for related versus not related on the zero-shot pairs (T1),
{v('T2', 'krippendorff_alpha'):.2f} on the conformal sets (T2) and {v('T3', 'krippendorff_alpha'):.2f} on the technical verdicts (T3).
Of the members of M1 sets ($\alpha=0.10$) that the official crosswalks do not link, the majority of experts judged
{100 * ng.get('value', float('nan')):.0f}\% related (95\% CI {100 * ng.get('ci_lo', float('nan')):.0f}-{100 * ng.get('ci_hi', float('nan')):.0f}\%, $n={ng.get('n', 0)}$);
for official links shown as controls the share was {100 * ctl.get('value', float('nan')):.0f}\% ($n={ctl.get('n', 0)}$).
On technical evidence, the expert majority agreed with the reference verdict on
{100 * t3['judge_right'].get('value', float('nan')):.0f}\% of items the LLM judged correctly, {100 * t3['judge_wrong'].get('value', float('nan')):.0f}\% of items it judged
incorrectly and {100 * t3['log_oscap_disagreement'].get('value', float('nan')):.0f}\% of the items where the injection log and OpenSCAP disagree;
{100 * v('T3', 'share_cannot_tell'):.0f}\% of items were judged undecidable from the evidence shown.
"""
    (PAPER / "sections" / "experts_results.tex").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
