"""Fase 7 — tabelas LaTeX (booktabs) geradas de results/; incluídas no artigo por \\input. Nada é digitado à mão.

  python -m crossmap.tables.make_tables -> paper/tables/*.tex
"""
from __future__ import annotations

import csv

from crossmap.config import ROOT

RES, OUT = ROOT / "results", ROOT / "paper" / "tables"


def rows(name):
    return list(csv.DictReader(open(RES / name, encoding="utf-8")))


def f(x, d=3):
    try:
        return f"{float(x):.{d}f}"
    except (TypeError, ValueError):
        return "-"


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("≥", r"$\geq$")


def table(name, cols, body, caption, label, spec=None, wide=True):
    env = "table*" if wide else "table"
    spec = spec or ("@{}l" + "r" * (len(cols) - 1) + "@{}")
    lines = [rf"\begin{{{env}}}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{3.5pt}", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{" + spec + "}", r"\toprule", " & ".join(cols) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in body]
    lines += [r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(body)


def main():
    b = rows("baselines_summary.csv")
    nem = {r["method"]: r["avg_rank"] for r in rows("stats_nemenyi.csv")}
    alias = {"B1b_tfidf": "B1b_tfidf", "B2_dense-bgem3": "B2_bgem3", "B2_dense-e5L": "B2_e5L", "B3_rerank-bgerr": "B3_rerank",
             "B7_bienc-bgem3ft": "B7_bienc"}
    for m in ("qwen7b", "granite8b", "phi35mini"):
        for k in ("B4", "B5", "B6"):
            alias[f"{k}_llm-{m}"] = f"{k}_{m.replace('8b', '').replace('7b', '').replace('35mini', '')}"
    body = [[esc(r["method"]), f(r["P@1"]), f(r["R@10"]), f(r["MAP@10"]), f(r["nDCG@10"]), f(r["ECE_platt"]),
             f(nem.get(alias.get(r["method"], ""), ""), 2)] for r in sorted(b, key=lambda r: -float(r["MAP@10"]))]
    n1 = table("baselines", ["Method", "P@1", "R@10", "MAP@10", "nDCG@10", "ECE", "Avg. rank"], body,
               "Baselines, leave-one-pair-out test (303 queries). Avg. rank: Friedman/Nemenyi on MAP@10.", "tab:baselines")
    VERDICT_EN = {"confirmada": "confirmed", "não confirmada": "not confirmed",
                  "exploratória: não confirmada": "exploratory: not confirmed",
                  "exploratória: confirmada": "exploratory: confirmed"}
    h = rows("hypotheses.csv")
    for r in h:
        r["spec"] = (r["spec"].replace("primária", "primary").replace("célula central", "central cell")
                     .replace(" menos ", " minus ").replace("l2d_p", "L2D"))
    body = [[esc(r["hypothesis"]), esc(r["spec"]), f(r["estimate"]), f"[{f(r['ci_lo'])}, {f(r['ci_hi'])}]",
             f(r["p_adj"]) if r["p_adj"] else "-", esc(VERDICT_EN.get(r["verdict"], r["verdict"]))] for r in h]
    n2 = table("hypotheses", ["Hyp.", "Specification", "Estimate", "95\\% CI", "$p_{adj}$", "Verdict"], body,
               "Pre-registered hypotheses (exploratory rows marked).", "tab:hypotheses",
               spec=r"@{}lp{0.2\textwidth}rlrp{0.2\textwidth}@{}")
    e = [r for r in rows("evidence.csv") if r["subset"] in ("com_scap", "sem_scap")]
    body = [[esc(r["llm"]), "SCAP" if r["subset"] == "com_scap" else "HPC", esc(r["method"]), r["n"], f(r["MCC"]),
             f"[{f(r['MCC_lo'])}, {f(r['MCC_hi'])}]", f(r["F1"]), f(r["BA"])] for r in e]
    n3 = table("evidence", ["Judge", "Items", "Method", "n", "MCC", "95\\% CI", "F1", "BA"], body,
               "Evidence verification on the testbed (test replicates). v2 = exploratory prompt.", "tab:evidence")
    a = rows("ablation.csv")
    body = [[esc(r["source"]), esc(r["variant"]), r["n"], f(r["MAP@10"]), f(r["cost"], 2), f(r["coverage"]),
             f(r["set_size"], 1), f"{f(r['d_cost_vs_baseline'], 2)}"] for r in a]
    n4 = table("ablation", ["Source", "Variant", "n", "MAP@10", "Cost", "Cov.", "Set", "$\\Delta$cost"], body,
               "Ablation at the central cost cell ($r_{FN}=5$, $r_{FP}=2$).", "tab:ablation")
    print({"baselines": n1, "hypotheses": n2, "evidence": n3, "ablation": n4})



def benchmark_table():
    """Tabela 1 (passo 8.10): estatísticas do benchmark, lidas de data/ (requisitos, consultas e dobras)."""
    from crossmap.config import ROOT as R
    req = list(csv.DictReader(open(R / "data/interim/requirements.csv", encoding="utf-8")))
    q = list(csv.DictReader(open(R / "data/splits/queries_gold.csv", encoding="utf-8")))
    qb = list(csv.DictReader(open(R / "data/splits/queries_p1b.csv", encoding="utf-8")))
    zs = list(csv.DictReader(open(R / "data/splits/zeroshot_queries.csv", encoding="utf-8")))
    dom = {"ia-segura": "AI security", "controles-tecnicos": "Technical controls", "risco": "Risk management",
           "sgsi-csf": "ISMS / CSF", "privacidade": "Privacy", "hpc": "HPC security"}
    norms = {}
    for r in req:
        norms.setdefault(r["norm"], {"name": r["norm_code"], "guide": r["guide"], "n": 0})["n"] += 1
    in_gold = set()
    for x in q + qb:
        a = x["query_uid"].split("::")[0]
        in_gold |= {a, x["target_norm"]}
    zs_src = {x["query_uid"].split("::")[0] for x in zs}
    rows1 = []
    for k, v in sorted(norms.items(), key=lambda kv: (dom[kv[1]["guide"]], kv[1]["name"])):
        role = "official crosswalk" if k in in_gold else ("zero-shot source" if k in zs_src else "candidate pool only")
        rows1.append([esc(v["name"]), dom[v["guide"]], str(v["n"]), role])
    pairs = {}
    for x in q:
        p = x["norm_pair"].replace("–", "-")
        d = pairs.setdefault(p, [0, 0, 0])
        d[0] += 1; d[1] += len([y for y in x["positives"].split(";") if y]); d[2] += int(x["n_candidates"])
    for x in qb:
        d = pairs.setdefault(x["norm_pair"].replace("\u2013", "-") + " (fold 6)", [0, 0, 0])
        d[0] += 1; d[1] += len([y for y in x["positives"].split(";") if y]); d[2] += int(x["n_candidates"])
    nice = {"AIRMF": "AI RMF", "ISO42001": "ISO/IEC 42001", "CIS81": "CIS Controls", "CSF2": "CSF 2.0",
            "ISO27001": "ISO/IEC 27001", "SP80053": "SP 800-53", "PF": "Privacy Framework"}

    def pname(p):
        suf = " (fold 6)" if p.endswith(" (fold 6)") else ""
        a, b = p.replace(" (fold 6)", "").split("-", 1)
        if suf:
            return esc(nice.get(a, a) + " - " + nice.get(b, b)) + suf
        return esc(nice.get(a, a) + " - " + nice.get(b, b))
    rows2 = [[pname(p), str(d[0]), f"{d[1] / d[0]:.2f}", f"{d[2] / d[0]:.1f}"] for p, d in pairs.items()]
    tot = [sum(d[0] for k, d in pairs.items() if "fold 6" not in k)]
    allq = [x for x in q]
    rel = sum(len([y for y in x["positives"].split(";") if y]) for x in allq) / len(allq)
    cand = sum(int(x["n_candidates"]) for x in allq) / len(allq)
    lines = [r"\begin{table*}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
             rf"\caption{{Benchmark. Top: the {len(norms)} standards and their {len(req)} audit requirements. "
             r"Bottom: queries with official ground truth per pair of standards (folds 1-5 are leave-one-pair-out; "
             r"fold 6 was added before any test run, deviation D2).}", r"\label{tab:benchmark}",
             r"\begin{tabular}{@{}llrl@{}}", r"\toprule", r"Standard & Domain & Requirements & Role \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows1]
    lines += [r"\midrule", rf"Total & & {len(req)} & \\", r"\bottomrule", r"\end{tabular}", r"\par\medskip",
              r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
              r"Pair of standards & Queries & Relevant / query & Candidates / query \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows2]
    lines += [r"\midrule", rf"Folds 1-5 & {tot[0]} & {rel:.2f} & {cand:.1f} \\", r"\bottomrule", r"\end{tabular}",
              r"\end{table*}"]
    (OUT / "benchmark.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(rows1), len(rows2), tot[0], round(rel, 2), round(cand, 1)


SRC_EN = {"B5_llm-granite8b__default": "B5 Granite", "B4_llm-granite8b__default": "B4 Granite",
          "B2_dense-bgem3__default": "B2 bge-m3", "B1b_tfidf__default": "B1b TF-IDF"}


def shift_table():
    """Split temporal CSF 1.1 -> 2.0 (D9): cobertura e tamanho, calibração nas 303 consultas do benchmark."""
    if not (RES / "shift_temporal.csv").exists():
        return 0
    t = rows("shift_temporal.csv")
    order = list(SRC_EN)
    body = []
    for src in order:
        for v in ("scp", "mondrian", "weighted", "topk"):
            rr = [r for r in t if r["source"] == src and r["variant"] == v]
            if not rr:
                continue
            if src != "B5_llm-granite8b__default" and v not in ("scp", "topk"):
                continue
            cells = []
            for a in ("0.05", "0.1", "0.2"):
                r = next(x for x in rr if x["alpha"] == a)
                cells += [f(r["coverage"], 2) + f" [{f(r['cp_lo'], 2)},{f(r['cp_hi'], 2)}]", f(r["size"], 1)]
            body.append([esc(SRC_EN[src]), esc(v)] + cells)
    n = t[0]["n"]
    return table("shift", ["Source", "Variant", "Cov. (0.95)", "Size", "Cov. (0.90)", "Size", "Cov. (0.80)", "Size"],
                 body, f"Temporal split: {n} CSF~1.1 subcategories queried against the 49 CSF~2.0 requirements of the "
                 "corpus, with thresholds calibrated on the 303 benchmark queries. Coverage of the whole query with "
                 "95\\% Clopper-Pearson interval; size = mean set size (of 49).", "tab:shift")


if __name__ == "__main__":
    main()
    print("benchmark", benchmark_table())
    print("shift", shift_table())
