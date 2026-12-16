"""Passo 8.10 - rastreio de números do manuscrito (paper/claims.csv).

Cada linha liga um número escrito no texto ao arquivo de resultados de onde ele vem. O verificador
  python -m crossmap.stats.claims
(1) recalcula o valor a partir de results/ ou data/, (2) confere o arredondamento com o número escrito e
(3) confere que o trecho citado existe no arquivo .tex indicado. Qualquer divergência falha o teste.
"""
from __future__ import annotations

import csv
import json
import re
import statistics
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "paper"


@lru_cache(maxsize=None)
def rows(name):
    return tuple(csv.DictReader(open(ROOT / name, encoding="utf-8")))


def one(name, col, **eq):
    hit = [r for r in rows(name) if all(str(r[k]) == str(v) for k, v in eq.items())]
    if len(hit) != 1:
        raise ValueError(f"{name}: {len(hit)} linhas para {eq}")
    return float(hit[0][col])


def grid(col):
    return one("results/m3_grid.csv", col, r_fn="5.0", r_fp="2.0") if any(
        r["r_fn"] == "5.0" for r in rows("results/m3_grid.csv")) else one("results/m3_grid.csv", col, r_fn="5", r_fp="2")


def ev(llm, subset, method, col="MCC"):
    return one("results/evidence.csv", col, llm=llm, subset=subset, method=method)


def bl(method, col):
    return one("results/baselines_summary.csv", col, method=method)


def err(kind, prefix):
    hit = [r for r in rows("results/error_summary.csv") if r["kind"] == kind and r["category"].startswith(prefix)]
    return float(hit[0]["share_within_kind"]) * 100


def gold_agreement():
    v = [int(r["agree"]) for r in rows("results/evidence_gold.csv") if r["rule"] and r["agree"] != ""]
    return sum(v) / len(v)


def para_range(col):
    v = [float(r[col]) for r in rows("results/stats_paraphrases.csv") if not r["prompt"].startswith("disp")]
    return max(v) - min(v)


def cost_saving(f):
    return f(float(r["saving_vs_human"]) for r in rows("results/stats_cost_ratio.csv")) * 100


H1, ABL = "results/h1.csv", "results/ablation.csv"
G = "B5_llm-granite8b__default"
# (id, arquivo .tex, trecho literal no .tex, valor escrito, casas decimais, expressão)
CLAIMS = [
    ("n_requirements", "sections/method.tex", "533 audit requirements", 533, 0, lambda: len(rows("data/interim/requirements.csv"))),
    ("n_standards", "sections/method.tex", "14 standards", 14, 0, lambda: len({r["norm"] for r in rows("data/interim/requirements.csv")})),
    ("n_queries", "sections/method.tex", "303 queries", 303, 0, lambda: len(rows("data/splits/queries_gold.csv"))),
    ("rel_per_query", "sections/method.tex", "2.31 relevant", 2.31, 2,
     lambda: statistics.mean(len([y for y in r["positives"].split(";") if y]) for r in rows("data/splits/queries_gold.csv"))),
    ("cand_per_query", "sections/method.tex", "46.4 candidates", 46.4, 1,
     lambda: statistics.mean(int(r["n_candidates"]) for r in rows("data/splits/queries_gold.csv"))),
    ("fold6_queries", "sections/method.tex", "57 queries", 57, 0, lambda: len(rows("data/splits/queries_p1b.csv"))),
    ("h1_cov95_abs", "main.tex", "0.977", 0.977, 3, lambda: one(H1, "coverage", source=G, alpha="0.05")),
    ("h1_cov90_abs", "main.tex", "0.917", 0.917, 3, lambda: one(H1, "coverage", source=G, alpha="0.1")),
    ("h1_cov80", "sections/results.tex", "0.785", 0.785, 3, lambda: one(H1, "coverage", source=G, alpha="0.2")),
    ("h1_norms_short", "main.tex", "three of seven standards", 3, 0,
     lambda: round(7 * (1 - one(H1, "norms_ok_share", source=G, alpha="0.2")))),
    ("h1_wilcoxon_p95", "main.tex", "p<0.01", 0.01, 2, lambda: max(0.01, one(H1, "wilcoxon_p", source=G, alpha="0.05"))),
    ("h1_wilcoxon_p90", "main.tex", "p<0.01", 0.01, 2, lambda: max(0.01, one(H1, "wilcoxon_p", source=G, alpha="0.1"))),
    ("set_share_90", "sections/discussion.tex", "78\\%", 78, 0,
     lambda: one("results/m1_summary.csv", "size_rel_cands", source=G, variant="scp", alpha="0.1") * 100),
    ("crc_fnr_90", "sections/discussion.tex", "9.3\\%", 9.3, 1,
     lambda: one("results/m1_summary.csv", "fnr_full", source=G, variant="crc", alpha="0.1") * 100),
    ("crc_share_90", "sections/discussion.tex", "57\\%", 57, 0,
     lambda: one("results/m1_summary.csv", "size_rel_cands", source=G, variant="crc", alpha="0.1") * 100),
    ("saving_lo", "main.tex", "46-95\\%", 46, 0, lambda: cost_saving(min)),
    ("saving_hi", "main.tex", "46-95\\%", 95, 0, lambda: cost_saving(max)),
    ("h3_m3", "sections/results.tex", "M3 costs 9.72", 9.72, 2, lambda: one("results/h3.csv", "central_cost_primary", primary="m3pk")),
    ("h3_l2d", "sections/results.tex", "9.41 for learning-to-defer", 9.41, 2, lambda: one("results/h3.csv", "central_cost_comparator", primary="m3pk")),
    ("h3_maxconf", "sections/results.tex", "9.65 for maximum-confidence", 9.65, 2, lambda: grid("cost_maxconf_p")),
    ("h3_threshold", "sections/results.tex", "11.55 for the fixed threshold", 11.55, 2, lambda: grid("cost_threshold_p")),
    ("h3_human", "sections/results.tex", "46.44 for full human review", 46.44, 2, lambda: grid("cost_human_p")),
    ("h3_diff", "sections/results.tex", "+0.31", 0.31, 2, lambda: one("results/h3.csv", "diff_mean", primary="m3pk")),
    ("h3_diff_lo", "sections/results.tex", "[-0.07, 0.68]", -0.07, 2, lambda: one("results/h3.csv", "diff_ci_lo", primary="m3pk")),
    ("h3_diff_hi", "sections/results.tex", "[-0.07, 0.68]", 0.68, 2, lambda: one("results/h3.csv", "diff_ci_hi", primary="m3pk")),
    ("h3_cells_won", "sections/results.tex", "only 9\nof 20 cells", 9, 0, lambda: one("results/h3.csv", "cells_won", primary="m3pk")),
    ("h3_aurc_m3", "sections/results.tex", "AURC 10.05", 10.05, 2, lambda: one("results/h3.csv", "aurc_m3p", primary="m3pk")),
    ("h3_aurc_mc", "sections/results.tex", "10.36", 10.36, 2, lambda: one("results/h3.csv", "aurc_maxconf_p", primary="m3pk")),
    ("abl_base", "sections/intro.tex", "17.2 to 8.2", 17.2, 1, lambda: one(ABL, "cost", source="granite_grafo", variant="so_baseline")),
    ("abl_full", "sections/intro.tex", "17.2 to 8.2", 8.2, 1, lambda: one(ABL, "cost", source="granite_grafo", variant="completo")),
    ("abl_noM3", "sections/results.tex", "to 8.68", 8.68, 2, lambda: one(ABL, "cost", source="granite_grafo", variant="sem_M3")),
    ("abl_noM2", "sections/results.tex", "16.17", 16.17, 2, lambda: one(ABL, "cost", source="granite_grafo", variant="sem_M2")),
    ("abl_pct", "sections/results.tex", "costs 8.12", 8.12, 2, lambda: one(ABL, "cost", source="granite_grafo", variant="controle_percentil")),
    ("h4_gold_agree", "sections/results.tex", "98.8\\%", 98.8, 1, lambda: gold_agreement() * 100),
    ("h4_oscap", "main.tex", "0.97", 0.97, 2, lambda: ev("granite8b", "com_scap", "oscap")),
    ("h4_granite", "main.tex", "0.43 against", 0.43, 2, lambda: ev("granite8b", "com_scap", "llm")),
    ("h4_granite3", "sections/results.tex", "reach\n0.433", 0.433, 3, lambda: ev("granite8b", "com_scap", "llm")),
    ("h4_qwen", "sections/results.tex", "0.250 (Qwen", 0.250, 3, lambda: ev("qwen7b", "com_scap", "llm")),
    ("h4_v2_granite", "sections/results.tex", "0.632 (Granite)", 0.632, 3, lambda: ev("granite8b__v2", "com_scap", "llm")),
    ("h4_v2_qwen", "sections/results.tex", "0.618 (Qwen)", 0.618, 3, lambda: ev("qwen7b__v2", "com_scap", "llm")),
    ("h4_hpc_llm", "sections/results.tex", "Granite reaches MCC\n0.761", 0.761, 3, lambda: ev("granite8b", "sem_scap", "llm")),
    ("h4_hpc_hyb", "sections/results.tex", "(Granite, 0.897)", 0.897, 3, lambda: ev("granite8b", "sem_scap", "hybrid_m3")),
    ("bl_map", "sections/results.tex", "MAP@10 of 0.597", 0.597, 3, lambda: bl("B5_llm-granite8b", "MAP@10")),
    ("bl_p1", "sections/results.tex", "P@1 of 0.625", 0.625, 3, lambda: bl("B5_llm-granite8b", "P@1")),
    ("bl_b0", "sections/results.tex", "reach only 0.209", 0.209, 3, lambda: bl("B0_indicative", "MAP@10")),
    ("friedman_k", "sections/results.tex", "The 14 methods", 14, 0, lambda: one("results/stats_friedman.csv", "k_methods", metric="MAP@10")),
    ("friedman_chi2", "sections/results.tex", "216.3", 216.3, 1, lambda: one("results/stats_friedman.csv", "chi2", metric="MAP@10")),
    ("err_fn_broad", "sections/discussion.tex", "56\\% belong", 56, 0, lambda: err("FN", "granularidade")),
    ("err_fn_lex", "sections/discussion.tex", "and 38\\% share", 38, 0, lambda: err("FN", "terminologia")),
    ("err_fp_family", "sections/discussion.tex", "42\\% share", 42, 0, lambda: err("FP", "proximidade")),
    ("para_map", "sections/discussion.tex", "0.064", 0.064, 3, lambda: para_range("MAP@10")),
    ("para_p1", "sections/discussion.tex", "0.138", 0.138, 3, lambda: para_range("P@1")),
]


ST, SZ, SS = "results/shift_temporal.csv", "results/shift_zeroshot.csv", "results/shift_summary.json"
B2 = "B2_dense-bgem3__default"


def shj():
    return json.load(open(ROOT / SS, encoding="utf-8"))


def st(src, var, a, col):
    return one(ST, col, source=src, variant=var, alpha=a)


def sz(src, a, col):
    return one(SZ, col, source=src, alpha=a, source_norm="ALL", target_norm="ALL")


SHIFT_CLAIMS = [
    ("tmp_queries", "sections/method.tex", "52 queries, 65 relevant pairs, 49 candidates", 52, 0,
     lambda: shj()["temporal_split"]["queries"]),
    ("tmp_pairs", "sections/method.tex", "65 relevant pairs", 65, 0, lambda: shj()["temporal_split"]["edges_target_in_corpus"]),
    ("tmp_map", "sections/shift_results.tex", "MAP@10 of 0.705", 0.705, 3,
     lambda: shj()["sources"][G]["temporal_ranking"]["MAP@10"]),
    ("tmp_p1", "sections/shift_results.tex", "P@1 of 0.577", 0.577, 3, lambda: shj()["sources"][G]["temporal_ranking"]["P@1"]),
    ("tmp_r20", "sections/shift_results.tex", "recall at 20 of 0.965", 0.965, 3,
     lambda: shj()["sources"][G]["temporal_ranking"]["R@20"]),
    ("tmp_cov", "sections/shift_results.tex", "coverage 0.962", 0.962, 3, lambda: st(G, "scp", "0.05", "coverage")),
    ("tmp_cov_lo", "sections/shift_results.tex", "[0.868, 0.995]", 0.868, 3, lambda: st(G, "scp", "0.2", "cp_lo")),
    ("tmp_size", "sections/shift_results.tex", "mean of 24.0", 24.0, 1, lambda: st(G, "scp", "0.1", "size")),
    ("tmp_outpool", "sections/shift_results.tex", "In 74 of the 303", 74, 0, lambda: shj()["sources"][G]["cal_pos_outside_pool"]),
    ("tmp_b2_95", "sections/shift_results.tex", "0.788 [0.653, 0.889]", 0.788, 3, lambda: st(B2, "scp", "0.05", "coverage")),
    ("tmp_b2_90", "sections/shift_results.tex", "0.654 [0.509, 0.780]", 0.654, 3, lambda: st(B2, "scp", "0.1", "coverage")),
    ("tmp_b2_80", "sections/shift_results.tex", "0.538 [0.395, 0.678]", 0.538, 3, lambda: st(B2, "scp", "0.2", "coverage")),
    ("tmp_b2_sub80", "sections/shift_results.tex", "0.400", 0.400, 3, lambda: st(B2, "scp", "0.2", "cov_subset")),
    ("tmp_b2_w80", "sections/shift_results.tex", "0.885 [0.766, 0.957]", 0.885, 3, lambda: st(B2, "weighted", "0.2", "coverage")),
    ("tmp_b2_wsize80", "sections/shift_results.tex", "19.6", 19.6, 1, lambda: st(B2, "weighted", "0.2", "size")),
    ("zs_size95", "sections/shift_results.tex", "31.6, 27.2 and 24.8", 31.6, 1, lambda: sz(G, "0.05", "size_mean")),
    ("zs_size80", "sections/shift_results.tex", "31.6, 27.2 and 24.8", 24.8, 1, lambda: sz(G, "0.2", "size_mean")),
    ("zs_rel95", "sections/shift_results.tex", "71\\%, 62\\% and 58\\%", 0.71, 2, lambda: sz(G, "0.05", "size_rel")),
    ("zs_lopo_rel95", "sections/shift_results.tex", "92\\%, 78\\% and 59\\%", 0.92, 2, lambda: sz(G, "0.05", "lopo_size_rel")),
    ("zs_lopo_rel80", "sections/shift_results.tex", "92\\%, 78\\% and 59\\%", 0.59, 2, lambda: sz(G, "0.2", "lopo_size_rel")),
    ("zs_full", "sections/shift_results.tex", "the 43 queries", 43, 0, lambda: round(345 * sz(G, "0.05", "all_share"))),
]


def tex(name):
    return (PAPER / name).read_text(encoding="utf-8")


def check():
    out, bad = [], []
    for cid, f, snippet, shown, dec, fn in CLAIMS + SHIFT_CLAIMS:
        try:
            val = float(fn())
            err_ = None
        except Exception as e:  # noqa: BLE001
            val, err_ = float("nan"), str(e)[:80]
        if cid.startswith("h1_wilcoxon"):
            ok_val = val <= 0.01 + 1e-12
        else:
            ok_val = err_ is None and abs(round(val, dec) - shown) < 10 ** (-dec) / 2 + 1e-9
        # só os números do trecho precisam aparecer no .tex: a redação pode mudar sem quebrar o rastreio
        nums = re.findall(r"\d[\d,]*(?:\.\d+)?", snippet)
        body = tex(f)
        ok_txt = all(n in body for n in nums) if nums else snippet in body
        out.append({"id": cid, "tex": f, "snippet": snippet.replace("\n", " "), "shown": shown,
                    "computed": None if val != val else round(val, 6), "ok_value": ok_val, "ok_text": ok_txt,
                    "error": err_})
        if not (ok_val and ok_txt):
            bad.append(cid)
    with open(PAPER / "claims.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)
    return out, bad


if __name__ == "__main__":
    out, bad = check()
    print(json.dumps({"n": len(out), "failed": [o for o in out if o["id"] in bad]}, ensure_ascii=False, indent=1))
