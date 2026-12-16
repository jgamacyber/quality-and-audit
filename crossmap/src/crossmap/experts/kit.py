"""Kit da avaliação por especialistas (desvio D4; tamanhos revistos no desvio D8).

  python -m crossmap.experts.kit   -> annotation/kit/A1.xlsx, A2.xlsx, A3.xlsx (uma planilha por avaliador, cega)
                                      annotation/kit/key.csv (chave; NÃO vai para os avaliadores)

Três tarefas sobre SAÍDAS do sistema e itens do benchmark (os avaliadores não são o objeto medido):
  T1  rotulagem de pares zero-shot (ISO/IEC 27090, SP 800-223, SP 800-234) com as cinco relações do OLIR;
  T2  validade dos conjuntos do M1 (alpha = 0,10): candidatos do conjunto que o gabarito oficial NÃO liga,
      mais um positivo oficial por consulta como controle, todos misturados e sem indicação da origem;
  T3  veredito técnico a partir da mesma evidência que o juiz LLM recebeu (itens de teste), incluindo todas
      as discordâncias entre o registro de injeção e o OpenSCAP.
Cada avaliador recebe os mesmos itens em ordem própria (semente por avaliador). Nenhum dado pessoal é pedido.
"""
from __future__ import annotations

import csv
import json
import random
from collections import defaultdict

import numpy as np
import yaml
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from crossmap.config import ROOT
from crossmap.eval.data import load_bench, preds_dir
from crossmap.eval.run_eval import load_preds
from crossmap.evidence import evaluate as EV
from crossmap.evidence import judge as J
from crossmap.method import conformal as M

OUT = ROOT / "annotation" / "kit"
SEED = 20261213
EVALUATORS = ("A1", "A2", "A3")
N_T1 = {"lexical_top": 150, "b0_indicative": 40, "open_transitive_path": 27, "random_negative_candidate": 23}
N_T2_QUERIES_PER_PAIR, N_T2_NONGOLD = 12, 4
N_T3_WRONG, N_T3_RIGHT = 65, 65
SOURCE, ALPHA = "B5_llm-granite8b__default", 0.10
OLIR = ["equal to", "subset of", "superset of", "intersects with", "not related to"]


def reqs():
    return {r["req_uid"]: r for r in csv.DictReader(open(ROOT / "data/interim/requirements.csv", encoding="utf-8"))}


def show(r):
    return f"{r['norm_code']} {r['ident']}: {r['title']}", r["question"]


def task1(rng):
    blind = {r["pair_id"]: r for r in csv.DictReader(open(ROOT / "annotation/candidates_zeroshot_blind.csv", encoding="utf-8"))}
    key = list(csv.DictReader(open(ROOT / "annotation/candidates_zeroshot_key.csv", encoding="utf-8")))
    by = defaultdict(list)
    for k in key:
        by[k["why_sampled"]].append(k)
    R = reqs()
    items = []
    for stratum, n in N_T1.items():
        pool = sorted(by[stratum], key=lambda x: x["pair_id"])
        for k in rng.sample(pool, min(n, len(pool))):
            ta, qa = show(R[k["uid_a"]])
            tb, qb = show(R[k["uid_b"]])
            items.append({"task": "T1", "item": f"T1-{k['pair_id']}", "A": f"{ta}\n{qa}", "B": f"{tb}\n{qb}",
                          "_stratum": stratum, "_uid_a": k["uid_a"], "_uid_b": k["uid_b"]})
    return items


def task2(rng):
    bench = load_bench()
    scores = load_preds(preds_dir() / f"{SOURCE}.csv")[0]
    cfg = yaml.safe_load(open(ROOT / "configs/method/m1.yaml", encoding="utf-8"))
    R = reqs()
    items = []
    for fold in bench.folds:
        cal = M.make_queries(bench, scores, fold[cfg["calibration_split"]])
        tau = M.scp_tau(np.array([q.r for q in cal]), ALPHA)
        te = M.make_queries(bench, scores, fold["test"])
        te = sorted(te, key=lambda q: q.key)
        for q in rng.sample(te, min(N_T2_QUERIES_PER_PAIR, len(te))):
            cands = bench.candidates(q.key)
            inset = [c for c, s, p in zip(cands, q.scores, q.pos) if s >= tau]
            nongold = [c for c in inset if c not in bench.queries[q.key]["positives"]]
            gold_in = [c for c in inset if c in bench.queries[q.key]["positives"]]
            chosen = [(c, "set_not_in_gold") for c in rng.sample(sorted(nongold), min(N_T2_NONGOLD, len(nongold)))]
            if gold_in:
                chosen.append((rng.choice(sorted(gold_in)), "set_in_gold_control"))
            src_uid = q.key.split("|")[0]
            ta, qa = show(R[src_uid])
            for c, why in chosen:
                tb, qb = show(R[c])
                items.append({"task": "T2", "item": f"T2-{len(items):04d}", "A": f"{ta}\n{qa}", "B": f"{tb}\n{qb}",
                              "_stratum": why, "_query": q.key, "_cand": c, "_pair": fold["held_out_pair"],
                              "_tau": round(float(tau), 4)})
    return items


def task3(rng):
    cfg = yaml.safe_load(open(J.CFG, encoding="utf-8"))
    rows = EV.load(cfg, "granite8b")
    EV.predict(cfg, rows)
    prompts = {x["item"]: x["prompt"] for x in J.build_items(cfg, "v1")}
    test = [r for r in rows if r["rep"] not in cfg["split"]["calibration_replicates"]]
    dis = [r for r in rows if r["has_scap"] and r.get("agree") == "0"]
    wrong = [r for r in test if r["llm"] != r["y"] and r not in dis]
    right = [r for r in test if r["llm"] == r["y"] and r not in dis]
    pick = [(r, "log_oscap_disagreement") for r in dis]
    pick += [(r, "judge_wrong") for r in rng.sample(sorted(wrong, key=lambda r: r["item"]), min(N_T3_WRONG, len(wrong)))]
    pick += [(r, "judge_right") for r in rng.sample(sorted(right, key=lambda r: r["item"]), min(N_T3_RIGHT, len(right)))]
    items = []
    for r, why in pick:
        body = prompts[r["item"]].split("\n", 2)[2]          # sem a linha de papel do prompt
        body = body.split("\nResponda")[0].split("\nAnswer")[0].strip()
        items.append({"task": "T3", "item": f"T3-{len(items):04d}", "A": body, "B": "",
                      "_stratum": why, "_judge_item": r["item"], "_y_ref": r["y"], "_llm": r["llm"],
                      "_oscap": r["oscap"], "_has_scap": r["has_scap"]})
    return items


INSTR = [
    "Avaliação por especialistas - crosswalks entre normas de segurança (artigo EAAI)",
    "",
    "Você avalia SAÍDAS de um sistema e itens de um benchmark. Seu desempenho não é medido. Não escreva seu nome.",
    "Trabalhe sozinho e não consulte as planilhas dos outros avaliadores nem tabelas de mapeamento existentes.",
    "Os itens estão em ordem aleatória e não indicam qual método os produziu.",
    "",
    "T1 (aba T1): para cada par A-B, escolha a relação do NIST OLIR: equal to, subset of, superset of,",
    "   intersects with, not related to (guia completo: annotation/guia.md). Confiança 1-3. Justificativa curta",
    "   obrigatória para qualquer relação diferente de 'not related to'.",
    "T2 (aba T2): A é um requisito de uma norma; B é um requisito de outra norma. A evidência coletada para A",
    "   serviria, total ou parcialmente, para B? Responda 'related' ou 'not related'. Confiança 1-3.",
    "T3 (aba T3): com base SÓ na evidência mostrada (saída dos comandos), o servidor está conforme à verificação",
    "   exigida? Responda 'non-compliant', 'compliant' ou 'cannot tell'. Confiança 1-3.",
    "",
    "Piloto: faça os 20 primeiros itens de cada aba, pare e combine dúvidas com os outros avaliadores (sem trocar",
    "respostas); depois continue. Tempo estimado: T1 cerca de 4 h, T2 cerca de 3 h, T3 cerca de 3 h.",
    "Devolva a planilha preenchida com o mesmo nome (A1.xlsx, A2.xlsx ou A3.xlsx).",
]
HEAD = {"T1": ["item", "Requisito A", "Requisito B", "relation", "confidence_1to3", "justification"],
        "T2": ["item", "Requisito A", "Requisito B", "related", "confidence_1to3", "comment"],
        "T3": ["item", "Controle, verificação exigida e evidência coletada", "", "verdict", "confidence_1to3", "comment"]}
CHOICES = {"T1": OLIR, "T2": ["related", "not related"], "T3": ["non-compliant", "compliant", "cannot tell"]}


def workbook(items, evaluator):
    wb = Workbook()
    ws = wb.active
    ws.title = "Instrucoes"
    for i, line in enumerate(INSTR, 1):
        ws.cell(i, 1, line).font = Font(bold=(i == 1))
    ws.column_dimensions["A"].width = 110
    hdr_fill = PatternFill("solid", fgColor="DDE7F5")
    for task in ("T1", "T2", "T3"):
        sh = wb.create_sheet(task)
        cols = HEAD[task]
        for j, h in enumerate(cols, 1):
            c = sh.cell(1, j, h)
            c.font = Font(bold=True)
            c.fill = hdr_fill
        rng = random.Random(f"{SEED}-{evaluator}-{task}")
        its = [x for x in items if x["task"] == task]
        rng.shuffle(its)
        for i, x in enumerate(its, 2):
            sh.cell(i, 1, x["item"])
            sh.cell(i, 2, x["A"]).alignment = Alignment(wrap_text=True, vertical="top")
            if task != "T3":
                sh.cell(i, 3, x["B"]).alignment = Alignment(wrap_text=True, vertical="top")
        n = len(its) + 1
        dv = DataValidation(type="list", formula1='"' + ",".join(CHOICES[task]) + '"', allow_blank=True)
        dv2 = DataValidation(type="list", formula1='"1,2,3"', allow_blank=True)
        sh.add_data_validation(dv)
        sh.add_data_validation(dv2)
        dv.add(f"D2:D{n}")
        dv2.add(f"E2:E{n}")
        widths = {"A": 11, "B": 70 if task != "T3" else 120, "C": 70 if task != "T3" else 2, "D": 18, "E": 14, "F": 40}
        for k, w in widths.items():
            sh.column_dimensions[k].width = w
        sh.freeze_panes = "B2"
    wb.save(OUT / f"{evaluator}.xlsx")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    items = task1(rng) + task2(rng) + task3(rng)
    for e in EVALUATORS:
        workbook(items, e)
    keys = sorted({k for x in items for k in x if k.startswith("_")})
    with open(OUT / "key.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["task", "item", *keys])
        w.writeheader()
        for x in items:
            w.writerow({k: x.get(k, "") for k in ["task", "item", *keys]})
    n = {t: sum(1 for x in items if x["task"] == t) for t in ("T1", "T2", "T3")}
    strata = defaultdict(int)
    for x in items:
        strata[(x["task"], x["_stratum"])] += 1
    rep = {"items": n, "strata": {f"{a}:{b}": c for (a, b), c in sorted(strata.items())}, "seed": SEED}
    (OUT / "kit_manifest.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
