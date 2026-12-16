"""Split temporal CSF 1.1 -> CSF 2.0 (relatório 8.11, item 3; desvio D9).

Uso: python -m crossmap.data.temporal
Saídas:
  data/processed/csf11_texts.csv   ident, text_en (descrição oficial do CSF 1.1, planilha de transição do NIST)
  data/splits/queries_temporal.csv query_uid, target_norm, positives, norm_pair, relations
O CSF 1.1 não está no corpus: a consulta é o texto oficial em inglês da subcategoria 1.1 e os candidatos são os
requisitos CSF 2.0 do corpus (texto pt-BR dos guias). Ficam só as consultas com pelo menos um alvo no corpus.
A mudança de distribuição junta versão nova da norma, idioma e forma do texto; é isso que o teste mede.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict

import openpyxl

from crossmap.config import ROOT

RAW = ROOT / "data" / "raw" / "nist"
SPLITS = ROOT / "data" / "splits"
PROCESSED = ROOT / "data" / "processed"


def csf11_texts() -> dict[str, str]:
    wb = openpyxl.load_workbook(RAW / "CSF_1.1_to_2.0_Core_Transition_Changes.xlsx", read_only=True)
    ws = wb["Change Analysis CSF 1.1-2.0"]
    out = {}
    for i, r in enumerate(ws.iter_rows(values_only=True)):
        if i == 0 or not r[0] or not r[1]:
            continue
        out[str(r[0]).strip()] = " ".join(str(r[1]).split())
    return out


def main() -> int:
    texts = csf11_texts()
    with (ROOT / "data/interim/requirements.csv").open(encoding="utf-8") as fh:
        csf2 = {r["ident"]: r["req_uid"] for r in csv.DictReader(fh) if r["norm"] == "CSF2"}
    with (SPLITS / "temporal_csf.csv").open(encoding="utf-8") as fh:
        edges = list(csv.DictReader(fh))
    pos, rel = defaultdict(set), defaultdict(list)
    missing_text = set()
    for e in edges:
        if e["csf2_id"] not in csf2:
            continue
        if e["csf11_id"] not in texts:
            missing_text.add(e["csf11_id"])
            continue
        pos[e["csf11_id"]].add(csf2[e["csf2_id"]])
        rel[e["csf11_id"]].append(e["relation"])
    PROCESSED.mkdir(parents=True, exist_ok=True)
    with (PROCESSED / "csf11_texts.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ident", "text_en"])
        for k in sorted(texts):
            w.writerow([k, texts[k]])
    with (SPLITS / "queries_temporal.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["query_uid", "target_norm", "positives", "norm_pair", "relations"])
        for k in sorted(pos):
            w.writerow([f"CSF11::{k}", "CSF2", ";".join(sorted(pos[k])), "CSF11–CSF2", ";".join(sorted(rel[k]))])
    summ = {"edges_total": len(edges), "edges_target_in_corpus": sum(len(v) for v in pos.values()),
            "queries": len(pos), "csf2_candidates": len(csf2), "csf11_without_text": sorted(missing_text)}
    (ROOT / "results" / "temporal_split_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(json.dumps(summ, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
