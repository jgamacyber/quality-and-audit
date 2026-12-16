"""Desvio D2 — gabarito do par SP 800-53 ↔ ISO/IEC 27001 (OLIR do NIST), adicionado DEPOIS da Fase 3.

Aditivo: não altera nenhum arquivo do benchmark v1 (gold_pairs.csv, queries_gold.csv, lopo_folds.json), para que
os resultados das Fases 3 e 4a continuem válidos. Gera arquivos com sufixo _p1b:

  data/interim/gold_edges_p1b.csv     arestas oficiais (todas, inclusive fora do corpus)
  data/processed/gold_pairs_p1b.csv   pares dentro do corpus (modo strict = id exato, mesma regra do v1;
                                      modo expanded = strict + sub-cláusula ISO de 3 níveis -> cláusula-mãe do corpus)
  data/splits/queries_p1b.csv         consultas do par ISO27001–SP80053 nos dois sentidos (positivos = strict)
  data/splits/lopo_folds_p1b.json     6º fold: teste = consultas p1b; calibração/train_val = as 303 consultas v1
                                      (25%/75%, seed 20261213)
  results/p1b_quality.json            contagens e anomalias

Fonte: NIST, "SP 800-53 Rev. 5 to ISO/IEC 27001:2022" (OLIR, atualizado em 2023-10-12), anexado pelo usuário.
As planilhas não trazem o tipo de relação (a coluna fica vazia): todas as arestas são "related".
Uso: python -m crossmap.data.gold_p1b
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict

import numpy as np
import openpyxl

from crossmap.config import load_config, resolve
from crossmap.data.gold import norm_80053

FILE = "nist/sp800-53r5-to-iso-27001-mapping-2022-OLIR-2023-10-12-UPDATED.xlsx"
SHA_PREFIX = "e631de234a1fac05"
SEED_P1B = 20261213
PAIR = "ISO27001–SP80053"


def norm_iso_ref(s) -> str | None:
    """'A.5.15' -> 'A.5.15'; '7.5.1' -> '7.5.1'; vazio/None -> None."""
    if s is None:
        return None
    s = str(s).strip().rstrip(".")
    if not s:
        return None
    if not re.fullmatch(r"(A\.)?\d+(\.\d+)*", s):
        raise ValueError(f"referência ISO 27001 inesperada: {s!r}")
    return s


def parse(path) -> tuple[list[dict], dict]:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    edges, anomalies = [], Counter()
    for ws in wb.worksheets:
        if ws.title.lower().startswith("definitions"):
            continue
        for r in ws.iter_rows(min_row=2, values_only=True):
            if not r or r[0] is None:
                continue
            try:
                sp = norm_80053(str(r[0]))
            except ValueError:
                anomalies["sp_id_ilegivel"] += 1
                continue
            iso = norm_iso_ref(r[3])
            if iso is None:
                anomalies["sem_referencia_iso"] += 1
                continue
            rel = (str(r[6]).strip() if len(r) > 6 and r[6] is not None else "")
            edges.append({"src_norm": "SP80053", "src_id": sp, "dst_norm": "ISO27001", "dst_id": iso,
                          "relation": "related", "source": "olir_80053_to_27001", "strength": rel,
                          "sheet": ws.title})
    uniq = {(e["src_id"], e["dst_id"]): e for e in edges}
    return list(uniq.values()), dict(anomalies)


def main() -> int:
    cfg = load_config()
    raw, interim, processed, splits, results = (resolve(cfg, k) for k in ("raw", "interim", "processed", "splits",
                                                                            "results"))
    path = raw / FILE
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    if not h.startswith(SHA_PREFIX):
        raise SystemExit(f"[p1b] checksum divergente: {h[:16]} != {SHA_PREFIX}")
    edges, anomalies = parse(path)
    with (interim / "gold_edges_p1b.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(edges[0]))
        w.writeheader()
        w.writerows(sorted(edges, key=lambda e: (e["src_id"], e["dst_id"])))

    reqs = list(csv.DictReader((interim / "requirements.csv").open(encoding="utf-8")))
    ids = defaultdict(set)
    for r in reqs:
        ids[r["norm"]].add(r["ident"])
    by_norm = defaultdict(list)
    for r in reqs:
        by_norm[r["norm"]].append(r["req_uid"])

    pairs = {"strict": set(), "expanded": set()}
    rollups = Counter()
    for e in edges:
        if e["src_id"] not in ids["SP80053"]:
            continue
        a = f'SP80053::{e["src_id"]}'
        d = e["dst_id"]
        if d in ids["ISO27001"]:
            pairs["strict"].add((a, f"ISO27001::{d}"))
            pairs["expanded"].add((a, f"ISO27001::{d}"))
        elif not d.startswith("A.") and d.count(".") == 2 and d.rsplit(".", 1)[0] in ids["ISO27001"]:
            pairs["expanded"].add((a, f'ISO27001::{d.rsplit(".", 1)[0]}'))
            rollups[d] += 1
    with (processed / "gold_pairs_p1b.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["uid_a", "uid_b", "norm_a", "norm_b", "mode", "sources"])
        for mode in ("strict", "expanded"):
            for a, b in sorted(pairs[mode]):
                w.writerow([b, a, "ISO27001", "SP80053", mode, "olir_80053_to_27001"])

    pos = defaultdict(set)
    for a, b in pairs["strict"]:
        pos[(a, "ISO27001")].add(b)
        pos[(b, "SP80053")].add(a)
    qrows = [{"query_uid": q, "target_norm": t, "norm_pair": PAIR, "n_candidates": len(by_norm[t]),
              "positives": ";".join(sorted(ps))} for (q, t), ps in sorted(pos.items())]
    with (splits / "queries_p1b.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(qrows[0]))
        w.writeheader()
        w.writerows(qrows)

    v1 = [f'{r["query_uid"]}|{r["target_norm"]}' for r in csv.DictReader((splits / "queries_gold.csv").open(encoding="utf-8"))]
    rng = np.random.default_rng(SEED_P1B)
    perm = rng.permutation(len(v1))
    n_cal = len(v1) // 4
    fold = {"held_out_pair": PAIR, "test": sorted(f'{r["query_uid"]}|{r["target_norm"]}' for r in qrows),
            "calibration": sorted(v1[i] for i in perm[:n_cal]), "train_val": sorted(v1[i] for i in perm[n_cal:])}
    (splits / "lopo_folds_p1b.json").write_text(json.dumps({"seed": SEED_P1B, "folds": [fold]}, ensure_ascii=False,
                                                           indent=1), encoding="utf-8")
    q = {"file_sha256": h, "edges_total": len(edges), "edges_by_sheet": dict(Counter(e["sheet"] for e in edges)),
         "anomalies": anomalies, "sp80053_in_corpus_with_edge": len({a for a, _ in pairs["strict"]}),
         "pairs_strict": len(pairs["strict"]), "pairs_expanded": len(pairs["expanded"]),
         "iso_rollups": dict(rollups), "queries": len(qrows),
         "queries_by_target": dict(Counter(r["target_norm"] for r in qrows)),
         "relation_types_present": sorted({e["strength"] for e in edges if e["strength"]})}
    (results / "p1b_quality.json").write_text(json.dumps(q, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(q, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
