"""Splits de avaliação e pares candidatos para rotulagem humana (Fase 2).

Uso: python -m crossmap.data.splits
Unidade de avaliação: consulta = (requisito de origem, norma de destino). Candidatos = todos os
requisitos do corpus na norma de destino. Positivos = gold_pairs.csv (modo estrito).

Saídas (data/splits/):
  queries_gold.csv      consultas com gabarito oficial e seus positivos
  lopo_folds.json       leave-one-pair-out: cada par de normas oficial vira o teste de um fold
  in_pair_split.json    split aleatório por consulta dentro de cada par (60/20/20; treino/calib/teste)
  temporal_csf.csv      CSF 1.1 -> CSF 2.0 tipado (equal/subset), consulta = elemento CSF 1.1
  zeroshot_queries.csv  consultas das normas sem gabarito (ISO 27090, SP 800-223, SP 800-234)
annotation/candidates_zeroshot.csv  pares a rotular (amostragem descrita em annotation/guia.md)
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict

import numpy as np

from crossmap.config import load_config, resolve

SEED = 20261212
ZERO_SHOT = {
    "ISO27090": ["ISO42001", "AIRMF", "ISO27001", "ISO27701"],
    "SP800223": ["SP800234", "SP80053", "ISO27001", "CSF2"],
    "SP800234": ["SP800223", "ISO27001", "CSF2"],   # SP 800-53 fica de fora: mesmos IDs (overlay), par trivial
}
TOP_LEXICAL, N_RANDOM = 3, 1
STOP = set("a o e de da do das dos em no na nos nas para por com um uma que se ao os as ou é são está "
           "the of and to in for is are".split())


def load_csv(path):
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-záàâãéêíóôõúç0-9]{3,}", text.lower()) if t not in STOP}


def main() -> int:
    cfg = load_config()
    interim, processed, splits = (resolve(cfg, k) for k in ("interim", "processed", "splits"))
    from crossmap.config import ROOT
    ann_dir = ROOT / "annotation"
    reqs = {r["req_uid"]: r for r in load_csv(interim / "requirements.csv")}
    by_norm = defaultdict(list)
    for uid, r in reqs.items():
        by_norm[r["norm"]].append(uid)
    for n in by_norm:
        by_norm[n].sort()
    gold = [g for g in load_csv(processed / "gold_pairs.csv") if g["mode"] == "strict"]
    rng = np.random.default_rng(SEED)
    splits.mkdir(parents=True, exist_ok=True)

    # ---- consultas com gabarito oficial (nos dois sentidos) ----
    pos = defaultdict(set)
    for g in gold:
        a, b = g["uid_a"], g["uid_b"]
        pos[(a, b.split("::")[0])].add(b)
        pos[(b, a.split("::")[0])].add(a)
    qrows = []
    for (q, tgt), ps in sorted(pos.items()):
        pair = "–".join(sorted((q.split("::")[0], tgt)))
        qrows.append({"query_uid": q, "target_norm": tgt, "norm_pair": pair,
                      "n_candidates": len(by_norm[tgt]), "positives": ";".join(sorted(ps))})
    with (splits / "queries_gold.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(qrows[0]))
        w.writeheader()
        w.writerows(qrows)

    # ---- leave-one-pair-out ----
    pairs = sorted({r["norm_pair"] for r in qrows})
    lopo = []
    for held in pairs:
        test = [f'{r["query_uid"]}|{r["target_norm"]}' for r in qrows if r["norm_pair"] == held]
        rest = [f'{r["query_uid"]}|{r["target_norm"]}' for r in qrows if r["norm_pair"] != held]
        perm = rng.permutation(len(rest))
        n_cal = len(rest) // 4                      # 25% dos pares restantes para calibração
        lopo.append({"held_out_pair": held, "test": sorted(test),
                     "calibration": sorted(rest[i] for i in perm[:n_cal]),
                     "train_val": sorted(rest[i] for i in perm[n_cal:])})
    (splits / "lopo_folds.json").write_text(json.dumps({"seed": SEED, "folds": lopo}, ensure_ascii=False, indent=1),
                                            encoding="utf-8")

    # ---- split aleatório dentro de cada par ----
    inpair = {}
    for p in pairs:
        qs = sorted(f'{r["query_uid"]}|{r["target_norm"]}' for r in qrows if r["norm_pair"] == p)
        perm = rng.permutation(len(qs))
        a, b = int(0.6 * len(qs)), int(0.8 * len(qs))
        inpair[p] = {"train": sorted(qs[i] for i in perm[:a]), "calibration": sorted(qs[i] for i in perm[a:b]),
                     "test": sorted(qs[i] for i in perm[b:])}
    (splits / "in_pair_split.json").write_text(json.dumps({"seed": SEED, "pairs": inpair}, ensure_ascii=False, indent=1),
                                               encoding="utf-8")

    # ---- temporal CSF 1.1 -> 2.0 (tipado) ----
    temporal = [e for e in load_csv(interim / "gold_edges_raw.csv") if e["source"] == "csf_transition"]
    with (splits / "temporal_csf.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["csf11_id", "csf2_id", "relation"])
        for e in sorted(temporal, key=lambda e: (e["src_id"], e["dst_id"])):
            w.writerow([e["src_id"], e["dst_id"], e["relation"]])

    # ---- zero-shot: consultas e candidatos para rotulagem ----
    xref = load_csv(interim / "xref_edges.csv")
    b0 = {tuple(sorted((e["src_uid"], e["dst_uid"]))) for e in xref if e["resolution"] == "exact"}
    open_paths = {tuple(sorted((p["uid_a"], p["uid_c"])))
                  for p in load_csv(resolve(cfg, "results") / "phase0_open_paths.csv")}
    tok = {uid: tokens(" ".join([r["title"], r["question"], r["criteria"]])) for uid, r in reqs.items()}
    zrows, cand = [], []
    for zn, targets in ZERO_SHOT.items():
        for q in by_norm[zn]:
            for tgt in targets:
                zrows.append({"query_uid": q, "target_norm": tgt, "n_candidates": len(by_norm[tgt])})
                scored = sorted(by_norm[tgt], key=lambda c: (-len(tok[q] & tok[c]) / (len(tok[q] | tok[c]) or 1), c))
                chosen = {}
                for c in scored[:TOP_LEXICAL]:
                    chosen[c] = "lexical_top"
                for c in by_norm[tgt]:
                    if tuple(sorted((q, c))) in b0:
                        chosen.setdefault(c, "b0_indicative")
                    if tuple(sorted((q, c))) in open_paths:
                        chosen.setdefault(c, "open_transitive_path")
                rest = [c for c in by_norm[tgt] if c not in chosen]
                for i in rng.choice(len(rest), size=min(N_RANDOM, len(rest)), replace=False):
                    chosen[rest[i]] = "random_negative_candidate"
                for c, why in sorted(chosen.items()):
                    cand.append({"pair_id": f"Z{len(cand)+1:05d}", "uid_a": q, "uid_b": c, "why_sampled": why,
                                 "title_a": reqs[q]["title"], "question_a": reqs[q]["question"],
                                 "title_b": reqs[c]["title"], "question_b": reqs[c]["question"],
                                 "relation": "", "confidence_1to3": "", "justification": "", "annotator": ""})
    with (splits / "zeroshot_queries.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(zrows[0]))
        w.writeheader()
        w.writerows(zrows)
    # ordem de apresentação embaralhada (o motivo da amostragem fica oculto no arquivo do rotulador)
    order = rng.permutation(len(cand))
    ann_dir.mkdir(parents=True, exist_ok=True)
    with (ann_dir / "candidates_zeroshot_key.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["pair_id", "uid_a", "uid_b", "why_sampled"])
        w.writeheader()
        w.writerows({k: c[k] for k in ("pair_id", "uid_a", "uid_b", "why_sampled")} for c in cand)
    blind_fields = [k for k in cand[0] if k != "why_sampled"]
    with (ann_dir / "candidates_zeroshot_blind.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=blind_fields)
        w.writeheader()
        for i in order:
            w.writerow({k: cand[i][k] for k in blind_fields})

    summary = {
        "queries_with_gold": len(qrows), "norm_pairs_with_gold": pairs,
        "positives_per_query_mean": round(float(np.mean([len(r["positives"].split(";")) for r in qrows])), 2),
        "lopo_folds": {f["held_out_pair"]: len(f["test"]) for f in lopo},
        "temporal_pairs": len(temporal),
        "zeroshot_queries": len(zrows),
        "annotation_candidates": len(cand),
        "annotation_by_reason": {k: sum(c["why_sampled"] == k for c in cand)
                                 for k in sorted({c["why_sampled"] for c in cand})},
    }
    (resolve(cfg, "results") / "phase2_splits_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
