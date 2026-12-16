"""Cruza o gabarito oficial com o corpus e avalia o baseline B0 (mapeamentos indicativos).

Uso: python -m crossmap.data.gold_corpus
Saídas:
  data/processed/gold_pairs.csv   pares não dirigidos entre requisitos do corpus com ligação oficial
  results/phase2_gold_coverage.json
  results/phase2_b0_vs_gold.csv   precisão/revocação do B0 por par de normas
Regras:
  - Casamento exato de identificadores (gabarito estrito).
  - Expansão por hierarquia (gabarito expandido): aresta para '6.1' liga aos filhos '6.1.x' do corpus.
  - Relevância não dirigida: o par {a, b} é positivo se existir aresta oficial em qualquer sentido.
  - B0 é avaliado só nos pares de normas cobertos por fonte oficial e só em requisitos que têm
    ao menos uma ligação oficial para a norma de destino (senão a revocação ficaria indefinida).
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict

from crossmap.config import load_config, resolve


def load_csv(path):
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    cfg = load_config()
    interim, processed, results = (resolve(cfg, k) for k in ("interim", "processed", "results"))
    reqs = load_csv(interim / "requirements.csv")
    gold = load_csv(interim / "gold_edges_raw.csv")
    xref = [e for e in load_csv(interim / "xref_edges.csv") if e["resolution"] == "exact"]

    ids_by_norm = defaultdict(set)
    for r in reqs:
        ids_by_norm[r["norm"]].add(r["ident"])

    def resolve_id(norm, ident, expand):
        if ident in ids_by_norm[norm]:
            return [f"{norm}::{ident}"]
        if expand:
            kids = [i for i in ids_by_norm[norm] if i.startswith(ident + ".") or i.startswith(ident + "(")]
            return [f"{norm}::{k}" for k in sorted(kids)]
        return []

    pairs = {"strict": {}, "expanded": {}}
    for mode in pairs:
        for e in gold:
            if e["src_norm"] not in ids_by_norm or e["dst_norm"] not in ids_by_norm:
                continue
            for a in resolve_id(e["src_norm"], e["src_id"], mode == "expanded"):
                for b in resolve_id(e["dst_norm"], e["dst_id"], mode == "expanded"):
                    key = tuple(sorted((a, b)))
                    pairs[mode].setdefault(key, set()).add(e["source"])

    processed.mkdir(parents=True, exist_ok=True)
    with (processed / "gold_pairs.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["uid_a", "uid_b", "norm_a", "norm_b", "mode", "sources"])
        for mode in ("strict", "expanded"):
            for (a, b), srcs in sorted(pairs[mode].items()):
                w.writerow([a, b, a.split("::")[0], b.split("::")[0], mode, ";".join(sorted(srcs))])

    # cobertura por norma: requisitos com pelo menos uma ligação oficial dentro do corpus
    cov = {}
    for mode in pairs:
        linked = defaultdict(set)
        for a, b in pairs[mode]:
            linked[a.split("::")[0]].add(a)
            linked[b.split("::")[0]].add(b)
        cov[mode] = {n: {"linked": len(linked[n]), "total": len(ids_by_norm[n])} for n in sorted(ids_by_norm) if linked[n]}

    # B0 vs gabarito (modo estrito e expandido)
    b0 = {tuple(sorted((e["src_uid"], e["dst_uid"]))) for e in xref if e["src_uid"] != e["dst_uid"]}
    rows = []
    for mode in pairs:
        g = set(pairs[mode])
        norm_pairs = sorted({tuple(sorted((a.split("::")[0], b.split("::")[0]))) for a, b in g})
        for na, nb in norm_pairs:
            g_np = {p for p in g if {p[0].split("::")[0], p[1].split("::")[0]} == {na, nb}}
            covered = {u for p in g_np for u in p}          # requisitos com ligação oficial nesse par
            b0_np = {p for p in b0 if {p[0].split("::")[0], p[1].split("::")[0]} == {na, nb}
                     and p[0] in covered and p[1] in covered}
            tp = len(b0_np & g_np)
            rows.append({"mode": mode, "norm_a": na, "norm_b": nb, "gold_pairs": len(g_np), "b0_pairs": len(b0_np),
                         "tp": tp, "precision": round(tp / len(b0_np), 3) if b0_np else "",
                         "recall": round(tp / len(g_np), 3) if g_np else ""})
    results.mkdir(parents=True, exist_ok=True)
    with (results / "phase2_b0_vs_gold.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out = {"gold_pairs": {m: len(p) for m, p in pairs.items()}, "coverage": cov}
    for mode in pairs:
        sub = [r for r in rows if r["mode"] == mode]
        tp = sum(r["tp"] for r in sub)
        nb0 = sum(r["b0_pairs"] for r in sub)
        ng = sum(r["gold_pairs"] for r in sub)
        out[f"b0_micro_{mode}"] = {"precision": round(tp / nb0, 3) if nb0 else None,
                                   "recall": round(tp / ng, 3) if ng else None, "tp": tp, "b0": nb0, "gold": ng}
    (results / "phase2_gold_coverage.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    for r in rows:
        print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
