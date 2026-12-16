"""Concordância entre rotuladores: alfa de Krippendorff (nominal), com dados faltantes.

Uso: python -m crossmap.annotation.agreement arquivo1.csv arquivo2.csv [arquivo3.csv ...]
Cada arquivo é a cópia preenchida de candidates_zeroshot_blind.csv de um rotulador
(colunas pair_id e relation). Pares sem rótulo contam como faltantes.
Saída: alfa geral, alfa por relação (um contra o resto) e alfa em 3 classes agregadas.
"""
from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict

RELATIONS = ["equal to", "subset of", "superset of", "intersects with", "not related to"]
AGGREGATE = {"equal to": "contains/equal", "subset of": "contains/equal", "superset of": "contains/equal",
             "intersects with": "intersects", "not related to": "not related"}


def krippendorff_alpha_nominal(units: list[list]) -> float:
    """units: lista de unidades; cada unidade é a lista de valores atribuídos (None = faltante)."""
    coincid = defaultdict(float)
    for vals in units:
        vals = [v for v in vals if v is not None]
        m = len(vals)
        if m < 2:
            continue
        cnt = Counter(vals)
        for c in cnt:
            for k in cnt:
                pairs = cnt[c] * (cnt[k] - (1 if c == k else 0))
                coincid[(c, k)] += pairs / (m - 1)
    n_c = defaultdict(float)
    for (c, _k), v in coincid.items():
        n_c[c] += v
    n = sum(n_c.values())
    if n <= 1:
        return float("nan")
    d_o = sum(v for (c, k), v in coincid.items() if c != k) / n
    d_e = sum(n_c[c] * n_c[k] for c in n_c for k in n_c if c != k) / (n * (n - 1))
    return 1.0 if d_e == 0 else 1.0 - d_o / d_e


def load_labels(paths: list[str]) -> dict[str, list]:
    per_pair = defaultdict(lambda: [None] * len(paths))
    for j, p in enumerate(paths):
        with open(p, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                lab = (r.get("relation") or "").strip().lower()
                if lab:
                    if lab not in RELATIONS:
                        raise ValueError(f"{p}: rótulo inválido {lab!r} no par {r['pair_id']}")
                    per_pair[r["pair_id"]][j] = lab
    return per_pair


def report(per_pair: dict[str, list]) -> dict:
    units = list(per_pair.values())
    out = {"pairs_with_2plus_labels": sum(1 for u in units if sum(v is not None for v in u) >= 2),
           "alpha_5_classes": round(krippendorff_alpha_nominal(units), 3),
           "alpha_3_classes": round(krippendorff_alpha_nominal(
               [[AGGREGATE[v] if v else None for v in u] for u in units]), 3)}
    for rel in RELATIONS:
        bin_units = [[(v == rel) if v else None for v in u] for u in units]
        out[f"alpha_{rel.replace(' ', '_')}_vs_rest"] = round(krippendorff_alpha_nominal(bin_units), 3)
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    import json
    print(json.dumps(report(load_labels(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
