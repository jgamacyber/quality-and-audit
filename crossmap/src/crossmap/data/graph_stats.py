"""Inventário do grafo de mapeamentos indicativos (viabilidade da contribuição C3).

Uso: python -m crossmap.data.graph_stats
Saídas (results/):
  phase0_norm_matrix.csv   arestas resolvidas (exact) por par de normas origem->destino
  phase0_inventory.json    reciprocidade, triângulos fechados e lacunas transitivas
"""
from __future__ import annotations

import csv
import itertools
import json
from collections import Counter, defaultdict

from crossmap.config import load_config, resolve


def main() -> int:
    cfg = load_config()
    interim, results = resolve(cfg, "interim"), resolve(cfg, "results")
    with (interim / "requirements.csv").open(encoding="utf-8") as fh:
        reqs = list(csv.DictReader(fh))
    with (interim / "xref_edges.csv").open(encoding="utf-8") as fh:
        edges = [e for e in csv.DictReader(fh) if e["resolution"] == "exact"]

    norm_of = {r["req_uid"]: r["norm"] for r in reqs}
    directed = {(e["src_uid"], e["dst_uid"]) for e in edges if e["src_uid"] != e["dst_uid"]}
    undirected = {frozenset(p) for p in directed}

    # Reciprocidade: a aresta A->B tem a volta B->A declarada no outro guia?
    reciprocal = sum(1 for a, b in directed if (b, a) in directed)

    # Matriz origem x destino por norma.
    mat = Counter((norm_of[a], norm_of[b]) for a, b in directed)
    norms = sorted({r["norm"] for r in reqs})
    results.mkdir(parents=True, exist_ok=True)
    with (results / "phase0_norm_matrix.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["src\\dst"] + norms)
        for s in norms:
            w.writerow([s] + [mat.get((s, d), 0) for d in norms])

    # Triângulos entre três normas distintas e lacunas transitivas.
    nbr: dict[str, set[str]] = defaultdict(set)
    for p in sorted(undirected, key=sorted):   # ordem fixa: sets variam com PYTHONHASHSEED
        a, b = sorted(p)
        nbr[a].add(b)
        nbr[b].add(a)
    closed, open_paths = 0, 0
    gap_examples, all_open = [], []
    norm_pairs_with_direct = {frozenset((norm_of[a], norm_of[b])) for a, b in directed}
    for mid in sorted(nbr):
        ns = nbr[mid]
        for a, c in itertools.combinations(sorted(ns), 2):
            if len({norm_of[a], norm_of[mid], norm_of[c]}) < 3:
                continue
            if frozenset((a, c)) in undirected:
                closed += 1
            elif frozenset((norm_of[a], norm_of[c])) in norm_pairs_with_direct:
                # As normas de A e C se mapeiam diretamente em outros itens, mas não estes:
                # candidato a mapeamento faltante ou a caminho transitivo espúrio.
                open_paths += 1
                all_open.append([a, mid, c])
                if len(gap_examples) < 15:
                    gap_examples.append([a, mid, c])
    closed //= 3  # cada triângulo é contado uma vez por vértice

    linked = {u for p in undirected for u in p}
    inv = {
        "n_requirements": len(reqs),
        "n_exact_directed_edges": len(directed),
        "n_undirected_pairs": len(undirected),
        "reciprocal_directed_edges": reciprocal,
        "reciprocity_rate": round(reciprocal / len(directed), 4) if directed else 0.0,
        "requirements_with_any_link": len(linked),
        "norm_pairs_with_direct_links": sorted("–".join(sorted(p)) for p in norm_pairs_with_direct),
        "closed_cross_norm_triangles": closed,
        "open_transitive_paths_between_linked_norms": open_paths,
        "open_path_examples": gap_examples,
    }
    with (results / "phase0_open_paths.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["uid_a", "uid_mid", "uid_c"])
        w.writerows(all_open)
    (results / "phase0_inventory.json").write_text(json.dumps(inv, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in inv.items() if k != "open_path_examples"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
