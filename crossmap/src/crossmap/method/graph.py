"""Grafo de normas para o M2: consultas de todas as arestas, nos dois sentidos."""
from __future__ import annotations

import yaml

from crossmap.config import ROOT

GRAPH_CFG = ROOT / "configs" / "phase4_graph.yaml"


def load_graph_cfg(path=GRAPH_CFG) -> dict:
    return yaml.safe_load(open(path, encoding="utf-8"))


def directed_edges(cfg: dict) -> list[tuple[str, str]]:
    out = []
    for a, b in cfg["edges"]:
        out += [(a, b), (b, a)]
    return out


def graph_keys(bench, cfg: dict) -> list[str]:
    """'<req de A>|B' para toda aresta dirigida A->B e todo requisito de A."""
    keys = []
    for a, b in directed_edges(cfg):
        keys += [f"{u}|{b}" for u in bench.cands_by_norm[a]]
    return sorted(set(keys))
