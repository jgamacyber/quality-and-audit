"""Fase 4b: consultas do grafo e pool de candidatos funcionam fora do gabarito."""
import numpy as np

from crossmap.baselines import gpu
from crossmap.eval.data import load_bench
from crossmap.method.graph import directed_edges, graph_keys, load_graph_cfg


def test_graph_keys_cover_all_sources():
    b = load_bench(include_p1b=True)
    cfg = load_graph_cfg()
    keys = graph_keys(b, cfg)
    assert len(directed_edges(cfg)) == 2 * len(cfg["edges"])
    expected = sum(len(b.cands_by_norm[a]) for a, _ in directed_edges(cfg))
    assert len(keys) == expected == 816
    gold_in_graph = [k for k in b.queries if b.queries[k]["pair"] != "AIRMF–ISO42001"]
    assert set(gold_in_graph) <= set(keys)          # consultas com gabarito (inclusive P1b) estão no grafo


def test_dense_and_pool_on_graph_keys():
    b = load_bench()
    keys = graph_keys(b, load_graph_cfg())[:40]
    rng = np.random.default_rng(0)
    emb = lambda texts: rng.normal(size=(len(texts), 16))
    rows = gpu.dense_rows(b, keys, emb, "")
    preds = {}
    for k, c, s in rows:
        preds.setdefault(k, {})[c] = s
    pool = gpu.build_pool([preds, preds], keys, 20)
    assert all(len(pool[k]) == min(20, len(gpu.cands_of(b, k))) for k in keys)
