"""Pipeline da GPU testado em CPU com modelos falsos (embedding, reranker e LLM injetados)."""
from pathlib import Path

import numpy as np
import pytest

from crossmap.baselines import gpu
from crossmap.baselines.lexical import Lexical, tokenize
from crossmap.eval.data import doc_text
from crossmap.utils.llm_cache import LLMCache

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data/splits/lopo_folds.json").exists(), reason="rode `make data` primeiro")


@pytest.fixture(scope="module")
def bench():
    from crossmap.eval.data import load_bench
    return load_bench()


@pytest.fixture(scope="module")
def keys(bench):
    return gpu.query_keys(bench, include_zeroshot=False)[:40]


def fake_embed(texts):
    rng = np.random.default_rng(0)
    proj = rng.normal(size=(5000, 64))
    out = np.zeros((len(texts), 64))
    for i, t in enumerate(texts):
        for tok in tokenize(t):
            out[i] += proj[hash(tok) % 5000]
    return out


def test_dense_rows_cover_all_candidates(bench, keys):
    rows = gpu.dense_rows(bench, keys, fake_embed, "query: ")
    expected = sum(len(gpu.cands_of(bench, k)) for k in keys)
    assert len(rows) == expected
    assert all(-1.0001 <= r[2] <= 1.0001 for r in rows)


def test_pool_is_union_of_topk(bench, keys):
    d1 = {}
    d2 = {}
    for k, c, s in gpu.dense_rows(bench, keys, fake_embed, ""):
        d1.setdefault(k, {})[c] = s
        d2.setdefault(k, {})[c] = -s
    pool = gpu.build_pool([d1, d2], keys, topk=5)
    for k in keys:
        n = len(gpu.cands_of(bench, k))
        assert min(5, n) <= len(pool[k]) <= min(10, n)


def test_fewshot_has_no_test_leakage(bench):
    lex = Lexical({u: tokenize(doc_text(r)) for u, r in bench.reqs.items()})
    hard = {k: {c: lex.tfidf(k.split("|")[0], c) for c in gpu.cands_of(bench, k)} for k in bench.queries}
    fidx = gpu.fold_of(bench)
    for fold in bench.folds:
        held = fold["held_out_pair"]
        trainval_q = {k.split("|")[0] for k in fold["train_val"]}
        for k in sorted(fold["test"])[:15]:
            _, ex = gpu.fewshot_block(bench, k, fidx, hard, 2, 2, seed=1)
            assert len(ex) == 4 and sum(y for *_, y in ex) == 2
            for a, b, _ in ex:
                assert a in trainval_q
                pair = "–".join(sorted((bench.reqs[a]["norm"], bench.reqs[b]["norm"])))
                assert pair != held


def test_prompt_modes(bench, keys):
    tpl = (ROOT / "prompts/relevance_v1.txt").read_text(encoding="utf-8")
    k = next(x for x in sorted(bench.queries) if x.startswith("CSF2::"))
    c = gpu.cands_of(bench, k)[0]
    p0 = gpu.build_prompt(tpl, bench, k, c, "zeroshot")
    pc = gpu.build_prompt(tpl, bench, k, c, "context")
    assert bench.reqs[k.split("|")[0]]["question"][:30] in p0
    assert "Texto oficial da norma" in pc and "Texto oficial da norma" not in p0
    assert "{" not in p0.replace("{{", "")


def test_llm_stage_is_resumable(tmp_path, bench, keys):
    dense = [{k: {c: float(i) for i, c in enumerate(gpu.cands_of(bench, k))} for k in keys}]
    pool = gpu.build_pool(dense, keys, topk=3)
    tpl = (ROOT / "prompts/relevance_v1.txt").read_text(encoding="utf-8")
    calls = []

    def fake_llm(prompts):
        calls.append(len(prompts))
        return [0.9 if "Gestão" in p else 0.1 for p in prompts]

    cache = LLMCache(tmp_path, "fake/model", "rev0123456789abcdef")
    rows, st = gpu.llm_rows(bench, keys, pool, dense, tpl, "zeroshot", fake_llm, cache, batch=7)
    assert st["n_model_calls"] == st["n_prompts"] == sum(len(v) for v in pool.values())
    cache2 = LLMCache(tmp_path, "fake/model", "rev0123456789abcdef")      # "sessão nova"
    rows2, st2 = gpu.llm_rows(bench, keys, pool, dense, tpl, "zeroshot", fake_llm, cache2, batch=7)
    assert st2["n_model_calls"] == 0 and rows2 == rows
    inpool = [r for r in rows if r[3] is not None]
    outpool = [r for r in rows if r[3] is None]
    assert inpool and outpool and max(r[2] for r in outpool) < min(r[2] for r in inpool)


def test_preds_file_roundtrip(tmp_path, bench, keys):
    rows = [(k, c, 0.5, 0.5) for k in keys[:2] for c in gpu.cands_of(bench, k)]
    p = gpu.write_preds("X__default", rows, out_dir=tmp_path, with_prob=True)
    back = gpu.read_preds(p)
    assert set(back) == set(keys[:2])
