"""B7: exemplos sem vazamento, pontuação por fold e avaliação de predições por fold."""
import csv

import numpy as np
import pytest

from crossmap.baselines import contrastive as C
from crossmap.eval import run_eval as R
from crossmap.eval.data import doc_text, load_bench, preds_dir


@pytest.fixture(scope="module")
def bench():
    return load_bench()


@pytest.fixture(scope="module")
def base(bench):
    path = preds_dir() / "B2_dense-bgem3__default.csv"
    if not path.exists():
        pytest.skip("predições do bge-m3 ausentes")
    return R.load_preds(path)[0]


def test_examples_only_from_train_val(bench, base):
    for fold in bench.folds:
        ex = C.build_examples(bench, fold, base, n_neg=1, pool=10, seed=0)
        allowed = {doc_text(bench.reqs[bench.queries[k]["query_uid"]]) for k in fold["train_val"]}
        held = {doc_text(bench.reqs[bench.queries[k]["query_uid"]]) for k in fold["calibration"] + fold["test"]}
        anchors = {a for a, _, _ in ex}
        assert anchors <= allowed
        assert not (anchors & (held - allowed))
        n_pos = sum(len(bench.queries[k]["positives"] & set(bench.candidates(k))) for k in fold["train_val"])
        assert len(ex) == n_pos


def test_hard_negatives_are_not_positives(bench, base):
    fold = bench.folds[0]
    text2uid = {doc_text(r): u for u, r in bench.reqs.items()}
    by_anchor = {}
    for k in fold["train_val"]:
        by_anchor.setdefault(doc_text(bench.reqs[bench.queries[k]["query_uid"]]), set()).update(bench.queries[k]["positives"])
    for a, _, n in C.build_examples(bench, fold, base, seed=1):
        assert n and text2uid[n] not in by_anchor[a]


def test_score_fold_covers_calibration_and_test(bench):
    fold = bench.folds[1]
    rng = np.random.default_rng(0)
    rows = C.score_fold(bench, fold, lambda texts: rng.normal(size=(len(texts), 8)))
    keys = {k for k, _, _ in rows}
    assert keys == set(fold["calibration"]) | set(fold["test"])
    assert all(-1.0001 <= s <= 1.0001 for _, _, s in rows)
    n = sum(len(bench.candidates(k)) for k in keys)
    assert len(rows) == n


def test_fold_specific_eval_matches_plain_eval(bench, base, tmp_path):
    """Se cada 'modelo por fold' devolve os escores do bge-m3, as métricas de teste batem com as do B2."""
    path = tmp_path / "B7_fake__s0.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "query_key", "cand_uid", "score"])
        for f in bench.folds:
            for k in f["calibration"] + f["test"]:
                for c, s in base[k].items():
                    w.writerow([f["held_out_pair"], k, c, f"{s:.7f}"])
    loaded = {"s0": R.load_fold_preds(path), "s1": R.load_fold_preds(path)}
    assert R.load_fold_preds(preds_dir() / "B2_dense-bgem3__default.csv") is None
    seeds = [0, 1]
    qindex = {k: i for i, k in enumerate(sorted(bench.queries))}
    rows = R.eval_fold_specific(bench, "B7_fake", loaded, seeds, qindex)
    assert len(rows) == len(bench.folds)
    for row, f in zip(rows, bench.folds):
        m, _ = R.query_metrics(bench, base, f["test"], seeds, qindex)
        assert row["MAP@10"] == pytest.approx(round(float(m[:, R.METRICS.index("MAP@10")].mean()), 4), abs=1e-4)
        assert row["MAP@10_sd"] == 0.0
