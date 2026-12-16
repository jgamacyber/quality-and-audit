import math

import numpy as np

from crossmap.eval.metrics import (apply_platt, average_precision_at_k, brier, ece, fit_platt, ndcg_at_k,
                                   precision_at_k, rank_candidates, recall_at_k, reciprocal_rank)

R = ["a", "b", "c", "d", "e"]


def test_precision_recall_mrr():
    rel = {"b", "d"}
    assert precision_at_k(R, rel, 2) == 0.5
    assert recall_at_k(R, rel, 4) == 1.0
    assert reciprocal_rank(R, rel) == 0.5


def test_average_precision_known_value():
    # relevantes nas posições 2 e 4: AP = (1/2 + 2/4) / 2 = 0,5
    assert abs(average_precision_at_k(R, {"b", "d"}, 10) - 0.5) < 1e-12
    assert average_precision_at_k(R, {"a", "b"}, 10) == 1.0


def test_ndcg_known_value():
    v = ndcg_at_k(R, {"b"}, 10)
    assert abs(v - (1 / math.log2(3))) < 1e-12
    assert ndcg_at_k(R, {"a"}, 10) == 1.0


def test_ties_broken_by_seed_not_alphabet():
    cands = [f"c{i}" for i in range(50)]
    zeros = np.zeros(50)
    firsts = {rank_candidates(cands, zeros, np.random.default_rng(s))[0] for s in range(20)}
    assert len(firsts) > 5                     # empates não favorecem sempre o mesmo candidato
    assert rank_candidates(cands, zeros, np.random.default_rng(1)) == rank_candidates(cands, zeros, np.random.default_rng(1))


def test_scores_dominate_tiebreak():
    assert rank_candidates(["x", "y", "z"], np.array([0.1, 0.9, 0.5]), np.random.default_rng(0)) == ["y", "z", "x"]


def test_platt_recovers_monotone_calibration():
    rng = np.random.default_rng(0)
    s = rng.normal(size=4000)
    y = (rng.random(4000) < 1 / (1 + np.exp(-(2 * s - 1)))).astype(float)
    p = apply_platt(s, fit_platt(s, y))
    assert ece(p, y) < 0.03
    assert brier(p, y) < brier(np.full_like(p, y.mean()), y)


def test_ece_perfect_and_bad():
    y = np.array([0, 1] * 50, dtype=float)
    assert ece(y, y) == 0.0
    assert ece(np.full(100, 0.9), y) > 0.35
