"""M1: garantias de cobertura em dados sintéticos com resposta conhecida."""
import math

import numpy as np
import pytest

from crossmap.method import conformal as M


def synth(n, rng, shift=0.0, n_cand=30):
    """Consultas permutáveis: positivos com escore maior em média; `shift` desloca todos os escores."""
    out = []
    for i in range(n):
        n_pos = rng.integers(1, 4)
        pos = np.zeros(n_cand, bool)
        pos[rng.choice(n_cand, n_pos, replace=False)] = True
        s = rng.normal(0, 1, n_cand) + 1.5 * pos + shift
        out.append(M.Query(f"q{i}", "G" + str(i % 3), "P", s, pos, M.query_features(s)))
    return out


@pytest.mark.parametrize("alpha", [0.05, 0.10, 0.20])
def test_scp_marginal_coverage(alpha):
    rng = np.random.default_rng(0)
    cov = []
    for _ in range(400):
        cal, test = synth(60, rng), synth(40, rng)
        cov.append(np.mean([r["covered"] for r in M.run_variant("scp", cal, test, alpha)]))
    n = 60
    lo = 1 - alpha
    hi = 1 - alpha + 1 / (n + 1)
    assert lo - 0.01 <= np.mean(cov) <= hi + 0.01


@pytest.mark.parametrize("alpha", [0.05, 0.10, 0.20])
def test_crc_controls_fnr(alpha):
    rng = np.random.default_rng(1)
    fnr = []
    for _ in range(400):
        cal, test = synth(60, rng), synth(40, rng)
        fnr.append(np.mean([r["fnr"] for r in M.run_variant("crc", cal, test, alpha)]))
    assert np.mean(fnr) <= alpha + 0.01
    assert np.mean(fnr) >= alpha - 0.06          # não é trivialmente conservador


@pytest.mark.parametrize("alpha", [0.10, 0.20])
def test_topk_coverage(alpha):
    rng = np.random.default_rng(2)
    cov = [np.mean([r["covered"] for r in M.run_variant("topk", synth(60, rng), synth(40, rng), alpha)])
           for _ in range(300)]
    assert np.mean(cov) >= 1 - alpha - 0.01


def test_weighted_equals_scp_with_equal_weights():
    rng = np.random.default_rng(3)
    r = rng.normal(size=57)
    for alpha in (0.05, 0.1, 0.2):
        assert M.weighted_tau(r, np.ones(57), 1.0, alpha) == M.scp_tau(r, alpha)


def test_scp_tau_edge_cases():
    assert M.scp_tau(np.arange(10.0), 0.05) == -math.inf     # n pequeno demais: conjunto com tudo
    assert M.scp_tau(np.arange(19.0), 0.05) == 0.0           # k = floor(0.05 * 20) = 1


def test_weighted_restores_coverage_under_shift():
    """Mudança de covariável: no teste, consultas 'difíceis' (positivos fracos) são mais frequentes."""
    rng = np.random.default_rng(4)

    def mix(n, p_hard):
        qs = []
        for i in range(n):
            hard = rng.uniform() < p_hard
            pos = np.zeros(30, bool)
            pos[rng.choice(30, 2, replace=False)] = True
            s = rng.normal(0, 1, 30) + (0.3 if hard else 2.5) * pos + (1.0 if hard else 0.0)
            qs.append(M.Query(f"q{i}", "G", "P", s, pos, M.query_features(s)))
        return qs

    cov_scp, cov_w = [], []
    for _ in range(150):
        cal, test = mix(120, 0.2), mix(60, 0.7)
        cov_scp.append(np.mean([r["covered"] for r in M.run_variant("scp", cal, test, 0.1)]))
        cov_w.append(np.mean([r["covered"] for r in M.run_variant("weighted", cal, test, 0.1)]))
    assert np.mean(cov_w) > np.mean(cov_scp)             # o peso corrige na direção certa
    assert np.mean(cov_w) >= 0.85


def test_mondrian_group_coverage():
    rng = np.random.default_rng(5)
    by_g = {"G0": [], "G1": [], "G2": []}
    for _ in range(200):
        cal, test = synth(150, rng), synth(60, rng)
        for r in M.run_variant("mondrian", cal, test, 0.2):
            by_g[r["group"]].append(r["covered"])
    for g, v in by_g.items():
        assert np.mean(v) >= 0.8 - 0.015, g


def test_clopper_pearson():
    lo, hi = M.clopper_pearson(45, 50)
    assert 0.78 < lo < 0.80 and 0.96 < hi < 0.98


@pytest.mark.parametrize("alpha", [0.10, 0.20])
def test_topk_fnr_controls_fnr(alpha):
    rng = np.random.default_rng(6)
    fnr = [np.mean([r["fnr"] for r in M.run_variant("topk_fnr", synth(60, rng), synth(40, rng), alpha)])
           for _ in range(300)]
    assert np.mean(fnr) <= alpha + 0.01
