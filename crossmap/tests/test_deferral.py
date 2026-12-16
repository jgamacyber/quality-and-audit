"""M3: regra de custo esperado, comparadores e AURC em dados sintéticos com resposta conhecida."""
import numpy as np
import pytest

from crossmap.method import deferral as D


def synth(n, rng, n_cand=20, calibrated=True):
    """p verdadeiramente calibrado: positivo ~ Bernoulli(p)."""
    qs = []
    for i in range(n):
        p = rng.beta(0.3, 3.0, n_cand)
        pos = rng.uniform(size=n_cand) < p
        if not calibrated:
            p = np.clip(p * 3, 0, 1)
        qs.append(D.QP(f"q{i}", "G", p, pos))
    return qs


def test_bayes_set_and_costs():
    p = np.array([0.9, 0.4, 0.1])
    acc = D.bayes_set(p, r_fp=1, r_fn=1)
    assert acc.tolist() == [True, False, False]
    assert D.expected_cost(p, acc, 1, 1) == pytest.approx(0.1 + 0.4 + 0.1)
    assert D.realized_cost(acc, np.array([True, True, False]), 2, 5) == pytest.approx(5)


def test_expected_cost_is_unbiased_when_calibrated():
    rng = np.random.default_rng(0)
    qs = synth(4000, rng)
    e = [D.m3_decide(q, 2, 5)[1] for q in qs]
    r = [D.realized_cost(D.m3_decide(q, 2, 5)[0], q.pos, 2, 5) for q in qs]
    assert np.mean(e) == pytest.approx(np.mean(r), rel=0.05)


@pytest.mark.parametrize("r_fp,r_fn", [(2, 5), (1, 10), (0.5, 2)])
def test_m3_beats_extremes_when_calibrated(r_fp, r_fn):
    rng = np.random.default_rng(1)
    cal, test = synth(300, rng), synth(600, rng)
    cost = {pol: np.mean([r["cost"] for r in D.policy_costs(pol, cal, test, r_fp, r_fn)])
            for pol in ("m3", "human", "threshold")}
    assert cost["m3"] <= cost["human"] + 1e-9
    assert cost["m3"] <= cost["threshold"] + 0.02


def test_maxconf_and_l2d_run():
    rng = np.random.default_rng(2)
    cal, test = synth(200, rng), synth(100, rng)
    for pol in ("maxconf", "l2d"):
        rows = D.policy_costs(pol, cal, test, 2, 5)
        assert len(rows) == 100 and all(r["cost"] >= 0 for r in rows)


def test_m3c_respects_conformal_set():
    q = D.QP("q", "G", np.array([0.9, 0.8, 0.1]), np.array([True, False, False]),
             in_set=np.array([True, False, True]))
    acc, _ = D.m3_decide(q, 1, 1, use_set=True, out_rate=0.01)
    assert acc.tolist() == [True, False, False]


def test_risk_coverage_and_aurc():
    conf = np.array([0.9, 0.8, 0.1])
    cost = np.array([0.0, 1.0, 2.0])
    cov, risk, aurc = D.risk_coverage(conf, cost)
    assert cov.tolist() == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert risk.tolist() == pytest.approx([0.0, 0.5, 1.0])
    assert aurc == pytest.approx(0.5)


def test_paired_bootstrap_detects_difference():
    rng = np.random.default_rng(3)
    a = rng.normal(0, 1, 300)
    b = a + 0.5
    m, lo, hi = D.paired_bootstrap(a, b, n=2000)
    assert m == pytest.approx(-0.5) and hi < 0


def test_pair_decide_regions():
    acc, dfr, ec = D.pair_decide(np.array([0.05, 0.3, 0.9]), r_fp=2, r_fn=5)
    # p=0.05: rejeita (0.25); p=0.3: min(1.4, 1.5) > 1 -> revisa; p=0.9: aceita (0.2)
    assert acc.tolist() == [False, False, True] and dfr.tolist() == [False, True, False]
    assert ec.tolist() == pytest.approx([0.25, 1.0, 0.2])


@pytest.mark.parametrize("r_fp,r_fn", [(2, 5), (1, 10), (0.5, 2), (5, 20)])
def test_pair_m3_beats_human_and_threshold_when_calibrated(r_fp, r_fn):
    rng = np.random.default_rng(7)
    cal, test = synth(300, rng), synth(600, rng)
    cost = {pol: np.mean([r["cost"] for r in D.pair_policy_costs(pol, cal, test, r_fp, r_fn)])
            for pol in ("m3p", "human_p", "threshold_p", "maxconf_p", "l2d_p")}
    assert cost["m3p"] <= cost["human_p"]
    assert cost["m3p"] <= cost["threshold_p"] + 1e-9
    assert cost["m3p"] <= 1.02 * min(cost["maxconf_p"], cost["l2d_p"])   # ótimo de Bayes em esperança (ruído amostral)
