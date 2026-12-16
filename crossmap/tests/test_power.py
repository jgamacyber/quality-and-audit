import numpy as np

from crossmap.stats.power_h5 import PARAMS, signflip_pvalue, simulate_power

FAST = {**PARAMS, "n_sims": 150, "n_perm": 500}


def test_exact_signflip_minimum_pvalue():
    # n = 6, todas as diferenças positivas: p exato bilateral = 2/64
    p = signflip_pvalue(np.ones(6), np.random.default_rng(0), n_perm=2000)
    assert abs(p - 2 / 64) < 1e-12


def test_power_grows_with_n_and_effect():
    low = simulate_power(6, 0.15, FAST, np.random.default_rng(1))
    high = simulate_power(12, 0.30, FAST, np.random.default_rng(1))
    assert high > low and high > 0.95


def test_null_effect_keeps_type_i_error():
    pw = simulate_power(10, 0.0, FAST, np.random.default_rng(2))
    assert pw < 0.12   # alfa nominal 0,05 com folga para o erro de Monte Carlo


def test_deterministic_given_seed():
    a = simulate_power(8, 0.2, FAST, np.random.default_rng(3))
    b = simulate_power(8, 0.2, FAST, np.random.default_rng(3))
    assert a == b
