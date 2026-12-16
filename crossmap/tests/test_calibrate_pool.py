import numpy as np
from crossmap.eval.run_eval import calibrate_platt


def test_platt_ignores_out_of_pool_offset():
    rng = np.random.default_rng(0)
    s_in = rng.uniform(0, 1, 400)
    y_in = (rng.uniform(0, 1, 400) < s_in).astype(float)        # calibrado por construção
    s = np.concatenate([s_in, -1000 + rng.uniform(0, 1, 600)])
    y = np.concatenate([y_in, (rng.uniform(0, 1, 600) < 0.01).astype(float)])
    p = calibrate_platt(s, y, s)
    assert np.unique(np.round(p[:400], 6)).size > 50               # dentro do pool: probabilidades variam com o escore
    assert np.corrcoef(p[:400], s_in)[0, 1] > 0.99
    assert np.allclose(p[400:], p[400])                            # fora do pool: constante = taxa observada
    assert p[400] < 0.05


def test_without_pool_is_plain_platt():
    s = np.linspace(0, 1, 50); y = (s > 0.5).astype(float)
    p = calibrate_platt(s, y, s)
    assert p[0] < 0.5 < p[-1]
