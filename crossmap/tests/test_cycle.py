"""Testes sintéticos do M2: grafo de 3 normas com mapeamento verdadeiro transitivo e probabilidades ruidosas."""
import numpy as np

from crossmap.method import cycle as C


def synth(n=30, noise=0.25, seed=0):
    """Cada requisito pertence a um conceito latente; a~b sse mesmo conceito. Normas A, B, C, todas as arestas."""
    rng = np.random.default_rng(seed)
    norms = ["A", "B", "Cn"]
    concept = {N: {f"{N}{i}": int(rng.integers(0, n // 2)) for i in range(n)} for N in norms}
    P, gold = {}, {}
    for X in norms:
        for Y in norms:
            if X == Y:
                continue
            P[(X, Y)], gold[(X, Y)] = {}, {}
            for a, ca in concept[X].items():
                P[(X, Y)][a], gold[(X, Y)][a] = {}, set()
                for b, cb in concept[Y].items():
                    y = ca == cb
                    p = float(np.clip((0.7 if y else 0.15) + rng.normal(0, noise), 0.001, 0.999))
                    P[(X, Y)][a][b] = p
                    if y:
                        gold[(X, Y)][a].add(b)
    return P, gold


def auc(P, gold):
    s, y = [], []
    for e, rows in P.items():
        for a, row in rows.items():
            for b, p in row.items():
                s.append(p)
                y.append(b in gold[e][a])
    s, y = np.array(s), np.array(y)
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    npos = y.sum()
    return (ranks[y].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos))


def f1(X, gold):
    tp = fp = fn = 0
    for e, rows in gold.items():
        for a, g in rows.items():
            x = X[e].get(a, set())
            tp += len(x & g)
            fp += len(x - g)
            fn += len(g - x)
    return 2 * tp / (2 * tp + fp + fn)


def test_triangles_and_rates_on_gold():
    P, gold = synth()
    assert len(C.triangles(P)) == 6
    r = C.cycle_rates(gold)
    assert r["sym_rate"] == 1.0 and r["trans_rate"] == 1.0


def test_soft_refine_improves_ranking_and_consistency():
    P, gold = synth(noise=0.3, seed=1)
    R = C.soft_refine(P, lam=1.0, iters=2)
    assert auc(R, gold) > auc(P, gold) + 0.01
    assert C.cycle_rates(C.threshold(R, 0.4))["trans_rate"] >= C.cycle_rates(C.threshold(P, 0.4))["trans_rate"]


def test_soft_refine_lam0_is_identity():
    P, _ = synth(n=10)
    R = C.soft_refine(P, lam=0.0)
    assert all(R[e][a][b] == P[e][a][b] for e in P for a in P[e] for b in P[e][a])


def test_ilp_mu0_equals_threshold_on_topk():
    P, _ = synth(n=12, seed=2)
    _, X, info = C.ilp_refine(P, t=0.5, mu_sym=0.0, mu_trans=0.0, topk=100)
    assert info["status"] == 0
    T = C.threshold(P, 0.5)
    assert all(X[e][a] == T[e][a] for e in P for a in P[e])


def test_ilp_large_mu_is_consistent_and_better():
    P, gold = synth(n=16, noise=0.3, seed=3)
    _, X, info = C.ilp_refine(P, t=0.5, mu_sym=50, mu_trans=50, topk=6)
    assert info["status"] == 0
    r = C.cycle_rates(X)
    assert r["sym_rate"] == 1.0 and r["trans_rate"] == 1.0
    assert f1(X, gold) >= f1(C.threshold(P, 0.5), gold) - 1e-9


def test_pair_consistency_range():
    P, _ = synth(n=8)
    S = C.pair_consistency(P)
    v = [S[e][a][b] for e in S for a in S[e] for b in S[e][a]]
    assert min(v) >= 0 and max(v) <= 1


def test_soft_rank_improves_and_lam0_keeps_order():
    P, gold = synth(noise=0.3, seed=1)
    R = C.soft_refine_rank(P, lam=1.0)
    assert auc(R, gold) > auc(P, gold)
    R0 = C.soft_refine_rank(P, lam=0.0)
    for e in P:
        for a in P[e]:
            cs = list(P[e][a])
            assert np.argsort([P[e][a][c] for c in cs]).tolist() == np.argsort([R0[e][a][c] for c in cs]).tolist()


def test_soft_rank_ignores_hub_scale():
    """Multiplicar todas as probabilidades de uma aresta intermediária por uma constante não muda o resultado."""
    P, _ = synth(n=10, seed=4)
    Q = {e: {a: {b: (p * 0.3 if e == ("A", "B") else p) for b, p in r.items()} for a, r in rows.items()}
         for e, rows in P.items()}
    R1, R2 = C.soft_refine_rank(P, 0.5), C.soft_refine_rank(Q, 0.5)
    e = ("A", "Cn")
    assert all(abs(R1[e][a][c] - R2[e][a][c]) < 1e-12 for a in R1[e] for c in R1[e][a])
