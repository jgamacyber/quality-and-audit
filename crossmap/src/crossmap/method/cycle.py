"""M2 — consistência de ciclo no grafo de normas (Fase 4d).

Entrada: probabilidades calibradas P[(A, B)][a][b] de "o requisito a da norma A mapeia para b da norma B", para toda
aresta dirigida do grafo (configs/phase4_graph.yaml). Duas restrições estruturais de um crosswalk:
  * simetria:      a ~ b  (A->B)   <=>  b ~ a  (B->A)
  * transitividade: a ~ b (A->B) e b ~ c (B->C)  =>  a ~ c (A->C)   (triângulo de normas A, B, C)
Não são leis rígidas (mapeamentos parciais "subconjunto de" quebram a transitividade), por isso as duas versões
penalizam a violação em vez de proibi-la:
  * soft_refine  — penalidade suave: cada p_ac é puxado para a evidência do sentido inverso e dos caminhos de 2 passos
                   (minimiza sum (p - p0)^2 + lam * sum (p - evidência)^2 por iteração de ponto fixo).
  * ilp_refine   — versão lógica (ILP): escolhe x_ab ∈ {0,1} maximizando sum w_ab x_ab − mu_s·viol_sim − mu_t·viol_trans,
                   w = logit(p) − logit(t). Resolvido com scipy.optimize.milp, por componente de triângulo.
cycle_rates() dá a taxa formal de consistência (simetria e transitividade) de um conjunto de decisões, e
pair_consistency() dá, por par, um sinal de consistência usado como atributo de confiança no M3.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import permutations

import numpy as np

EPS = 1e-4
Probs = dict  # {(A, B): {a: {b: p}}}


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def norms_of(P: Probs) -> set[str]:
    return {n for e in P for n in e}


def triangles(P: Probs) -> list[tuple[str, str, str]]:
    """Ternos ordenados (A, B, C) com as arestas dirigidas A->B, B->C e A->C presentes."""
    return [(a, b, c) for a, b, c in permutations(sorted(norms_of(P)), 3)
            if (a, b) in P and (b, c) in P and (a, c) in P]


def get(P: Probs, A: str, B: str, a: str, b: str, default: float = 0.0) -> float:
    return P.get((A, B), {}).get(a, {}).get(b, default)


# ---------------------------------------------------------------- evidência estrutural
def evidence(P: Probs, A: str, C: str, a: str, c: str, tri_by_ac: dict) -> list[float]:
    """Evidências para a~c: o sentido inverso e, para cada norma intermediária B, max_b p_ab·p_bc."""
    ev = []
    if (C, A) in P:
        ev.append(get(P, C, A, c, a))
    for B in tri_by_ac.get((A, C), ()):
        row = P[(A, B)].get(a, {})
        best = 0.0
        for b, pab in row.items():
            pbc = get(P, B, C, b, c)
            if pab * pbc > best:
                best = pab * pbc
        ev.append(best)
    return ev


def _tri_index(P: Probs) -> dict:
    idx = defaultdict(list)
    for A, B, C in triangles(P):
        idx[(A, C)].append(B)
    return idx


def _pct(v: np.ndarray) -> np.ndarray:
    """Percentil dentro da consulta (0 = pior, 1 = melhor; empates pela média)."""
    if len(v) == 1:
        return np.ones(1)
    order = np.argsort(np.argsort(v, kind="stable"), kind="stable").astype(float)
    out = np.empty(len(v))
    for val in np.unique(v):
        m = v == val
        out[m] = order[m].mean()
    return out / (len(v) - 1)


def soft_refine_rank(P: Probs, lam: float = 0.5, iters: int = 1) -> Probs:
    """Versão suave por posto (v2, emenda pré-teste). Para cada consulta (a, C), cada fonte de evidência (sentido
    inverso; caminho por cada norma B) vira percentil DENTRO da consulta, só entre os candidatos para os quais ela
    existe (ausente = sem evidência, não zero). Escore = (pct(p) + lam·média dos pct de evidência) / (1 + lam).
    Invariante à escala das probabilidades das outras arestas (evita o efeito "hub" da versão v1)."""
    tri = _tri_index(P)
    cur = P
    for _ in range(iters):
        nxt = {}
        for (A, C), rows in P.items():
            nxt[(A, C)] = {}
            for a, row in rows.items():
                cs = list(row)
                base = _pct(np.array([cur[(A, C)][a][c] for c in cs]))
                acc, cnt = np.zeros(len(cs)), np.zeros(len(cs))
                sources = []
                if (C, A) in cur:
                    sources.append([cur[(C, A)].get(c, {}).get(a) for c in cs])
                for B in tri.get((A, C), ()):
                    rab = cur[(A, B)].get(a, {})
                    vals = []
                    for c in cs:
                        best = None
                        for b, pab in rab.items():
                            pbc = cur[(B, C)].get(b, {}).get(c)
                            if pbc is not None and (best is None or pab * pbc > best):
                                best = pab * pbc
                        vals.append(best)
                    sources.append(vals)
                for vals in sources:
                    m = np.array([v is not None for v in vals])
                    if m.sum() >= 2:
                        acc[m] += _pct(np.array([v for v in vals if v is not None], dtype=float))
                        cnt[m] += 1
                ev = np.where(cnt > 0, acc / np.maximum(cnt, 1), base)
                nxt[(A, C)][a] = dict(zip(cs, ((base + lam * ev) / (1 + lam)).tolist()))
        cur = nxt
    return cur


def soft_refine(P: Probs, lam: float = 0.5, iters: int = 3, use_paths: bool = True) -> Probs:
    """Penalidade suave (v1). p <- (p0 + lam·mean(evidência)) / (1 + lam), iterado (Jacobi) `iters` vezes."""
    tri = _tri_index(P) if use_paths else {}
    p0 = P
    cur = P
    for _ in range(iters):
        nxt = {}
        for (A, C), rows in p0.items():
            nxt[(A, C)] = {}
            for a, row in rows.items():
                out = {}
                for c, p in row.items():
                    ev = evidence(cur, A, C, a, c, tri)
                    out[c] = (p + lam * float(np.mean(ev))) / (1 + lam) if ev else p
                nxt[(A, C)][a] = out
        cur = nxt
    return cur


# ---------------------------------------------------------------- taxa formal de consistência
def cycle_rates(X: dict) -> dict:
    """X[(A,B)][a] = conjunto de b aceitos. Devolve taxas de simetria e de transitividade (fechamento de caminhos)."""
    sym_n = sym_ok = 0
    for (A, B), rows in X.items():
        if (B, A) not in X:
            continue
        for a, bs in rows.items():
            for b in bs:
                sym_n += 1
                sym_ok += a in X[(B, A)].get(b, ())
    tr_n = tr_ok = 0
    for A, B, C in triangles(X):
        for a, bs in X[(A, B)].items():
            acs = X[(A, C)].get(a, ())
            for b in bs:
                for c in X[(B, C)].get(b, ()):
                    tr_n += 1
                    tr_ok += c in acs
    return {"sym_rate": sym_ok / sym_n if sym_n else float("nan"), "sym_n": sym_n,
            "trans_rate": tr_ok / tr_n if tr_n else float("nan"), "trans_n": tr_n}


def threshold(P: Probs, t: float) -> dict:
    return {e: {a: {b for b, p in row.items() if p >= t} for a, row in rows.items()} for e, rows in P.items()}


def pair_consistency(P: Probs) -> Probs:
    """Sinal por par para o M3: média das evidências estruturais (0 quando não há nenhuma)."""
    tri = _tri_index(P)
    out = {}
    for (A, C), rows in P.items():
        out[(A, C)] = {a: {c: (float(np.mean(ev)) if (ev := evidence(P, A, C, a, c, tri)) else 0.0)
                           for c in row} for a, row in rows.items()}
    return out


# ---------------------------------------------------------------- versão ILP
def ilp_refine(P: Probs, t: float = 0.5, mu_sym: float = 1.0, mu_trans: float = 1.0, topk: int = 5,
               time_limit: float = 60.0, bonus: float = 1.0) -> tuple[Probs, dict, dict]:
    """ILP com violações penalizadas. Variáveis só para os top-k candidatos de cada consulta (os demais ficam 0).
    Devolve (escores, X, info): escore = p + bonus·x, de modo que os pares escolhidos sobem no ranking, e X = decisões."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    var, w = {}, []
    for (A, B), rows in P.items():
        for a, row in rows.items():
            for b, p in sorted(row.items(), key=lambda kv: -kv[1])[:topk]:
                var[(A, B, a, b)] = len(w)
                w.append(float(_logit(p) - _logit(t)))
    n_x = len(var)
    rows_i, cols_i, vals, lo, hi, cost = [], [], [], [], [], list(-np.array(w))
    nv = n_x

    def add_slack(mu):
        nonlocal nv
        cost.append(mu)
        nv += 1
        return nv - 1

    r = 0
    # simetria: x_ab − x_ba ≤ s  e  x_ba − x_ab ≤ s  (um s por par não ordenado)
    seen = set()
    for (A, B, a, b), i in var.items():
        key = tuple(sorted([(A, a), (B, b)]))
        if key in seen:
            continue
        seen.add(key)
        j = var.get((B, A, b, a))
        s = add_slack(mu_sym)
        for coef_i, coef_j in ((1, -1), (-1, 1)):
            rows_i += [r, r]
            cols_i += [i, s]
            vals += [coef_i, -1]
            if j is not None:
                rows_i.append(r)
                cols_i.append(j)
                vals.append(coef_j)
            lo.append(-np.inf)
            hi.append(0)
            r += 1
    # transitividade: x_ab + x_bc − x_ac ≤ 1 + v
    for A, B, C in triangles(P):
        for (A_, B_, a, b), i in list(var.items()):
            if (A_, B_) != (A, B):
                continue
            for c in P[(B, C)].get(b, {}):
                j = var.get((B, C, b, c))
                if j is None:
                    continue
                k = var.get((A, C, a, c))
                v = add_slack(mu_trans)
                rows_i += [r, r, r]
                cols_i += [i, j, v]
                vals += [1, 1, -1]
                if k is not None:
                    rows_i.append(r)
                    cols_i.append(k)
                    vals.append(-1)
                lo.append(-np.inf)
                hi.append(1)
                r += 1
    integrality = np.r_[np.ones(n_x), np.zeros(nv - n_x)]
    cons = []
    if r:
        cons = [LinearConstraint(coo_matrix((vals, (rows_i, cols_i)), shape=(r, nv)).tocsr(), lo, hi)]
    res = milp(np.array(cost), constraints=cons, integrality=integrality, bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "disp": False})
    x = np.zeros(n_x) if res.x is None else np.round(res.x[:n_x])
    X = {e: {a: set() for a in rows} for e, rows in P.items()}
    out = {e: {a: dict(row) for a, row in rows.items()} for e, rows in P.items()}
    for (A, B, a, b), i in var.items():
        if x[i] > 0.5:
            X[(A, B)][a].add(b)
            out[(A, B)][a][b] = out[(A, B)][a][b] + bonus
    info = {"status": int(res.status), "message": str(res.message), "n_vars": n_x, "n_cons": r,
            "objective": None if res.fun is None else float(-res.fun)}
    return out, X, info
