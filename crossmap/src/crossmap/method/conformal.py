"""M1 — predição conforme para mapeamento entre normas (C2).

Cada consulta q (requisito de origem × norma-alvo) tem candidatos c com escore s(q, c) (maior = mais provável)
e um conjunto de positivos P(q). O conjunto conforme é S(q) = {c : s(q, c) >= tau}.

Variantes (tau calibrado só no split de calibração do fold; o teste nunca entra no ajuste):
  scp       split conformal com cobertura da consulta inteira: P(P(q) ⊆ S(q)) >= 1 - alpha.
            Não conformidade da consulta de calibração: r_i = min_{p in P_i} s(i, p);
            tau = r_(k), k = floor(alpha (n + 1)) (k = 0 -> tau = -inf, conjunto com tudo).
  crc       conformal risk control (Angelopoulos et al., 2024, ICLR) sobre a taxa de falsos negativos
            L_i(t) = |{p in P_i : s(i, p) < t}| / |P_i|; maior t com (n R(t) + 1) / (n + 1) <= alpha.
  mondrian  scp separado por norma-alvo; grupo com menos de ceil(1/alpha) - 1 consultas usa o tau agregado.
  weighted  scp ponderado para mudança de covariáveis (Tibshirani et al., 2019, NeurIPS): pesos
            w(x) = p(teste|x) / p(cal|x) estimados por regressão logística sobre atributos do vetor de escores
            (sem texto e sem rótulo do teste); massa do ponto de teste vai para +inf.
  topk      baseline: menor k global com cobertura da consulta inteira >= (1 - alpha)(1 + 1/n) na calibração.
  topk_fnr  baseline do crc: menor k global cujo risco de FNR passa no mesmo critério do crc.

Garantias: scp, crc e topk valem sob permutabilidade entre calibração e teste; em LOPO a norma muda, então a
cobertura é sempre reportada por norma de teste (H1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

VARIANTS = ("scp", "crc", "mondrian", "weighted", "topk", "topk_fnr")
QUERY_LEVEL = ("scp", "mondrian", "weighted", "topk")   # garantem P(todos os positivos no conjunto) >= 1 - alpha
FNR_LEVEL = ("crc", "topk_fnr")                         # garantem E[fração de positivos perdidos] <= alpha


@dataclass
class Query:
    key: str
    group: str                      # norma-alvo (Mondrian)
    pair: str                       # par de normas da consulta
    scores: np.ndarray              # escore de cada candidato
    pos: np.ndarray                 # máscara booleana dos positivos
    feats: np.ndarray = field(default=None)

    @property
    def r(self) -> float:           # menor escore entre os positivos
        return float(self.scores[self.pos].min())


def query_features(s: np.ndarray, top: int = 20) -> np.ndarray:
    """Atributos do vetor de escores (independentes do rótulo e do texto) para o classificador de domínio."""
    z = np.sort(s)[::-1][:top]
    z = np.pad(z, (0, max(0, top - len(z))), constant_values=z[-1] if len(z) else 0.0)
    e = np.exp(z - z.max())
    p = e / e.sum()
    return np.array([z[0], z[0] - z[1], z[:5].mean(), z.std(), -(p * np.log(p + 1e-12)).sum(), math.log(len(s))])


def make_queries(bench, scores: dict, keys) -> list[Query]:
    out = []
    for k in keys:
        if k not in scores:
            continue
        q = bench.queries[k]
        cands = bench.candidates(k)
        s = np.array([scores[k].get(c, -1e9) for c in cands], dtype=float)
        pos = np.array([c in q["positives"] for c in cands])
        if not pos.any():
            continue
        out.append(Query(k, q["target_norm"], q["pair"], s, pos, query_features(s)))
    return out


# ---------------------------------------------------------------- limiares
def scp_tau(r: np.ndarray, alpha: float) -> float:
    n = len(r)
    k = math.floor(alpha * (n + 1))
    return -math.inf if k < 1 else float(np.sort(r)[k - 1])


def crc_tau(cal: list[Query], alpha: float) -> float:
    n = len(cal)
    cands = np.unique(np.concatenate([q.scores[q.pos] for q in cal]))[::-1]   # do maior para o menor
    best = -math.inf
    for t in cands:                                                             # risco cresce com t
        risk = np.mean([(q.scores[q.pos] < t).mean() for q in cal])
        if (n * risk + 1) / (n + 1) <= alpha:
            best = float(t)
            break
    return best


def weighted_tau(r: np.ndarray, w_cal: np.ndarray, w_test: float, alpha: float) -> float:
    """tau = -q, com q o quantil 1-alpha de sum_i p_i delta(-r_i) + p_test delta(+inf) (Tibshirani et al., 2019).

    Equivale ao maior r_(m) (r em ordem crescente) com massa(r_(1..m-1)) + p_test <= alpha. Com pesos iguais,
    reduz-se ao scp: tau = r_(floor(alpha (n + 1))).
    """
    order = np.argsort(r, kind="stable")
    r_sorted, w_sorted = r[order], w_cal[order]
    total = w_sorted.sum() + w_test
    below = np.concatenate([[0.0], np.cumsum(w_sorted)[:-1]]) / total   # massa estritamente abaixo de r_(m)
    ok = below + w_test / total <= alpha + 1e-12
    if not ok.any():
        return -math.inf
    return float(r_sorted[np.where(ok)[0].max()])


def domain_weights(cal: list[Query], test: list[Query], clip: float = 20.0):
    """w(x) = p(teste|x)/p(cal|x) * n_cal/n_test, via regressão logística (estimada com dados não rotulados)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = np.vstack([q.feats for q in cal] + [q.feats for q in test])
    y = np.r_[np.zeros(len(cal)), np.ones(len(test))]
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=1000).fit(sc.transform(X), y)
    p = clf.predict_proba(sc.transform(X))[:, 1].clip(1e-6, 1 - 1e-6)
    w = (p / (1 - p)) * (len(cal) / len(test))
    w = np.minimum(w, clip)
    return w[: len(cal)], w[len(cal):]


def topk_k(cal: list[Query], alpha: float) -> int:
    n = len(cal)
    need = min(1.0, (1 - alpha) * (1 + 1 / n))
    ranks = []
    for q in cal:                          # posição (1-based) do pior positivo
        order = np.argsort(-q.scores, kind="stable")
        pos_rank = np.where(q.pos[order])[0]
        ranks.append(pos_rank.max() + 1)
    ranks = np.sort(np.array(ranks))
    idx = min(len(ranks) - 1, math.ceil(need * n) - 1)
    return int(ranks[idx])


def topk_fnr_k(cal: list[Query], alpha: float) -> int:
    n = len(cal)
    ranks = []
    for q in cal:
        order = np.argsort(-q.scores, kind="stable")
        ranks.append(np.where(q.pos[order])[0] + 1)          # posições (1-based) de todos os positivos
    kmax = max(len(q.scores) for q in cal)
    for k in range(1, kmax + 1):
        risk = np.mean([(r > k).mean() for r in ranks])
        if (n * risk + 1) / (n + 1) <= alpha:
            return k
    return kmax


# ---------------------------------------------------------------- conjuntos e métricas
def evaluate_sets(test: list[Query], taus=None, k: int | None = None) -> list[dict]:
    rows = []
    for i, q in enumerate(test):
        if k is not None:
            order = np.argsort(-q.scores, kind="stable")
            inset = np.zeros(len(q.scores), bool)
            inset[order[:k]] = True
        else:
            tau = taus[i] if np.ndim(taus) else taus
            inset = q.scores >= tau
        rows.append({"query_key": q.key, "group": q.group, "pair": q.pair, "n_cand": len(q.scores),
                     "size": int(inset.sum()), "covered": bool(inset[q.pos].all()),
                     "fnr": float(1 - inset[q.pos].mean()), "n_pos": int(q.pos.sum())})
    return rows


def run_variant(variant: str, cal: list[Query], test: list[Query], alpha: float) -> list[dict]:
    r = np.array([q.r for q in cal])
    if variant == "scp":
        return evaluate_sets(test, scp_tau(r, alpha))
    if variant == "crc":
        return evaluate_sets(test, crc_tau(cal, alpha))
    if variant == "topk":
        return evaluate_sets(test, k=topk_k(cal, alpha))
    if variant == "topk_fnr":
        return evaluate_sets(test, k=topk_fnr_k(cal, alpha))
    if variant == "mondrian":
        pooled = scp_tau(r, alpha)
        min_n = math.ceil(1 / alpha) - 1
        taus = []
        for q in test:
            g = np.array([c.r for c in cal if c.group == q.group])
            taus.append(scp_tau(g, alpha) if len(g) >= min_n else pooled)
        return evaluate_sets(test, np.array(taus))
    if variant == "weighted":
        w_cal, w_test = domain_weights(cal, test)
        taus = np.array([weighted_tau(r, w_cal, wt, alpha) for wt in w_test])
        return evaluate_sets(test, taus)
    raise ValueError(variant)


def clopper_pearson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    from scipy.stats import beta
    a = (1 - conf) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return lo, hi
