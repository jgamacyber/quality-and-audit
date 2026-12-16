"""Métricas de ranking e de calibração (numpy puro, sem dependências extras).

Convenções:
- Uma consulta tem candidatos com escore; `relevant` é o conjunto de candidatos positivos.
- Empates de escore são desfeitos por uma permutação aleatória dada (seed), nunca pela ordem
  alfabética, para não favorecer sistematicamente nenhum método.
- AP@k usa o denominador min(|relevantes|, k) (convenção de MAP@k em recuperação de informação).
"""
from __future__ import annotations

import math

import numpy as np


def rank_candidates(cands: list[str], scores: np.ndarray, rng: np.random.Generator) -> list[str]:
    tiebreak = rng.random(len(cands))
    order = np.lexsort((tiebreak, -np.asarray(scores, dtype=float)))
    return [cands[i] for i in order]


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return sum(1 for c in ranked[:k] if c in relevant) / k


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return sum(1 for c in ranked[:k] if c in relevant) / len(relevant) if relevant else 0.0


def average_precision_at_k(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for i, c in enumerate(ranked[:k], start=1):
        if c in relevant:
            hits += 1
            total += hits / i
    return total / min(len(relevant), k)


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, c in enumerate(ranked[:k], start=1) if c in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal > 0 else 0.0


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for i, c in enumerate(ranked, start=1):
        if c in relevant:
            return 1.0 / i
    return 0.0


def ranking_metrics(ranked: list[str], relevant: set[str]) -> dict[str, float]:
    return {
        "P@1": precision_at_k(ranked, relevant, 1),
        "P@5": precision_at_k(ranked, relevant, 5),
        "R@5": recall_at_k(ranked, relevant, 5),
        "R@10": recall_at_k(ranked, relevant, 10),
        "R@20": recall_at_k(ranked, relevant, 20),
        "MAP@10": average_precision_at_k(ranked, relevant, 10),
        "nDCG@10": ndcg_at_k(ranked, relevant, 10),
        "MRR": reciprocal_rank(ranked, relevant),
    }


# ---------------- calibração ----------------
def fit_platt(scores: np.ndarray, labels: np.ndarray, iters: int = 100, l2: float = 1e-3) -> tuple[float, float]:
    """Regressão logística 1-D (Newton) com alvos suavizados de Platt; retorna (a, b) de sigmoid(a*s+b)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    n_pos, n_neg = y.sum(), len(y) - y.sum()
    t = np.where(y > 0, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))
    mu, sd = s.mean(), s.std() or 1.0
    z = (s - mu) / sd
    a, b = 0.0, 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a * z + b)))
        w = p * (1 - p) + 1e-12
        g = np.array([np.sum((p - t) * z) + l2 * a, np.sum(p - t)])
        h = np.array([[np.sum(w * z * z) + l2, np.sum(w * z)], [np.sum(w * z), np.sum(w)]])
        step = np.linalg.solve(h, g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-9:
            break
    return a / sd, b - a * mu / sd


def apply_platt(scores: np.ndarray, ab: tuple[float, float]) -> np.ndarray:
    a, b = ab
    return 1 / (1 + np.exp(-(a * np.asarray(scores, dtype=float) + b)))


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean((np.asarray(probs) - np.asarray(labels)) ** 2))


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error com faixas de largura igual."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)
