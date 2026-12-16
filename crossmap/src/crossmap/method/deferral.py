"""M3 — encaminhamento ao auditor por custo esperado (C4).

Para cada consulta q (requisito × norma-alvo), o sistema decide sozinho ou encaminha ao auditor.
  - Decidir sozinho: aceitar o conjunto A(q) de candidatos mapeados. Custo realizado
        cost_auto(q) = c_FP · |A(q) \\ P(q)| + c_FN · |P(q) \\ A(q)|.
  - Encaminhar: custo c_rev (= 1, unidade); o auditor resolve sem erro (suposição declarada).
Custos em unidades de c_rev; grade de razões r_FN = c_FN/c_rev e r_FP = c_FP/c_rev.

M3 (sem ajuste): com probabilidades calibradas p_c (Platt na calibração do fold),
  A(q) = {c : p_c >= r_FP / (r_FP + r_FN)}               (decisão de Bayes por par)
  E(q) = sum_{c in A} (1 - p_c) r_FP + sum_{c not in A} p_c r_FN
  encaminha se E(q) > 1.
M3c: igual, mas A(q) ⊆ S_alpha(q) (conjunto conforme do M1) e candidatos fora de S entram em E com a taxa de
  positivos fora do conjunto observada na calibração.

Comparadores:
  human      revisão humana integral (custo 1 por consulta)
  threshold  limiar fixo 0,5, sem encaminhar
  maxconf    encaminha as consultas de menor confiança máxima; fração encaminhada escolhida na calibração
             (mínimo custo médio na calibração, por célula da grade)
  l2d        learning-to-defer pós-hoc: regressão logística na calibração prevê se cost_auto > 1 a partir de
             atributos da consulta (E, max p, soma de p, entropia, nº de candidatos); encaminha se prob > 0,5
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class QP:
    key: str
    group: str
    p: np.ndarray          # probabilidade calibrada por candidato
    pos: np.ndarray        # máscara dos positivos
    in_set: np.ndarray | None = None   # máscara do conjunto conforme (M3c)


def bayes_set(p: np.ndarray, r_fp: float, r_fn: float) -> np.ndarray:
    return p >= r_fp / (r_fp + r_fn)


def expected_cost(p: np.ndarray, accept: np.ndarray, r_fp: float, r_fn: float) -> float:
    return float(((1 - p[accept]) * r_fp).sum() + (p[~accept] * r_fn).sum())


def realized_cost(accept: np.ndarray, pos: np.ndarray, r_fp: float, r_fn: float) -> float:
    return float(r_fp * (accept & ~pos).sum() + r_fn * (pos & ~accept).sum())


def m3_decide(q: QP, r_fp: float, r_fn: float, use_set: bool = False, out_rate: float = 0.0):
    p = q.p
    if use_set and q.in_set is not None:
        p = np.where(q.in_set, q.p, out_rate)
        accept = bayes_set(p, r_fp, r_fn) & q.in_set
    else:
        accept = bayes_set(p, r_fp, r_fn)
    e = expected_cost(p, accept, r_fp, r_fn)
    return accept, e


def features(q: QP, r_fp: float, r_fn: float) -> np.ndarray:
    accept, e = m3_decide(q, r_fp, r_fn)
    p = np.clip(q.p, 1e-9, 1 - 1e-9)
    ent = float(-(p * np.log(p) + (1 - p) * np.log(1 - p)).sum())
    return np.array([e, p.max(), p.sum(), ent, np.log(len(p)), accept.sum()])


def policy_costs(policy: str, cal: list[QP], test: list[QP], r_fp: float, r_fn: float,
                 out_rate: float = 0.0) -> list[dict]:
    """Custo realizado por consulta de teste para uma política; deferred=True paga 1."""
    rows = []
    if policy == "human":
        return [{"key": q.key, "group": q.group, "deferred": True, "cost": 1.0, "conf": 0.0} for q in test]
    if policy == "threshold":
        for q in test:
            acc = q.p >= 0.5
            rows.append({"key": q.key, "group": q.group, "deferred": False,
                         "cost": realized_cost(acc, q.pos, r_fp, r_fn), "conf": float(q.p.max())})
        return rows
    if policy in ("m3", "m3c"):
        for q in test:
            acc, e = m3_decide(q, r_fp, r_fn, use_set=(policy == "m3c"), out_rate=out_rate)
            d = e > 1.0
            rows.append({"key": q.key, "group": q.group, "deferred": bool(d),
                         "cost": 1.0 if d else realized_cost(acc, q.pos, r_fp, r_fn), "conf": -e})
        return rows
    if policy == "maxconf":
        # fração de encaminhamento escolhida na calibração (grade 0..1 de 0,05 em 0,05)
        def run(qs, frac, thr=None):
            conf = np.array([q.p.max() for q in qs])
            if thr is None:
                thr = np.quantile(conf, frac) if frac > 0 else -np.inf
            out = []
            for q, c in zip(qs, conf):
                d = c < thr if frac < 1 else True
                acc, _ = m3_decide(q, r_fp, r_fn)
                out.append(1.0 if d else realized_cost(acc, q.pos, r_fp, r_fn))
            return np.mean(out), thr
        best = min(np.linspace(0, 1, 21), key=lambda f: run(cal, f)[0])
        _, thr = run(cal, best)
        for q in test:
            c = q.p.max()
            d = (best >= 1) or (c < thr)
            acc, _ = m3_decide(q, r_fp, r_fn)
            rows.append({"key": q.key, "group": q.group, "deferred": bool(d),
                         "cost": 1.0 if d else realized_cost(acc, q.pos, r_fp, r_fn), "conf": float(c)})
        return rows
    if policy == "l2d":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        X = np.vstack([features(q, r_fp, r_fn) for q in cal])
        y = np.array([realized_cost(m3_decide(q, r_fp, r_fn)[0], q.pos, r_fp, r_fn) > 1.0 for q in cal], int)
        Xt = np.vstack([features(q, r_fp, r_fn) for q in test])
        if y.min() == y.max():                       # calibração sem variação: decisão constante
            prob = np.full(len(test), float(y[0]))
        else:
            sc = StandardScaler().fit(X)
            prob = LogisticRegression(max_iter=1000).fit(sc.transform(X), y).predict_proba(sc.transform(Xt))[:, 1]
        for q, pr in zip(test, prob):
            acc, _ = m3_decide(q, r_fp, r_fn)
            d = pr > 0.5
            rows.append({"key": q.key, "group": q.group, "deferred": bool(d),
                         "cost": 1.0 if d else realized_cost(acc, q.pos, r_fp, r_fn), "conf": float(1 - pr)})
        return rows
    raise ValueError(policy)


def risk_coverage(conf: np.ndarray, auto_cost: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Ordena por confiança decrescente; cobertura k/n e risco = custo médio automático nas k mais confiantes.
    AURC = média do risco sobre as coberturas 1/n..1 (Geifman & El-Yaniv, 2017)."""
    order = np.argsort(-conf, kind="stable")
    c = auto_cost[order]
    k = np.arange(1, len(c) + 1)
    risk = np.cumsum(c) / k
    cov = k / len(c)
    return cov, risk, float(risk.mean())


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 0):
    """IC 95% da diferença média (a - b), reamostrando consultas pareadas."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ======================================================================================================
# Granularidade por PAR (emenda pré-teste, ver STATE.md): o auditor revisa pares candidatos, não a consulta
# inteira. Por par c de q: aceitar custa (1 - p) r_FP em esperança, rejeitar p r_FN, encaminhar 1 (c_rev por par).
# Custo da consulta = soma dos custos dos seus pares. Revisão humana integral = nº de candidatos.
# ======================================================================================================
def pair_decide(p: np.ndarray, r_fp: float, r_fn: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retorna (aceitar, encaminhar, custo esperado mínimo) por par, pela decisão de Bayes com opção de revisão."""
    c_acc, c_rej = (1 - p) * r_fp, p * r_fn
    best_auto = np.minimum(c_acc, c_rej)
    defer = best_auto > 1.0
    accept = (c_acc <= c_rej) & ~defer
    return accept, defer, np.minimum(best_auto, 1.0)


def pair_realized(accept, defer, pos, r_fp, r_fn) -> np.ndarray:
    c = np.zeros(len(pos))
    c[defer] = 1.0
    auto = ~defer
    c[auto & accept & ~pos] = r_fp
    c[auto & ~accept & pos] = r_fn
    return c


def _pair_feats(q: QP, r_fp, r_fn):
    p = np.clip(q.p, 1e-9, 1 - 1e-9)
    rank = np.argsort(np.argsort(-p, kind="stable"), kind="stable") / max(1, len(p) - 1)
    return np.column_stack([np.log(p / (1 - p)), rank, np.full(len(p), p.max()), np.full(len(p), p.sum())])


def pair_policy_costs(policy: str, cal: list[QP], test: list[QP], r_fp: float, r_fn: float,
                      out_rate: float = 0.0) -> list[dict]:
    rows = []

    def emit(q, accept, defer, conf):
        c = pair_realized(accept, defer, q.pos, r_fp, r_fn)
        rows.append({"key": q.key, "group": q.group, "n_cand": len(q.p), "deferred_pairs": int(defer.sum()),
                     "deferred": float(defer.mean()), "cost": float(c.sum()), "conf": conf,
                     "auto_cost": float(c[~defer].sum())})

    if policy == "human_p":
        for q in test:
            emit(q, np.zeros(len(q.p), bool), np.ones(len(q.p), bool), np.zeros(len(q.p)))
        return rows
    if policy == "threshold_p":
        for q in test:
            emit(q, q.p >= 0.5, np.zeros(len(q.p), bool), np.abs(q.p - 0.5))
        return rows
    if policy == "m3pk":
        # M3 com margem kappa: encaminha o par se o custo esperado de decidir sozinho > kappa (em vez de > 1),
        # kappa escolhido na calibração (corrige erro sistemático de calibração sob mudança de norma)
        grid = np.round(np.linspace(0.25, 2.0, 15), 4)

        def cal_cost(kappa):
            tot = 0.0
            for q in cal:
                c_acc, c_rej = (1 - q.p) * r_fp, q.p * r_fn
                dfr = np.minimum(c_acc, c_rej) > kappa
                tot += pair_realized((c_acc <= c_rej) & ~dfr, dfr, q.pos, r_fp, r_fn).sum()
            return tot
        kappa = min(grid, key=cal_cost)
        for q in test:
            c_acc, c_rej = (1 - q.p) * r_fp, q.p * r_fn
            dfr = np.minimum(c_acc, c_rej) > kappa
            emit(q, (c_acc <= c_rej) & ~dfr, dfr, -np.minimum(c_acc, c_rej))
            rows[-1]["kappa"] = float(kappa)
        return rows
    if policy in ("m3p", "m3pc"):
        for q in test:
            p = q.p
            if policy == "m3pc" and q.in_set is not None:
                p = np.where(q.in_set, q.p, out_rate)
            acc, dfr, ec = pair_decide(p, r_fp, r_fn)
            if policy == "m3pc" and q.in_set is not None:   # fora do conjunto conforme: rejeita sem revisar
                acc = acc & q.in_set
                dfr = dfr & q.in_set
            emit(q, acc, dfr, -ec)
        return rows
    if policy == "maxconf_p":
        def auto(qs):
            return [(q, *pair_decide(q.p, r_fp, r_fn)) for q in qs]

        conf_cal = np.concatenate([np.abs(q.p - 0.5) for q in cal])

        def run(frac):
            thr = np.quantile(conf_cal, frac) if frac > 0 else -np.inf
            tot = 0.0
            for q in cal:
                acc = q.p >= r_fp / (r_fp + r_fn)
                dfr = np.abs(q.p - 0.5) < thr
                tot += pair_realized(acc, dfr, q.pos, r_fp, r_fn).sum()
            return tot, thr
        best = min(np.linspace(0, 0.5, 26), key=lambda f: run(f)[0])
        thr = run(best)[1]
        for q in test:
            emit(q, q.p >= r_fp / (r_fp + r_fn), np.abs(q.p - 0.5) < thr, np.abs(q.p - 0.5))
        return rows
    if policy == "l2d_p":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        thr = r_fp / (r_fp + r_fn)
        X = np.vstack([_pair_feats(q, r_fp, r_fn) for q in cal])
        acc_cal = np.concatenate([q.p >= thr for q in cal])
        pos_cal = np.concatenate([q.pos for q in cal])
        wrong = (acc_cal & ~pos_cal) | (~acc_cal & pos_cal)
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(max_iter=1000).fit(sc.transform(X), wrong.astype(int)) if wrong.any() else None
        for q in test:
            acc = q.p >= thr
            pw = clf.predict_proba(sc.transform(_pair_feats(q, r_fp, r_fn)))[:, 1] if clf else np.zeros(len(q.p))
            cost_if_wrong = np.where(acc, r_fp, r_fn)
            dfr = pw * cost_if_wrong > 1.0
            emit(q, acc, dfr, -(pw * cost_if_wrong))
        return rows
    raise ValueError(policy)
