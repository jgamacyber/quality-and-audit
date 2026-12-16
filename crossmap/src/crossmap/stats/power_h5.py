"""Análise de poder por simulação para H5 (estudo com auditores, desenho crossover).

Modelo gerador (log do tempo por requisito):
  log t_ijk = mu + u_i + w_j + delta * tool_ik + e_ijk
  u_i ~ N(0, sd_participant), w_j ~ N(0, sd_item), e ~ N(0, sd_resid)
Cada participante faz `items_per_condition` itens em cada condição (manual e ferramenta),
com conjuntos de itens distintos por condição, contrabalançados.

Teste pré-registrado (versão simples, robusta e sem dependências): diferença das médias de
log-tempo por participante, teste de permutação por troca de sinal, bilateral, alfa = 0,05.
A análise principal da Fase 6 usa modelo de efeitos mistos; este teste é conservador em
relação a ele, então o n obtido aqui é um limite superior razoável.

Uso: python -m crossmap.stats.power_h5
Saída: results/phase1_power_h5.csv
"""
from __future__ import annotations

import csv
import itertools
import math

import numpy as np

from crossmap.config import load_config, resolve

PARAMS = {
    # Variâncias plausíveis para tempo de tarefa de especialistas (log-escala).
    # São suposições declaradas no pré-registro; o piloto da Fase 6 deve reestimá-las.
    "sd_participant": 0.35,
    "sd_item": 0.30,
    "sd_resid": 0.45,
    "items_per_condition": 20,
    "alpha": 0.05,
    "n_sims": 2000,
    "n_perm": 2000,
    "seed": 20261212,
}
N_GRID = [6, 8, 10, 12, 14, 16]
REDUCTIONS = [0.15, 0.20, 0.30]   # redução relativa do tempo com a ferramenta


def signflip_pvalue(d: np.ndarray, rng: np.random.Generator, n_perm: int) -> float:
    n = d.size
    obs = abs(d.mean())
    if 2 ** n <= n_perm:  # permutação exata quando é barata
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    null = np.abs((signs * d).mean(axis=1))
    return float((np.sum(null >= obs - 1e-12)) / null.size)


def simulate_power(n: int, reduction: float, p: dict, rng: np.random.Generator) -> float:
    delta = math.log(1.0 - reduction)
    m = p["items_per_condition"]
    hits = 0
    for _ in range(p["n_sims"]):
        u = rng.normal(0, p["sd_participant"], n)
        w = rng.normal(0, p["sd_item"], 2 * m)          # itens dos dois conjuntos
        # metade dos participantes faz o conjunto A com a ferramenta, a outra metade o B
        order = np.arange(n) % 2
        diffs = np.empty(n)
        for i in range(n):
            tool_items = w[:m] if order[i] == 0 else w[m:]
            man_items = w[m:] if order[i] == 0 else w[:m]
            t_tool = u[i] + tool_items + delta + rng.normal(0, p["sd_resid"], m)
            t_man = u[i] + man_items + rng.normal(0, p["sd_resid"], m)
            diffs[i] = t_tool.mean() - t_man.mean()
        if signflip_pvalue(diffs, rng, p["n_perm"]) < p["alpha"]:
            hits += 1
    return hits / p["n_sims"]


def main() -> int:
    cfg = load_config()
    rng = np.random.default_rng(PARAMS["seed"])
    rows = []
    for red in REDUCTIONS:
        for n in N_GRID:
            pw = simulate_power(n, red, PARAMS, rng)
            rows.append({"reduction": red, "n_participants": n, "power": round(pw, 3)})
            print(f"redução={red:.0%} n={n:2d} poder={pw:.3f}")
    out = resolve(cfg, "results") / "phase1_power_h5.csv"
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["reduction", "n_participants", "power"])
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
