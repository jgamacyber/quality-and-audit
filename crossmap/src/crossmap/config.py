"""Carregamento de configuração e controle de seeds."""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = "configs/base.yaml", overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Lê o YAML base e aplica overrides rasos (chave de primeiro nível)."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with p.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if overrides:
        cfg.update(overrides)
    return cfg


def resolve(cfg: dict[str, Any], key: str) -> Path:
    """Caminho absoluto de uma entrada em cfg['paths']."""
    return ROOT / cfg["paths"][key]


def set_seed(seed: int) -> None:
    """Fixa todas as fontes de aleatoriedade usadas no projeto."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # torch só existe a partir da Fase 3
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass
