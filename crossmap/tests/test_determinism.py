"""Garante que o inventário não depende da ordem de hash do Python (bug encontrado na Fase 0)."""
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase0_inventory.json"

pytestmark = pytest.mark.skipif(not (ROOT / "data" / "interim" / "xref_edges.csv").exists(),
                                reason="rode `make data` primeiro")


def run_with_hashseed(seed: str) -> str:
    env = {**os.environ, "PYTHONHASHSEED": seed}
    subprocess.run([sys.executable, "-m", "crossmap.data.graph_stats"], cwd=ROOT, env=env,
                   check=True, capture_output=True)
    return hashlib.sha256(OUT.read_bytes()).hexdigest()


def test_inventory_independent_of_hash_seed():
    assert len({run_with_hashseed(s) for s in ("1", "2", "999")}) == 1
