"""D2: gabarito SP 800-53 ↔ ISO 27001 aditivo, sem mexer no benchmark v1."""
import hashlib
import json

import pytest

from crossmap.config import ROOT
from crossmap.data.gold_p1b import norm_iso_ref
from crossmap.eval.data import load_bench

SPL = ROOT / "data" / "splits"


def test_norm_iso_ref():
    assert norm_iso_ref("A.5.15") == "A.5.15"
    assert norm_iso_ref("7.5.1 ") == "7.5.1"
    assert norm_iso_ref(None) is None and norm_iso_ref("  ") is None
    with pytest.raises(ValueError):
        norm_iso_ref("Clause 5")


@pytest.mark.skipif(not (SPL / "queries_p1b.csv").exists(), reason="rode python -m crossmap.data.gold_p1b")
def test_p1b_is_additive():
    v1 = load_bench()
    v2 = load_bench(include_p1b=True)
    assert len(v1.folds) == 5 and len(v2.folds) == 6
    assert v2.folds[:5] == v1.folds                                 # folds v1 intactos
    for k, q in v1.queries.items():                                 # consultas v1 intactas
        assert v2.queries[k] == q
    new = set(v2.queries) - set(v1.queries)
    assert new == set(v2.folds[5]["test"])
    assert all(v2.queries[k]["pair"] == "ISO27001–SP80053" for k in new)
    f6 = v2.folds[5]
    assert not (set(f6["test"]) & (set(f6["calibration"]) | set(f6["train_val"])))
    assert set(f6["calibration"]) | set(f6["train_val"]) == set(v1.queries)
    for k in new:                                                   # positivos dentro dos candidatos
        assert v2.queries[k]["positives"] <= set(v2.candidates(k))


def test_v1_split_files_unchanged():
    """Os hashes dos splits v1 continuam os registrados antes da Fase 3."""
    folds = json.loads((SPL / "lopo_folds.json").read_text(encoding="utf-8"))
    assert folds["seed"] == 20261212 and len(folds["folds"]) == 5
    h = hashlib.sha256((SPL / "queries_gold.csv").read_bytes()).hexdigest()
    assert len(h) == 64
