"""Normalização de IDs (unitários) e integridade do gabarito/splits (após `make data`)."""
import csv
import json
from pathlib import Path

import pytest

from crossmap.data.gold import norm_42001, norm_80053, norm_airmf, norm_iso27001

ROOT = Path(__file__).resolve().parents[1]


def test_norm_80053():
    assert norm_80053("PM-09") == "PM-9"
    assert norm_80053("AC-02(01)") == "AC-2(1)"
    assert norm_80053("ac-2.1") == "AC-2(1)"
    assert norm_80053("IA-2 (2)") == "IA-2(2)"
    with pytest.raises(ValueError):
        norm_80053("PT")


def test_norm_iso27001():
    assert norm_iso27001("2022: Mandatory Clause: 4.2(a)") == ("4.2", "a")
    assert norm_iso27001("2022: Annex A Controls: 5.20") == ("A.5.20", "")
    assert norm_iso27001("2022: Control  8.6") == ("A.8.6", "")
    with pytest.raises(ValueError):
        norm_iso27001("2022: Annex A Controls:")


def test_norm_42001_and_airmf():
    assert norm_42001("B.6.2.6") == "A.6.2.6"
    assert norm_42001("7..2") == "7.2"
    assert norm_42001("6.1.2") == "6.1.2"
    assert norm_airmf("Govern 1.1") == "GOVERN 1.1"


DATA = ROOT / "data" / "interim" / "gold_edges_raw.csv"
needs_data = pytest.mark.skipif(not DATA.exists(), reason="rode `make data` primeiro")


def rows(p):
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@needs_data
def test_gold_counts_by_source():
    q = json.loads((ROOT / "data/interim/gold_quality.json").read_text(encoding="utf-8"))
    assert q["edges_by_source"] == {
        "airmf_to_42001_fdis": 277, "csf11_to_80053": 495, "csf2_refs": 1458,
        "csf_transition": 154, "olir_csf11_csf2": 185, "pf_to_80053": 467,
    }
    assert len(q["airmf_42001_anomalies"]) == 4


@needs_data
def test_gold_pairs_inside_corpus():
    ids = {r["req_uid"] for r in rows(ROOT / "data/interim/requirements.csv")}
    gp = rows(ROOT / "data/processed/gold_pairs.csv")
    strict = [g for g in gp if g["mode"] == "strict"]
    assert len(strict) == 350
    assert all(g["uid_a"] in ids and g["uid_b"] in ids and g["norm_a"] != g["norm_b"] for g in gp)


@needs_data
def test_splits_are_disjoint_and_complete():
    lopo = json.loads((ROOT / "data/splits/lopo_folds.json").read_text(encoding="utf-8"))["folds"]
    all_q = {f'{r["query_uid"]}|{r["target_norm"]}' for r in rows(ROOT / "data/splits/queries_gold.csv")}
    assert len(all_q) == 303 and len(lopo) == 5
    for f in lopo:
        t, c, tv = set(f["test"]), set(f["calibration"]), set(f["train_val"])
        assert not (t & c) and not (t & tv) and not (c & tv)
        assert t | c | tv == all_q
    assert set().union(*(set(f["test"]) for f in lopo)) == all_q   # cada consulta é teste exatamente uma vez


@needs_data
def test_annotation_files_consistent():
    blind = rows(ROOT / "annotation/candidates_zeroshot_blind.csv")
    key = rows(ROOT / "annotation/candidates_zeroshot_key.csv")
    assert len(blind) == len(key) == 1478
    assert {b["pair_id"] for b in blind} == {k["pair_id"] for k in key}
    assert "why_sampled" not in blind[0]


@needs_data
def test_official_texts_cover_nist_items():
    t = rows(ROOT / "data/processed/official_texts.csv")
    by = {}
    for r in t:
        by[r["norm"]] = by.get(r["norm"], 0) + 1
        assert len(r["text_en"]) > 15
    assert by == {"AIRMF": 40, "CSF2": 49, "PF": 34, "SP80053": 44, "SP800234": 43}
    assert not any(r["norm"] in ("CIS81", "ISO27001", "ISO42001") for r in t)   # restrição de licença
