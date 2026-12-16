"""Testes de integridade do corpus. Rodam após `make data`; são pulados se os dados não existirem."""
import csv
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"

EXPECTED_PER_NORM = {
    "ISO27090": 35, "ISO42001": 51, "AIRMF": 40, "ISO27001": 57, "CSF2": 49,
    "ISO27701": 51, "PF": 34, "SP80053": 44, "CIS81": 38, "ISO27005": 25,
    "ISO31000": 27, "COSO": 20, "SP800223": 19, "SP800234": 43,
}

pytestmark = pytest.mark.skipif(not (INTERIM / "requirements.csv").exists(),
                                reason="rode `make data` primeiro")


def load(name):
    with (INTERIM / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_total_and_per_norm_counts():
    reqs = load("requirements.csv")
    assert len(reqs) == 533
    counts = {}
    for r in reqs:
        counts[r["norm"]] = counts.get(r["norm"], 0) + 1
    assert counts == EXPECTED_PER_NORM


def test_unique_ids_and_no_empty_text():
    reqs = load("requirements.csv")
    assert len({r["req_uid"] for r in reqs}) == len(reqs)
    for r in reqs:
        assert r["question"].strip() and r["criteria"].strip() and r["xref_raw"].strip()


def test_every_xref_segment_parsed():
    report = json.loads((INTERIM / "parse_report.json").read_text(encoding="utf-8"))
    assert report["unparsed_segments"] == []
    assert report["duplicate_uids"] == []


def test_exact_edges_point_to_existing_requirements():
    ids = {r["req_uid"] for r in load("requirements.csv")}
    for e in load("xref_edges.csv"):
        if e["resolution"] == "exact":
            assert e["dst_uid"] in ids
