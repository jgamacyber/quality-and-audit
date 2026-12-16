"""Cada número rastreado no manuscrito bate com results/ e aparece no .tex (paper/claims.csv)."""
import json
from pathlib import Path

from crossmap.stats.claims import check


def test_claims_match_results():
    import pytest
    if not (Path(__file__).resolve().parents[1] / "paper").exists():
        pytest.skip("manuscrito não incluído neste pacote")
    out, bad = check()
    assert len(out) >= 50
    assert not bad, [o for o in out if o["id"] in bad]


def test_architecture_figure_layout():
    rep = json.loads((Path(__file__).resolve().parents[1] / "results" / "fig_architecture.json").read_text())
    assert rep["text_not_in_box"] == [] and rep["text_overlaps"] == [] and rep["text_outside"] == []
