"""Estilo do manuscrito (pedidos do autor, 13/12/2026): sem travessão (em dash) e sem traço curto (en dash);
usar hífen simples, inclusive em intervalos ("46-95%", "pp. 387-402")."""
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"


def test_no_long_dashes_in_sources():
    import pytest
    if not PAPER.exists():
        pytest.skip("manuscrito não incluído neste pacote")
    files = [PAPER / "main.tex", *sorted((PAPER / "sections").glob("*.tex")), *sorted((PAPER / "tables").glob("*.tex")),
             PAPER.parent / "refs" / "references.bib"]
    bad = [f"{f.name}:{i}" for f in files for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1)
           if "--" in line or "\u2013" in line or "\u2014" in line]
    assert not bad, bad
