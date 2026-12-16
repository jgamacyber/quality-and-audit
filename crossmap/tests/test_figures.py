"""Conferência das figuras por código (figures/STYLE.md), sem abrir as imagens."""
import json
import re
import subprocess

import pytest

from crossmap.config import ROOT

FIGS = sorted(p for p in (ROOT / "figures").glob("*.pdf") if p.stem != "graphical_abstract")   # GA tem tamanho próprio (130 x 50 mm)
WIDTHS = {390 * 25.4 / 72.27, (390 - 12) / 2 * 25.4 / 72.27}   # coluna única EAAI: texto 137,1 mm; meia largura 66,4 mm
PT_WORDS = re.compile(r"\b(cobertura|custo|consulta|normas?|itens|regra|sem|com|controle)\b", re.I)


def _run(args):
    return subprocess.run(args, capture_output=True, text=True).stdout


@pytest.mark.skipif(not FIGS, reason="rode make figures")
@pytest.mark.parametrize("pdf", FIGS, ids=lambda p: p.name)
def test_size_fonts_language(pdf):
    info = _run(["pdfinfo", str(pdf)])
    w_pt, h_pt = map(float, re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", info).groups())
    w_mm, h_mm = w_pt * 25.4 / 72, h_pt * 25.4 / 72
    assert any(abs(w_mm - w) < 1.0 for w in WIDTHS), f"{pdf.name}: largura {w_mm:.1f} mm"
    assert h_mm <= 240
    fonts = _run(["pdffonts", str(pdf)]).splitlines()[2:]
    assert fonts and all(" yes " in f for f in fonts), f"{pdf.name}: fonte não embutida"
    txt = _run(["pdftotext", str(pdf), "-"])
    assert not PT_WORDS.search(txt), f"{pdf.name}: texto em português"
    assert not re.search(r"\d,\d", txt), f"{pdf.name}: vírgula decimal"


def test_manifest_matches_results():
    man = json.loads((ROOT / "results" / "figures_manifest.json").read_text())
    import csv
    h1 = {float(r["alpha"]): float(r["coverage"]) for r in csv.DictReader(open(ROOT / "results" / "h1.csv"))}
    assert set(h1) == {0.05, 0.1, 0.2}
    ab = {r["variant"]: float(r["cost"]) for r in csv.DictReader(open(ROOT / "results" / "ablation.csv"))
          if r["source"] == "granite_grafo"}
    assert all(abs(man["fig_ablation"]["data"][k] - v) < 1e-3 for k, v in ab.items())
    ev = {(r["llm"], r["subset"], r["method"]): float(r["MCC"]) for r in csv.DictReader(open(ROOT / "results" / "evidence.csv"))}
    assert abs(man["fig_evidence_mcc"]["data"]["oscap"] - ev[("granite8b", "com_scap", "oscap")]) < 1e-3


def test_no_text_collisions():
    man = json.loads((ROOT / "results" / "figures_manifest.json").read_text())
    assert all(not v["text_overlaps"] for v in man.values()), {k: v["text_overlaps"] for k, v in man.items()}


def test_graphical_abstract_report():
    import json
    import pathlib
    rep = json.loads((pathlib.Path(__file__).resolve().parents[1] / "results" / "graphical_abstract.json").read_text())
    assert rep["text_overlaps"] == [] and rep["text_outside"] == []
    assert rep["png_px"][0] >= 1328 and rep["png_px"][1] >= 531   # mínimo usual da Elsevier (largura x altura)


def test_no_legend_or_text_over_data():
    import pathlib
    m = json.loads((pathlib.Path(__file__).resolve().parents[1] / "results" / "figures_manifest.json").read_text())
    bad = {k: v.get("legend_or_text_over_data") for k, v in m.items() if v.get("legend_or_text_over_data") != []}
    assert not bad, bad
