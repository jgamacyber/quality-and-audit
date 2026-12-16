"""Kit e análise da avaliação por especialistas. O teste da análise usa respostas sintéticas numa pasta temporária;
nada é gravado em results/ nem em paper/."""
import json
import random
import subprocess
import sys
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "annotation" / "kit"


def test_kit_sizes_and_blinding():
    man = json.loads((KIT / "kit_manifest.json").read_text())
    assert man["items"] == {"T1": 240, "T2": 300, "T3": 150}
    wb = load_workbook(KIT / "A1.xlsx", read_only=True)
    header = [c.value for c in next(wb["T2"].iter_rows(max_row=1))]
    assert not any(h and ("gold" in str(h).lower() or "stratum" in str(h).lower()) for h in header)
    orders = [[r[0] for r in load_workbook(KIT / f"{e}.xlsx", read_only=True)["T1"].iter_rows(min_row=2, values_only=True)]
              for e in ("A1", "A2")]
    assert sorted(orders[0]) == sorted(orders[1]) and orders[0] != orders[1]


def test_analysis_pipeline_on_synthetic_answers(tmp_path):
    ch = {"T1": ["equal to", "not related to"], "T2": ["related", "not related"], "T3": ["non-compliant", "compliant"]}
    ret = tmp_path / "returned"
    ret.mkdir()
    for e in ("A1", "A2", "A3"):
        wb = load_workbook(KIT / f"{e}.xlsx")
        rng = random.Random(e)
        for t, opts in ch.items():
            sh = wb[t]
            for i in range(2, sh.max_row + 1):
                sh.cell(i, 4, rng.choice(opts))
        wb.save(ret / f"{e}.xlsx")
    r = subprocess.run([sys.executable, "-m", "crossmap.experts.analyze", "--returned", str(ret), "--outdir",
                        str(tmp_path / "out")], cwd=ROOT, env={"PYTHONPATH": str(ROOT / "src")}, capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "out" / "sections" / "experts_results.tex").exists()


def test_manuscript_has_no_expert_results_without_returned_sheets():
    if not (ROOT / "paper").exists():
        return
    if not (ROOT / "results" / "expert_eval.csv").exists():
        assert not (ROOT / "paper" / "expert_flag.tex").exists()
