import numpy as np
import yaml

from crossmap.config import ROOT
from crossmap.evidence import evaluate as E
from crossmap.evidence import testbed as T


def test_metrics_basic():
    y = [1, 0, 1, 0, 1, 0]
    assert E.mcc(y, y) == 1.0 and E.f1(y, y) == 1.0 and E.bacc(y, y) == 1.0
    assert E.mcc(y, [1 - v for v in y]) == -1.0
    assert E.mcc(y, [0] * 6) == 0.0


def test_sampling_deterministic_and_prevalence():
    cat = yaml.safe_load((ROOT / "testbed" / "fault_catalog.yaml").read_text(encoding="utf-8"))
    for host in cat["hosts"]:
        for prev in cat["design"]["prevalences"]:
            pool, a, s1 = T.sample_faults(cat, host, prev, 1)
            _, b, s2 = T.sample_faults(cat, host, prev, 1)
            assert a == b and s1 == s2
            assert len(a) == int(round(prev * len(pool)))
            assert all((f["scope"] == "all") or cat["hosts"][host]["hpc"] for f in pool)


def test_side_effect_gold():
    cat = yaml.safe_load((ROOT / "testbed" / "fault_catalog.yaml").read_text(encoding="utf-8"))
    inst = {"instance": "x", "host": "lnx-u2204", "prevalence": 0.1, "replicate": 0,
            "pool": ["F03", "F18"], "injected": ["F03"], "inject_rc": {"F03": 0}, "oscap": {}}
    rows = {r["fault"]: r for r in T.gold_rows(cat, inst)}
    assert rows["F18"]["noncompliant_gold"] == 1 and rows["F18"]["via"] == "F03"


def test_boot_ci_instances():
    rows = [{"instance": f"i{i // 3}", "y": i % 2, "p": i % 2} for i in range(30)]
    lo, hi = E.boot_ci(rows, lambda s: E.mcc([r["y"] for r in s], [r["p"] for r in s]), n=200)
    assert lo == hi == 1.0
    assert np.isfinite(lo)
