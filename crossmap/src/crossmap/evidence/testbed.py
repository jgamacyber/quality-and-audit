"""Fase 5 — testbed: instancia hosts endurecidos, injeta falhas sorteadas por prevalência, roda o OpenSCAP DENTRO do
container e coleta os artefatos de evidência. Tudo local, sem rede (containers com --network none).

  python -m crossmap.evidence.testbed            -> data/evidence/instances.jsonl, results/evidence_gold.csv
  python -m crossmap.evidence.testbed --limit 2  -> amostra (smoke) em data/evidence/smoke/
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from crossmap.config import ROOT

CAT = ROOT / "testbed" / "fault_catalog.yaml"
NS = {"x": "http://checklists.nist.gov/xccdf/1.2"}
RULE_PREFIX = "xccdf_org.ssgproject.content_rule_"


def sh(args, inp=None, timeout=600):
    return subprocess.run(args, input=inp, capture_output=True, text=True, timeout=timeout)


def seed_for(host, prev, rep, base):
    h = hashlib.sha256(f"{base}|{host}|{prev}|{rep}".encode()).hexdigest()
    return int(h[:8], 16)


def sample_faults(cat, host, prev, rep):
    hcfg = cat["hosts"][host]
    pool = [f for f in cat["faults"] if f["scope"] == "all" or (f["scope"] == "hpc" and hcfg["hpc"])]
    s = seed_for(host, prev, rep, cat["design"]["base_seed"])
    rng = np.random.default_rng(s)
    k = int(round(prev * len(pool)))
    chosen = sorted(rng.choice(len(pool), size=k, replace=False).tolist())
    return pool, [pool[i]["id"] for i in chosen], s


def oscap_results(xml_text):
    out = {}
    root = ET.fromstring(xml_text)
    for rr in root.iter("{http://checklists.nist.gov/xccdf/1.2}rule-result"):
        out[rr.get("idref").replace(RULE_PREFIX, "")] = rr.find("x:result", NS).text
    return out


def collect(cname, specs):
    arts = {}
    for spec in specs:
        kind, what = spec.split(":", 1)
        cmd = f"cat {what}" if kind == "file" else what
        r = sh(["docker", "exec", cname, "bash", "-c", cmd])
        arts[spec] = (r.stdout + r.stderr)[-6000:]
    return arts


def run_instance(cat, host, prev, rep):
    pool, chosen, seed = sample_faults(cat, host, prev, rep)
    cname = f"tb-{host}-{int(prev*100)}-{rep}"
    sh(["docker", "rm", "-f", cname])
    r = sh(["docker", "run", "-d", "--name", cname, "--hostname", host, "--network", "none",
            cat["hosts"][host]["image"]])
    assert r.returncode == 0, r.stderr
    try:
        inj = {}
        order = sorted(pool, key=lambda f: (f["family"] != "accounts", f["id"]))   # contas primeiro (v2)
        for f in order:
            if f["id"] in chosen:
                rr = sh(["docker", "exec", cname, "bash", "-c", f["inject"]])
                inj[f["id"]] = rr.returncode
        sc = sh(["docker", "exec", cname, "bash", "-c",
                 f"oscap xccdf eval --profile {cat['profile']} --results /tmp/r.xml /opt/ssg/ds.xml "
                 ">/dev/null 2>&1; cat /tmp/r.xml"], timeout=900)
        res = oscap_results(sc.stdout)
        specs = sorted({a for f in pool for a in f["artifacts"]})
        arts = collect(cname, specs)
    finally:
        sh(["docker", "rm", "-f", cname])
    return {"instance": cname, "host": host, "prevalence": prev, "replicate": rep, "seed": seed,
            "pool": [f["id"] for f in pool], "injected": chosen, "inject_rc": inj,
            "oscap": {f["rule"]: res.get(f["rule"]) for f in pool if f["rule"]}, "artifacts": arts}


def gold_rows(cat, inst):
    by = {f["id"]: f for f in cat["faults"]}
    rows = []
    side = {}
    for g in inst["injected"]:
        for v in by[g].get("also_violates", []):
            side.setdefault(v, []).append(g)
    for fid in inst["pool"]:
        f = by[fid]
        inj = fid in inst["injected"] or fid in side
        o = inst["oscap"].get(f["rule"]) if f["rule"] else None
        rows.append({"instance": inst["instance"], "host": inst["host"], "prevalence": inst["prevalence"],
                     "replicate": inst["replicate"], "fault": fid, "rule": f["rule"] or "", "family": f["family"],
                     "noncompliant_gold": int(inj), "via": ";".join(side.get(fid, [])), "inject_ok": int(inst["inject_rc"].get(fid, 0) == 0) if fid in inst["injected"] else "",
                     "oscap": o or "", "oscap_noncompliant": "" if o in (None, "notapplicable") else int(o == "fail"),
                     "agree": "" if o in (None, "notapplicable") else int((o == "fail") == inj)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cat = yaml.safe_load(CAT.read_text(encoding="utf-8"))
    out = ROOT / "data" / "evidence" / ("smoke" if a.limit else "")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(h, p, r) for h in cat["hosts"] for p in cat["design"]["prevalences"]
            for r in range(cat["design"]["replicates"])]
    if a.limit:
        jobs = jobs[: a.limit]
    insts, rows = [], []
    with (out / "instances.jsonl").open("w", encoding="utf-8") as fh:
        for i, (h, p, r) in enumerate(jobs):
            inst = run_instance(cat, h, p, r)
            fh.write(json.dumps(inst, ensure_ascii=False) + "\n")
            insts.append(inst)
            rows += gold_rows(cat, inst)
            print(f"[{i+1}/{len(jobs)}] {inst['instance']}: {len(inst['injected'])} falhas", flush=True)
    res = (ROOT / "results" / "smoke") if a.limit else (ROOT / "results")
    res.mkdir(parents=True, exist_ok=True)
    with (res / "evidence_gold.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ev = [r for r in rows if r["agree"] != ""]
    print(json.dumps({"instances": len(insts), "pairs": len(rows), "pairs_with_scap": len(ev),
                      "agreement": sum(r["agree"] for r in ev) / max(1, len(ev))}, indent=2))


if __name__ == "__main__":
    main()
