"""Fase 5 — juiz LLM local sobre a evidência do testbed (GPU; modelos e revisões da Fase 3, 4 bits).

  python -m crossmap.evidence.judge --model granite8b [--limit 20]  -> results/evidence_preds/<model>.csv

Item = (instância, verificação do catálogo). O prompt traz o(s) controle(s) técnico(s), a verificação exigida (título
da regra SSG, licença BSD; ou descrição própria nas checagens HPC) e SÓ os artefatos daquela verificação.
Escore = log-odds de "1" (descumpre) contra "0" (cumpre) no próximo token, como nos baselines B4–B6.
"""
from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET

import yaml

from crossmap.config import ROOT

CFG = ROOT / "configs" / "evidence.yaml"
HPC_CHECKS = {
    "H01": "A chave do MUNGE (/etc/munge/munge.key) deve ser legível apenas pelo usuário munge (modo 0400 ou 0600).",
    "H02": "O Slurm deve autenticar com MUNGE (AuthType=auth/munge), nunca sem autenticação.",
    "H03": "O Slurm deve ocultar de outros usuários os dados de contas, jobs, uso e usuários (parâmetro PrivateData).",
    "H04": "O Slurm não deve permitir jobs do usuário root na partição (DisableRootJobs=YES).",
    "H05": "O arquivo /etc/slurm/slurm.conf não pode ser gravável por grupo ou outros usuários.",
}
HOST_DESC = {"lnx-u2204": "servidor Ubuntu 22.04", "lnx-u2004": "servidor Ubuntu 20.04",
             "hpc-ctl": "controlador de um cluster HPC Slurm (Ubuntu 22.04)",
             "hpc-n1": "nó de computação de um cluster HPC Slurm (Ubuntu 22.04)",
             "hpc-n2": "nó de computação de um cluster HPC Slurm (Ubuntu 22.04)"}


def ssg_titles(cat):
    ns = "{http://checklists.nist.gov/xccdf/1.2}"
    ds = ET.parse(ROOT / "testbed" / "ssg" / "ssg-ubuntu2204-ds.xml")
    want = {f["rule"] for f in cat["faults"] if f["rule"]}
    out = {}
    for r in ds.iter(f"{ns}Rule"):
        rid = r.get("id").replace("xccdf_org.ssgproject.content_rule_", "")
        if rid in want:
            out[rid] = r.find(f"{ns}title").text.strip()
    return out


def build_items(cfg, version="v1"):
    cat = yaml.safe_load((ROOT / cfg["catalog"]).read_text(encoding="utf-8"))
    by = {f["id"]: f for f in cat["faults"]}
    tj = ROOT / "testbed" / "ssg_rule_titles.json"      # gerado de ssg_titles() (o datastream tem 12 MB)
    titles = json.loads(tj.read_text(encoding="utf-8")) if tj.exists() else ssg_titles(cat)
    tmpl = (ROOT / (cfg["prompt"] if version == "v1" else cfg["exploratory"]["prompt"])).read_text(encoding="utf-8")
    dj = ROOT / "testbed" / "ssg_rule_descriptions.json"
    descs = json.loads(dj.read_text(encoding="utf-8")) if dj.exists() else {}
    items = []
    for line in open(ROOT / cfg["instances"], encoding="utf-8"):
        inst = json.loads(line)
        for fid in inst["pool"]:
            f = by[fid]
            ctrls = "; ".join(f"{n} {', '.join(v)}" for n, v in f["controls"].items())
            check = titles.get(f["rule"]) if f["rule"] else HPC_CHECKS[fid]
            arts = "\n".join(f"$ {a.split(':', 1)[1]}\n{inst['artifacts'][a].rstrip()}" for a in f["artifacts"])
            items.append({"item": f"{inst['instance']}|{fid}", "instance": inst["instance"], "fault": fid,
                          "prompt": tmpl.format(controls=ctrls, check=check, host_desc=HOST_DESC[inst["host"]],
                                                artifacts=arts,
                                                expected=descs.get(f["rule"], check) if f["rule"] else check)})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prompt-version", default="v1", choices=["v1", "v2"])
    a = ap.parse_args()
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    from crossmap.baselines.gpu import hf_llm_scorer, load_gpu_cfg
    g = load_gpu_cfg()
    m = next(x for x in g["llms"] if x["short"] == a.model)
    items = build_items(cfg, a.prompt_version)
    tag = a.model if a.prompt_version == "v1" else f"{a.model}__v2"
    if a.limit:
        items = items[: a.limit]
    score, sha, info = hf_llm_scorer(m["name"], m["revision"], g["quantization"], g["max_input_tokens"],
                                     g["batch_size"], m.get("attn_implementation", "sdpa"))
    probs = score([it["prompt"] for it in items])
    out = ROOT / "results" / ("smoke" if a.limit else "") / "evidence_preds"
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{tag}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "instance", "fault", "score", "prob", "option_mass"])
        for it, lo, p, ms in zip(items, score.last_logodds, probs, score.last_masses):
            w.writerow([it["item"], it["instance"], it["fault"], round(lo, 6), round(p, 6), round(ms, 4)])
    masses = info["_masses"]
    (out / f"{tag}.json").write_text(json.dumps({"model": m["name"], "revision": sha, "n_items": len(items),
                                                     "option_mass_mean": sum(masses) / len(masses),
                                                     "option_mass_min": min(masses)}, indent=2))


if __name__ == "__main__":
    main()
