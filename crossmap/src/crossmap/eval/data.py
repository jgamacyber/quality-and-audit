"""Acesso uniforme ao benchmark: requisitos, consultas, candidatos, folds."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass, field

from crossmap.config import ROOT, load_config, resolve


@dataclass
class Bench:
    reqs: dict[str, dict]
    cands_by_norm: dict[str, list[str]]
    queries: dict[str, dict]                 # chave "uid|target" -> {query_uid, target_norm, positives(set), pair}
    folds: list[dict]
    zeroshot: list[dict] = field(default_factory=list)
    official_en: dict[str, str] = field(default_factory=dict)
    extra: dict[str, dict] = field(default_factory=dict)   # consultas fora do benchmark (split temporal, D9)

    def candidates(self, qkey: str) -> list[str]:
        q = self.queries.get(qkey) or self.extra.get(qkey)
        return self.cands_by_norm[q["target_norm"] if q else qkey.split("|")[1]]


def _rows(path):
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def doc_text(r: dict) -> str:
    """Texto padrão de um requisito do corpus (pt-BR): título, pergunta de auditoria e critério."""
    return f'{r["title"]}. {r["question"]} {r["criteria"]}'


def add_temporal(bench: "Bench") -> list[str]:
    """Acrescenta o CSF 1.1 (texto oficial em inglês) como pseudo-requisitos e as consultas do split temporal em
    bench.extra, fora de bench.queries, para que nada do gabarito temporal entre em exemplos few-shot ou calibração."""
    cfg = load_config()
    processed, splits = resolve(cfg, "processed"), resolve(cfg, "splits")
    for r in _rows(processed / "csf11_texts.csv"):
        uid = f'CSF11::{r["ident"]}'
        bench.reqs[uid] = {"req_uid": uid, "norm": "CSF11", "norm_code": "NIST CSF 1.1", "ident": r["ident"],
                           "title": r["ident"], "question": r["text_en"], "criteria": "", "lang": "en"}
        bench.official_en[uid] = r["text_en"]
    keys = []
    for r in _rows(splits / "queries_temporal.csv"):
        k = f'{r["query_uid"]}|{r["target_norm"]}'
        bench.extra[k] = {"query_uid": r["query_uid"], "target_norm": r["target_norm"],
                          "positives": set(r["positives"].split(";")), "pair": r["norm_pair"],
                          "relations": r["relations"].split(";")}
        keys.append(k)
    return sorted(keys)


def load_bench(include_p1b: bool = False) -> Bench:
    """include_p1b=True acrescenta o par ISO27001–SP80053 (desvio D2) como 6º fold; o padrão mantém o benchmark v1."""
    cfg = load_config()
    interim, processed, splits = (resolve(cfg, k) for k in ("interim", "processed", "splits"))
    reqs = {r["req_uid"]: r for r in _rows(interim / "requirements.csv")}
    by_norm = defaultdict(list)
    for uid, r in reqs.items():
        by_norm[r["norm"]].append(uid)
    for n in by_norm:
        by_norm[n].sort()
    queries = {}
    for r in _rows(splits / "queries_gold.csv"):
        k = f'{r["query_uid"]}|{r["target_norm"]}'
        queries[k] = {"query_uid": r["query_uid"], "target_norm": r["target_norm"],
                      "positives": set(r["positives"].split(";")), "pair": r["norm_pair"]}
    folds = json.loads((splits / "lopo_folds.json").read_text(encoding="utf-8"))["folds"]
    if include_p1b:
        for r in _rows(splits / "queries_p1b.csv"):
            k = f'{r["query_uid"]}|{r["target_norm"]}'
            queries[k] = {"query_uid": r["query_uid"], "target_norm": r["target_norm"],
                          "positives": set(r["positives"].split(";")), "pair": r["norm_pair"]}
        folds = folds + json.loads((splits / "lopo_folds_p1b.json").read_text(encoding="utf-8"))["folds"]
    zs = _rows(splits / "zeroshot_queries.csv")
    en = {f'{r["norm"]}::{r["ident"]}': r["text_en"] for r in _rows(processed / "official_texts.csv")}
    return Bench(reqs, dict(by_norm), queries, folds, zs, en)


def preds_dir():
    return ROOT / "results" / "preds"
