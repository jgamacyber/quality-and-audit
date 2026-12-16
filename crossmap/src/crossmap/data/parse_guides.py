"""Extrai requisitos e referências cruzadas dos 6 guias HTML.

Uso: python -m crossmap.data.parse_guides
Saídas (data/interim/):
  requirements.csv   um requisito por linha (req_uid, guia, norma, etapa, ident, título, pergunta,
                     critério, evidência, xref_raw)
  xref_edges.csv     uma aresta por referência (origem -> destino), com tipo de resolução
  parse_report.json  contagens e segmentos não interpretados (deve ficar vazio)
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

from crossmap.config import load_config, resolve
from crossmap.data.xref import CODE_TO_NORM, parse_xref

DECK_RE = re.compile(r'<script id="deck-data" type="application/json">(.*?)</script>', re.S)
REQ_FIELDS = ["req_uid", "guide", "norm", "norm_code", "step_key", "step_title", "ident",
              "title", "question", "criteria", "evidence", "xref_raw", "lang"]
EDGE_FIELDS = ["src_uid", "src_norm", "src_ident", "dst_norm", "dst_ident", "raw_segment",
               "from_range", "resolution", "dst_uid"]


def load_deck(path: Path) -> dict:
    m = DECK_RE.search(path.read_text(encoding="utf-8"))
    if not m:
        raise ValueError(f"deck-data não encontrado em {path.name}")
    return json.loads(m.group(1))


def extract(guides_dir: Path) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    meta: dict = {"guides": {}}
    for f in sorted(guides_dir.glob("0*.html")):
        deck = load_deck(f)
        g = deck["id"]
        meta["guides"][g] = {"file": f.name, "title": deck["title"], "norms": {}}
        for n in deck["norms"]:
            norm = CODE_TO_NORM[n["code"]]
            count = 0
            for s in n["steps"]:
                for item in s["i"]:
                    ident, title, question, criteria, evidence, xref = item
                    rows.append({
                        "req_uid": f"{norm}::{ident}", "guide": g, "norm": norm,
                        "norm_code": n["code"], "step_key": s["k"], "step_title": s["t"],
                        "ident": ident, "title": title, "question": question,
                        "criteria": criteria, "evidence": evidence, "xref_raw": xref, "lang": "pt-BR",
                    })
                    count += 1
            meta["guides"][g]["norms"][norm] = count
    return rows, meta


def resolve_edges(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    by_norm: dict[str, set[str]] = {}
    for r in rows:
        by_norm.setdefault(r["norm"], set()).add(r["ident"])
    edges, unparsed = [], []
    for r in rows:
        refs, bad = parse_xref(r["xref_raw"])
        unparsed.extend({"req_uid": r["req_uid"], "segment": b} for b in bad)
        for x in refs:
            ids = by_norm.get(x.norm, set())
            if x.ident == "*":
                res, dst = "norm_level", ""      # referência à norma inteira
            elif x.ident in ids:
                res, dst = "exact", f"{x.norm}::{x.ident}"
            elif any(i.startswith(x.ident + ".") or i.startswith(x.ident + "(") for i in ids):
                res, dst = "parent", ""          # aponta para seção-mãe de itens do corpus
            elif x.norm in by_norm:
                res, dst = "absent", ""          # norma no corpus, item fora da amostra
            else:
                res, dst = "external", ""        # norma fora do corpus
            edges.append({
                "src_uid": r["req_uid"], "src_norm": r["norm"], "src_ident": r["ident"],
                "dst_norm": x.norm, "dst_ident": x.ident, "raw_segment": x.raw,
                "from_range": int(x.from_range), "resolution": res, "dst_uid": dst,
            })
    return edges, unparsed


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    cfg = load_config()
    guides_dir = resolve(cfg, "raw") / "quality-and-audit" / cfg["source"]["commit"]
    rows, meta = extract(guides_dir)
    edges, unparsed = resolve_edges(rows)
    out = resolve(cfg, "interim")
    write_csv(out / "requirements.csv", rows, REQ_FIELDS)
    write_csv(out / "xref_edges.csv", edges, EDGE_FIELDS)
    report = {
        "source_commit": cfg["source"]["commit"],
        "n_requirements": len(rows),
        "expected_requirements": cfg["source"]["expected_requirements"],
        "n_norms": len({r["norm"] for r in rows}),
        "duplicate_uids": [u for u, c in Counter(r["req_uid"] for r in rows).items() if c > 1],
        "n_edges": len(edges),
        "edges_by_resolution": dict(Counter(e["resolution"] for e in edges)),
        "unparsed_segments": unparsed,
        "guides": meta["guides"],
    }
    (out / "parse_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "guides"}, ensure_ascii=False, indent=2))
    return 0 if len(rows) == cfg["source"]["expected_requirements"] and not unparsed else 1


if __name__ == "__main__":
    raise SystemExit(main())
