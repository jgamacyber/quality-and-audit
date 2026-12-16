"""Textos oficiais em inglês dos itens NIST presentes no corpus (benchmark bilíngue pt-BR/en).

Uso: python -m crossmap.data.official_texts
Saída: data/processed/official_texts.csv (norm, ident, text_en, source)
Só fontes redistribuíveis: SP 800-53 (OSCAL), CSF 2.0, Privacy Framework 1.0, AI RMF 1.0 (do crosswalk).
CIS (CC BY-NC-ND) e ISO/COSO (direitos autorais) ficam de fora por licença.
"""
from __future__ import annotations

import csv
import json
import re
import subprocess

import openpyxl

from crossmap.config import load_config, resolve
from crossmap.data.gold import leading_id, norm_80053, norm_airmf


def _prose(part: dict, params: dict) -> str:
    txt = part.get("prose", "")
    txt = re.sub(r"\{\{\s*insert: param, ([\w.-]+)\s*\}\}", lambda m: params.get(m.group(1), "[assignment]"), txt)
    kids = " ".join(_prose(p, params) for p in part.get("parts", []) if p.get("name") == "item")
    return (txt + " " + kids).strip()


def oscal_80053(path) -> dict[str, str]:
    cat = json.loads(path.read_text(encoding="utf-8"))["catalog"]
    out = {}

    def walk(ctrl):
        params = {}
        for p in ctrl.get("params", []):
            lab = p.get("label") or (p.get("select", {}) and "[selection]") or "[assignment]"
            params[p["id"]] = f"[{lab}]" if not str(lab).startswith("[") else lab
        stmt = next((pt for pt in ctrl.get("parts", []) if pt.get("name") == "statement"), None)
        if stmt:
            out[norm_80053(ctrl["id"])] = f'{ctrl["title"]}: ' + re.sub(r"\s+", " ", _prose(stmt, params))
        for sub in ctrl.get("controls", []):
            walk(sub)

    for g in cat["groups"]:
        for c in g.get("controls", []):
            walk(c)
    return out


def main() -> int:
    cfg = load_config()
    raw, interim, processed = (resolve(cfg, k) for k in ("raw", "interim", "processed"))
    with (interim / "requirements.csv").open(encoding="utf-8") as fh:
        corpus = {(r["norm"], r["ident"]) for r in csv.DictReader(fh)}
    texts = []
    t80053 = oscal_80053(raw / "oscal/NIST_SP-800-53_rev5_catalog.json")
    for (n, i) in sorted(corpus):
        if n in ("SP80053", "SP800234") and i in t80053:   # overlay 800-234 reutiliza o texto base do controle
            texts.append((n, i, t80053[i], "oscal_sp80053_5.2.0"))
    wb = openpyxl.load_workbook(raw / "nist/csf2.xlsx", read_only=True, data_only=True)
    for r in wb["CSF 2.0"].iter_rows(min_row=3, values_only=True):
        if r[2] and ("CSF2", leading_id(r[2])) in corpus:
            texts.append(("CSF2", leading_id(r[2]), str(r[2]).split(":", 1)[1].strip(), "csf2_reference_tool"))
    wb = openpyxl.load_workbook(raw / "nist/csf-pf-to-sp800-53r5-mappings.xlsx", read_only=True, data_only=True)
    for r in wb["PF to SP 800-53r5"].iter_rows(min_row=4, values_only=True):
        if r[3] and ("PF", leading_id(r[3])) in corpus:
            texts.append(("PF", leading_id(r[3]), str(r[3]).split(":", 1)[1].strip(), "pf_crosswalk"))
    # Layout em duas colunas: a coluna esquerda (enunciado do AI RMF) vai da coluna 13 até a coluna direita.
    txt = subprocess.run(["pdftotext", "-layout", str(raw / "nist/NIST_AI_RMF_to_ISO_IEC_42001_Crosswalk.pdf"), "-"],
                         check=True, capture_output=True, text=True).stdout
    head_re = re.compile(r"^(Govern|Map|Measure|Manage)\s+(\d+\.\d+)")
    id_re = re.compile(r"\s((?:B\.)?\d+(?:\.+\d+)+)(?=\s)")

    def left_part(line: str, start: int) -> str:
        first = len(line) - len(line.lstrip())
        if not line.strip() or abs(first - start) > 3:
            return ""
        cut = len(line)
        for m in re.finditer(r"\s{2,}", line[first:]):
            cut = first + m.start()
            break
        m = id_re.search(line, first)
        if m and m.start() < cut:
            cut = m.start()
        return line[first:cut].strip()

    cur, buf, ai, start = None, [], {}, 0
    for line in txt.splitlines():
        m = head_re.match(line)
        if m:
            if cur and cur not in ai:
                ai[cur] = " ".join(buf)
            cur, buf = f"{m.group(1)} {m.group(2)}", []
            rest = line[m.end():]
            start = m.end() + (len(rest) - len(rest.lstrip()))
            line = " " * start + rest.lstrip()
        if cur is None or "AI RMF" in line or "ISO/IEC FDIS" in line:
            continue
        lp = left_part(line, start)
        if lp:
            buf.append(lp)
    if cur and cur not in ai:
        ai[cur] = " ".join(buf)
    for k, v in ai.items():
        nid = norm_airmf(k)
        if ("AIRMF", nid) in corpus:
            texts.append(("AIRMF", nid, re.sub(r"\s+", " ", v).strip(), "airmf_crosswalk_pdf"))
    seen, out = set(), []
    for t in texts:
        if (t[0], t[1]) not in seen:
            seen.add((t[0], t[1]))
            out.append(t)
    processed.mkdir(parents=True, exist_ok=True)
    with (processed / "official_texts.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["norm", "ident", "text_en", "source"])
        w.writerows(sorted(out))
    cov = {}
    for n in ("SP80053", "SP800234", "CSF2", "PF", "AIRMF"):
        cov[n] = f"{sum(1 for t in out if t[0] == n)}/{sum(1 for c in corpus if c[0] == n)}"
    print("textos oficiais por norma (com texto/total no corpus):", cov)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
