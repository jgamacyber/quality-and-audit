"""Gabarito oficial: converte os crosswalks do NIST numa tabela única de arestas.

Uso: python -m crossmap.data.gold
Entradas: data/raw/nist/* (manuais, verificados por checksum) e o catálogo OSCAL.
Saídas (data/interim/):
  gold_edges_raw.csv     todas as arestas oficiais extraídas (inclusive com normas fora do corpus)
  gold_quality.json      anomalias encontradas nas fontes e contagens por fonte
Relações:
  related  = referência informativa/crosswalk conceitual (sem tipo da teoria de conjuntos)
  equal    = "moved to" na planilha de transição CSF 1.1 -> 2.0
  subset   = "incorporated into" (o elemento 1.1 está contido no elemento 2.0)
Normas externas ao corpus usadas para caminhos transitivos: CSF11 (CSF 1.1).
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl

from crossmap.config import load_config, resolve

FIELDS = ["src_norm", "src_id", "dst_norm", "dst_id", "relation", "source", "src_level", "raw"]

EXPECTED_SHA_PREFIX = {
    "nist/csf2.xlsx": "bc329f177d07194f",
    "nist/csf-pf-to-sp800-53r5-mappings.xlsx": "cbb2f5ed4d73b3b0",
    "nist/CSFv1.1_to_CSFv2.0_CROSSWALK_20240220.xlsx": "3c0f2edc9206a828",
    "nist/CSF_1.1_to_2.0_Core_Transition_Changes.xlsx": "ed7b61e6626e4d41",
    "nist/NIST_AI_RMF_to_ISO_IEC_42001_Crosswalk.pdf": "170efdf7be08a988",
}


# ---------- normalização de identificadores ----------
def norm_80053(s: str) -> str:
    """'PM-09' -> 'PM-9'; 'AC-02(01)' -> 'AC-2(1)'; 'ac-2.1' (OSCAL) -> 'AC-2(1)'."""
    s = s.strip().upper()
    m = re.fullmatch(r"([A-Z]{2})-0*(\d+)(?:\s*\(0*(\d+)\)|\.0*(\d+))?", s)
    if not m:
        raise ValueError(f"id SP 800-53 inesperado: {s!r}")
    fam, num, enh1, enh2 = m.groups()
    enh = enh1 or enh2
    return f"{fam}-{num}" + (f"({enh})" if enh else "")


ISO_EXPLICIT_NONE = re.compile(r"(Mandatory Clause|Annex A Controls):\s*(None|All applicable controls)?\s*$")


def norm_iso27001(s: str) -> tuple[str, str]:
    """'2022: Mandatory Clause: 4.2(a)' -> ('4.2', 'a'); 'Annex A Controls: 5.20' ou 'Control 5.20' -> ('A.5.20', '')."""
    m = re.search(r"(Mandatory Clause|Annex A Controls|Control):?\s*([\d.]+\d)\s*(?:\(([a-z])\))?", s)
    if not m:
        raise ValueError(f"id ISO 27001 inesperado: {s!r}")
    kind, num, sub = m.groups()
    num = num.rstrip(".")
    return (f"A.{num}" if kind in ("Annex A Controls", "Control") else num), (sub or "")


def norm_airmf(s: str) -> str:
    """'Govern 1.1' -> 'GOVERN 1.1'."""
    fn, num = s.split()
    return f"{fn.upper()} {num}"


def norm_42001(s: str) -> str:
    """FDIS: Anexo B (orientação de implementação) tem a mesma numeração dos controles do Anexo A final."""
    s = re.sub(r"\.{2,}", ".", s.strip())
    return "A." + s[2:] if s.startswith("B.") else s


def leading_id(cell: str) -> str:
    """'GV.OC-01: The organizational...' -> 'GV.OC-01'."""
    return str(cell).split(":", 1)[0].strip()


# ---------- parsers ----------
def parse_csf2_refs(path: Path) -> tuple[list[dict], list[dict]]:
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True)["CSF 2.0"]
    out, bad = [], []
    none_count = Counter()
    for r in ws.iter_rows(min_row=3, values_only=True):
        if not r[4]:
            continue
        if r[2]:
            src, lvl = leading_id(r[2]), "subcategory"
        elif r[1]:
            src, lvl = re.search(r"\(([A-Z]{2}\.[A-Z]{2})\)", str(r[1])).group(1), "category"
        else:
            src, lvl = re.search(r"\(([A-Z]{2})\)", str(r[0])).group(1), "function"
        for line in str(r[4]).split("\n"):
            if ":" not in line:
                continue
            doc, val = (x.strip() for x in line.split(":", 1))
            if doc == "ISO/IEC 27001":
                if ISO_EXPLICIT_NONE.search(val):
                    none_count[val.split(":")[-1].strip() or "(vazio)"] += 1
                    continue
                try:
                    ident, sub = norm_iso27001(val)
                except ValueError:
                    bad.append({"src": src, "reference": line})
                    continue
                out.append(dict(src_norm="CSF2", src_id=src, dst_norm="ISO27001", dst_id=ident,
                                relation="related", source="csf2_refs", src_level=lvl,
                                raw=line + (f" [alínea {sub}]" if sub else "")))
            elif doc == "SP 800-53 Rev 5.2.0":
                try:
                    ident = norm_80053(val)
                except ValueError:          # ex.: família inteira ("PT") em categorias
                    bad.append({"src": src, "reference": line})
                    continue
                out.append(dict(src_norm="CSF2", src_id=src, dst_norm="SP80053", dst_id=ident,
                                relation="related", source="csf2_refs", src_level=lvl, raw=line))
            elif doc == "CIS Controls v8.1":
                out.append(dict(src_norm="CSF2", src_id=src, dst_norm="CIS81", dst_id=val,
                                relation="related", source="csf2_refs", src_level=lvl, raw=line))
            elif doc == "CSF v1.1":
                out.append(dict(src_norm="CSF2", src_id=src, dst_norm="CSF11", dst_id=val,
                                relation="related", source="csf2_refs", src_level=lvl, raw=line))
    bad.append({"explicit_none_or_empty": dict(none_count)})
    return out, bad


def _split_controls(cell) -> list[str]:
    if not cell:
        return []
    out = []
    for tok in re.split(r"[,;\n]", str(cell)):
        tok = tok.strip()
        if re.fullmatch(r"[A-Za-z]{2}-\d+(\s*\(\d+\))?", tok):
            out.append(norm_80053(tok))
    return out


def parse_pf_csf11_80053(path: Path) -> list[dict]:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out = []
    for r in wb["PF to SP 800-53r5"].iter_rows(min_row=4, values_only=True):
        if r[3] and re.match(r"[A-Z]{2}\.[A-Z]{2}-P\d+", str(r[3])):
            for c in _split_controls(r[4]):
                out.append(dict(src_norm="PF", src_id=leading_id(r[3]), dst_norm="SP80053", dst_id=c,
                                relation="related", source="pf_to_80053", src_level="subcategory",
                                raw=f"{leading_id(r[3])} -> {r[4]}"))
    for r in wb["CSF to SP 800-53r5"].iter_rows(min_row=3, values_only=True):
        if r[2] and re.match(r"[A-Z]{2}\.[A-Z]{2}-\d+", str(r[2])):
            for c in _split_controls(r[3]):
                out.append(dict(src_norm="CSF11", src_id=leading_id(r[2]), dst_norm="SP80053", dst_id=c,
                                relation="related", source="csf11_to_80053", src_level="subcategory",
                                raw=f"{leading_id(r[2])} -> {r[3]}"))
    return out


def parse_csf11_csf2_olir(path: Path) -> list[dict]:
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True)["Relationships"]
    out = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[0] and r[2]:
            out.append(dict(src_norm="CSF2", src_id=str(r[0]).strip(), dst_norm="CSF11", dst_id=str(r[2]).strip(),
                            relation="related", source="olir_csf11_csf2", src_level="",
                            raw=f"{r[0]} <- {r[2]}"))
    return out


def parse_transition(path: Path) -> list[dict]:
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True)["Change Analysis CSF 1.1-2.0"]
    rel = {"Y (moved to)": "equal", "Y (incorporated into)": "subset"}
    out = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        kind = str(r[3]).strip()
        if kind in rel and r[0] and r[5]:
            out.append(dict(src_norm="CSF11", src_id=str(r[0]).strip(), dst_norm="CSF2", dst_id=str(r[5]).strip(),
                            relation=rel[kind], source="csf_transition", src_level="", raw=f"{r[0]} {kind} {r[5]}"))
    return out


def parse_airmf_42001(path: Path) -> tuple[list[dict], list[dict]]:
    txt = subprocess.run(["pdftotext", "-layout", str(path), "-"], check=True,
                         capture_output=True, text=True).stdout
    left_re = re.compile(r"^(Govern|Map|Measure|Manage)\s+(\d+\.\d+)\b")
    right_re = re.compile(r"(?:^|\s)((?:B\.)?\d+(?:\.+\d+)+)\s+([A-Z][A-Za-z].*)$")
    pairs, current = [], None
    for line in txt.splitlines():
        m = left_re.match(line)
        if m:
            current = f"{m.group(1)} {m.group(2)}"
        if current is None or len(line) < 40:
            continue
        mr = right_re.search(line[40:]) if not m else right_re.search(line[len(m.group(0)):][25:] if len(line) > 65 else "")
        if mr is None and m:
            mr = right_re.search(line[40:])
        if mr:
            pairs.append((current, mr.group(1), mr.group(2).strip()))
    # anomalias: mesmo id com rótulos diferentes -> o rótulo minoritário é suspeito
    labels = defaultdict(Counter)
    for _, ident, lab in pairs:
        labels[norm_42001(ident)][lab.lower().rstrip(" ")[:30]] += 1
    out, anomalies, seen = [], [], set()
    for src, ident, lab in pairs:
        dst = norm_42001(ident)
        majority = labels[dst].most_common(1)[0][0]
        key = (src, dst)
        if lab.lower()[:30] != majority and labels[dst][lab.lower()[:30]] < labels[dst][majority]:
            anomalies.append({"src": src, "id_as_written": ident, "label": lab, "majority_label": majority})
            continue
        if "..." in ident or ".." in ident:
            anomalies.append({"src": src, "id_as_written": ident, "label": lab, "fix": dst})
        if key in seen:
            continue
        seen.add(key)
        out.append(dict(src_norm="AIRMF", src_id=norm_airmf(src), dst_norm="ISO42001", dst_id=dst,
                        relation="related", source="airmf_to_42001_fdis", src_level="subcategory",
                        raw=f"{src} -> {ident} {lab}"))
    return out, anomalies


def check_files(raw: Path) -> None:
    for rel, pref in EXPECTED_SHA_PREFIX.items():
        p = raw / rel
        if not p.exists():
            raise SystemExit(f"[gold] arquivo manual ausente: {p}. Veja data/raw/MANIFEST_external.csv")
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if not h.startswith(pref):
            raise SystemExit(f"[gold] checksum divergente em {rel}: {h[:16]} != {pref}")


def main() -> int:
    cfg = load_config()
    raw, interim = resolve(cfg, "raw"), resolve(cfg, "interim")
    check_files(raw)
    edges = []
    csf_edges, csf_bad = parse_csf2_refs(raw / "nist/csf2.xlsx")
    edges += csf_edges
    edges += parse_pf_csf11_80053(raw / "nist/csf-pf-to-sp800-53r5-mappings.xlsx")
    edges += parse_csf11_csf2_olir(raw / "nist/CSFv1.1_to_CSFv2.0_CROSSWALK_20240220.xlsx")
    edges += parse_transition(raw / "nist/CSF_1.1_to_2.0_Core_Transition_Changes.xlsx")
    ai, anomalies = parse_airmf_42001(raw / "nist/NIST_AI_RMF_to_ISO_IEC_42001_Crosswalk.pdf")
    edges += ai
    # deduplicação exata
    uniq, seen = [], set()
    for e in edges:
        k = (e["src_norm"], e["src_id"], e["dst_norm"], e["dst_id"], e["relation"], e["source"])
        if k not in seen:
            seen.add(k)
            uniq.append(e)
    uniq.sort(key=lambda e: (e["source"], e["src_norm"], e["src_id"], e["dst_norm"], e["dst_id"]))
    interim.mkdir(parents=True, exist_ok=True)
    with (interim / "gold_edges_raw.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(uniq)
    quality = {
        "edges_by_source": dict(sorted(Counter(e["source"] for e in uniq).items())),
        "edges_by_norm_pair": dict(sorted(Counter(f'{e["src_norm"]}->{e["dst_norm"]}' for e in uniq).items())),
        "airmf_42001_anomalies": anomalies,
        "csf2_refs_unparseable": csf_bad,
        "notes": [
            "csf2.xlsx não traz o tipo de relação OLIR (subset/equal/...): todas as arestas são 'related'.",
            "Crosswalk AI RMF -> 42001 baseado na FDIS; Anexo B normalizado para Anexo A.",
        ],
    }
    (interim / "gold_quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in quality.items() if k in ("edges_by_source", "edges_by_norm_pair")}, ensure_ascii=False, indent=2))
    print("CSF refs ilegíveis:", csf_bad)
    print("anomalias AI RMF->42001:", len(anomalies))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
