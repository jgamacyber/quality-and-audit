"""Parser das referências cruzadas indicativas dos guias.

Formato observado: segmentos separados por " · "; cada segmento começa com o prefixo de
uma norma (ex.: "CSF", "27001", "AI RMF", "SP 800-234") seguido do identificador. Segmentos
sem prefixo herdam a norma do anterior. Intervalos usam "–" (ex.: "A.8.25–A.8.28").

Estes mapeamentos são INDICATIVOS (aviso do próprio repositório). Servem como baseline B0 e
como fonte de pares candidatos para rotulagem, nunca como gabarito.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Prefixo textual -> id canônico da norma. Ordem de busca: do alias mais longo ao mais curto.
NORM_ALIASES: dict[str, str] = {
    "ISO/IEC 27090": "ISO27090", "ISO 27090": "ISO27090", "27090": "ISO27090",
    "ISO/IEC 42001": "ISO42001", "ISO 42001": "ISO42001", "42001": "ISO42001",
    "NIST AI RMF": "AIRMF", "AI RMF": "AIRMF",
    "ISO/IEC 27001": "ISO27001", "ISO 27001": "ISO27001", "27001": "ISO27001",
    "NIST CSF": "CSF2", "CSF 2.0": "CSF2", "CSF": "CSF2",
    "ISO/IEC 27701": "ISO27701", "ISO 27701": "ISO27701", "27701": "ISO27701",
    "NIST PF": "PF", "PF": "PF",
    "NIST SP 800-53": "SP80053", "SP 800-53": "SP80053", "800-53": "SP80053",
    "CIS v8.1": "CIS81", "CIS": "CIS81",
    "ISO/IEC 27005": "ISO27005", "ISO 27005": "ISO27005", "27005": "ISO27005",
    "ISO 31000": "ISO31000", "31000": "ISO31000",
    "COSO ERM": "COSO", "COSO": "COSO",
    "NIST SP 800-223": "SP800223", "SP 800-223": "SP800223", "800-223": "SP800223",
    "NIST SP 800-234": "SP800234", "SP 800-234": "SP800234", "800-234": "SP800234",
}
_ALIASES_SORTED = sorted(NORM_ALIASES, key=len, reverse=True)

# Nome completo usado nos guias (campo "code") -> id canônico.
CODE_TO_NORM: dict[str, str] = {
    "ISO/IEC 27090:2026": "ISO27090", "ISO/IEC 42001:2023": "ISO42001", "NIST AI RMF 1.0": "AIRMF",
    "ISO/IEC 27001:2022": "ISO27001", "NIST CSF 2.0": "CSF2",
    "ISO/IEC 27701:2025": "ISO27701", "NIST Privacy Framework 1.0": "PF",
    "NIST SP 800-53 Rev. 5": "SP80053", "CIS Controls v8.1": "CIS81",
    "ISO/IEC 27005:2022": "ISO27005", "ISO 31000:2018": "ISO31000", "COSO ERM 2017": "COSO",
    "NIST SP 800-223": "SP800223", "NIST SP 800-234": "SP800234",
}

RANGE_SEP = re.compile(r"\s*[–—]\s*")


@dataclass(frozen=True)
class XRef:
    norm: str          # id canônico da norma de destino
    ident: str         # identificador normalizado
    raw: str           # segmento original
    from_range: bool   # veio da expansão de um intervalo


def _split_prefix(seg: str) -> tuple[str | None, str]:
    for alias in _ALIASES_SORTED:
        if seg == alias or seg.startswith(alias + " "):
            return NORM_ALIASES[alias], seg[len(alias):].strip()
    return None, seg


def normalize_ident(ident: str) -> str:
    """Normaliza espaços; preserva sufixos de alínea (ex.: '5.2 b')."""
    return re.sub(r"\s+", " ", ident.strip())


def _expand_range(a: str, b: str) -> list[str] | None:
    """Expande 'A.8.25'–'A.8.28' ou '14.1'–'14.2' quando só o último número varia."""
    ma, mb = re.fullmatch(r"(.*?)(\d+)", a), re.fullmatch(r"(.*?)(\d+)", b)
    if not (ma and mb):
        return None
    head_b = mb.group(1) if mb.group(1) else ma.group(1)
    if ma.group(1) != head_b:
        return None
    lo, hi = int(ma.group(2)), int(mb.group(2))
    if hi < lo or hi - lo > 50:
        return None
    width = len(ma.group(2)) if ma.group(2).startswith("0") else 0
    return [f"{ma.group(1)}{str(n).zfill(width)}" for n in range(lo, hi + 1)]


def parse_xref(text: str) -> tuple[list[XRef], list[str]]:
    """Retorna (referências, segmentos não interpretados)."""
    refs: list[XRef] = []
    unparsed: list[str] = []
    current: str | None = None
    for seg in (s.strip() for s in text.split("·")):
        if not seg:
            continue
        norm, rest = _split_prefix(seg)
        if norm is not None:
            current = norm
        elif current is None:
            unparsed.append(seg)
            continue
        if not rest:
            if norm is not None:          # referência à norma inteira, ex.: "27701"
                refs.append(XRef(current, "*", seg, False))
            else:
                unparsed.append(seg)
            continue
        parts = RANGE_SEP.split(rest)
        if len(parts) == 2:
            expanded = _expand_range(normalize_ident(parts[0]), normalize_ident(parts[1]))
            if expanded:
                refs.extend(XRef(current, e, seg, True) for e in expanded)
                continue
        refs.append(XRef(current, normalize_ident(rest), seg, False))
    return refs, unparsed
