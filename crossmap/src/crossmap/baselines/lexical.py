"""Baselines que rodam em CPU: B0 (mapeamentos indicativos), BM25 e TF-IDF.

Uso: python -m crossmap.baselines.lexical
Saída: results/preds/<metodo>__<config>.csv com query_key, cand_uid, score
(para todas as consultas com gabarito e todas as consultas zero-shot).
A escolha da configuração (ex.: k1 e b do BM25) é feita depois, por fold, só no train_val
(crossmap.eval.run_eval), nunca no teste.
"""
from __future__ import annotations

import csv
import math
import re
import unicodedata
from collections import Counter

from crossmap.config import ROOT
from crossmap.eval.data import doc_text, load_bench, preds_dir

STOP = set("""a o e é de da do das dos em no na nos nas para por com um uma uns umas que se ao aos os as ou
são está estão ser há foi pela pelo pelas pelos sua seu suas seus como mais quando onde qual quais isso
esta este essas esses the of and to in for is are be by on with""".split())
BM25_GRID = [(k1, b) for k1 in (0.9, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 10.0, 20.0) for b in (0.3, 0.5, 0.75, 0.9)]


def fold_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def tokenize(text: str) -> list[str]:
    """Minúsculas, sem acentos, sem stopwords, truncamento em 6 caracteres (radical simples, documentado)."""
    toks = re.findall(r"[a-z0-9]{3,}", fold_accents(text.lower()))
    return [t[:6] for t in toks if t not in STOP]


class Lexical:
    def __init__(self, docs: dict[str, list[str]]):
        self.docs = docs
        n = len(docs)
        df = Counter(t for toks in docs.values() for t in set(toks))
        self.idf_bm25 = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.idf = {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}
        self.avgdl = sum(len(t) for t in docs.values()) / n
        self.tf = {u: Counter(t) for u, t in docs.items()}
        self.vec = {}
        for u, tf in self.tf.items():
            v = {t: (1 + math.log(c)) * self.idf[t] for t, c in tf.items()}
            norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
            self.vec[u] = {t: x / norm for t, x in v.items()}

    def bm25(self, q: str, d: str, k1: float, b: float) -> float:
        tf, dl = self.tf[d], len(self.docs[d])
        s = 0.0
        for t in set(self.docs[q]):
            if t in tf:
                f = tf[t]
                s += self.idf_bm25[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self.avgdl))
        return s

    def tfidf(self, q: str, d: str) -> float:
        vq, vd = self.vec[q], self.vec[d]
        if len(vq) > len(vd):
            vq, vd = vd, vq
        return sum(x * vd.get(t, 0.0) for t, x in vq.items())


def all_query_keys(bench) -> list[str]:
    keys = sorted(bench.queries)
    keys += sorted(f'{z["query_uid"]}|{z["target_norm"]}' for z in bench.zeroshot)
    return keys


def write_preds(name: str, rows: list[tuple[str, str, float]]) -> None:
    out = preds_dir()
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["query_key", "cand_uid", "score"])
        w.writerows((q, c, f"{s:.6f}") for q, c, s in rows)


def main() -> int:
    bench = load_bench()
    lex = Lexical({u: tokenize(doc_text(r)) for u, r in bench.reqs.items()})
    with (ROOT / "data/interim/xref_edges.csv").open(encoding="utf-8") as fh:
        b0 = {tuple(sorted((e["src_uid"], e["dst_uid"]))) for e in csv.DictReader(fh) if e["resolution"] == "exact"}
    keys = all_query_keys(bench)
    target = {k: k.split("|")[1] for k in keys}
    rows_b0, rows_tfidf = [], []
    rows_bm25 = {cfg: [] for cfg in BM25_GRID}
    for k in keys:
        q = k.split("|")[0]
        for c in bench.cands_by_norm[target[k]]:
            rows_b0.append((k, c, 1.0 if tuple(sorted((q, c))) in b0 else 0.0))
            rows_tfidf.append((k, c, lex.tfidf(q, c)))
            for cfg in BM25_GRID:
                rows_bm25[cfg].append((k, c, lex.bm25(q, c, *cfg)))
    write_preds("B0_indicative__default", rows_b0)
    write_preds("B1b_tfidf__default", rows_tfidf)
    for (k1, b), rows in rows_bm25.items():
        write_preds(f"B1_bm25__k1-{k1}_b-{b}", rows)
    print(f"[lexical] {len(keys)} consultas; {len(rows_b0)} pares por método; {len(BM25_GRID)} configs de BM25")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
