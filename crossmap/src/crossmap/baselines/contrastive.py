"""B7 — bi-encoder ajustado por aprendizado contrastivo, um modelo por fold LOPO (Fase 3b).

Para cada fold e cada seed de treino:
  1. exemplos (âncora, positivo, negativo difícil) só das consultas de train_val do fold;
  2. ajuste do bge-m3 com CachedMultipleNegativesRankingLoss (negativos in-batch + 1 negativo difícil);
  3. o modelo ajustado pontua as consultas de calibração e de teste do fold (cosseno);
  4. predições do fold vão para results/preds_parts/ (retomável); quando os 5 folds de uma seed terminam,
     viram results/preds/B7_bienc-<short>__s<seed>.csv com a coluna `fold`.

O modelo de um fold nunca vê consultas de calibração ou de teste daquele fold. O par retido é o de LOPO:
textos da norma-alvo podem aparecer no treino como parte de outros pares (mesmo critério do few-shot).

Uso (GPU): python -m crossmap.baselines.contrastive [--folds 0,1] [--seeds 0] [--limit-steps N]
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import time
from pathlib import Path

import numpy as np

from crossmap.config import ROOT
from crossmap.eval.data import Bench, doc_text, load_bench, preds_dir

PARTS = ROOT / "results" / "preds_parts"


def build_examples(bench: Bench, fold: dict, base_scores: dict[str, dict[str, float]], n_neg: int = 1,
                   pool: int = 10, seed: int = 0) -> list[tuple[str, str, str]]:
    """Triplas (âncora, positivo, negativo) só de train_val. Negativo: top-`pool` não positivos do modelo base."""
    rng = np.random.default_rng(seed)
    out = []
    for k in sorted(fold["train_val"]):
        q = bench.queries[k]
        cands = bench.candidates(k)
        pos = sorted(q["positives"] & set(cands))
        if not pos:
            continue
        ranked = sorted(cands, key=lambda c: (-base_scores.get(k, {}).get(c, -1e9), c))
        hard = [c for c in ranked if c not in q["positives"] and c != q["query_uid"]][:pool]
        anchor = doc_text(bench.reqs[q["query_uid"]])
        for p in pos:
            negs = list(rng.choice(hard, size=min(n_neg, len(hard)), replace=False)) if hard else []
            for n in negs or [None]:
                out.append((anchor, doc_text(bench.reqs[p]), doc_text(bench.reqs[n]) if n else ""))
    return out


def score_fold(bench: Bench, fold: dict, encode) -> list[tuple[str, str, float]]:
    """Cosseno entre a consulta e todos os candidatos, para calibração + teste do fold."""
    keys = sorted(set(fold["calibration"]) | set(fold["test"]))
    uids = sorted({bench.queries[k]["query_uid"] for k in keys} | {c for k in keys for c in bench.candidates(k)})
    emb = encode([doc_text(bench.reqs[u]) for u in uids])
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-12)
    idx = {u: i for i, u in enumerate(uids)}
    rows = []
    for k in keys:
        qv = emb[idx[bench.queries[k]["query_uid"]]]
        for c in bench.candidates(k):
            rows.append((k, c, float(emb[idx[c]] @ qv)))
    return rows


def write_part(path: Path, fold_name: str, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "query_key", "cand_uid", "score"])
        for k, c, s in rows:
            w.writerow([fold_name, k, c, f"{s:.7f}"])
    tmp.replace(path)


def merge_parts(name: str, n_folds: int) -> Path | None:
    parts = sorted(PARTS.glob(f"{name}__fold*.csv"))
    if len(parts) < n_folds:
        return None
    out = preds_dir() / f"{name}.csv"
    with out.open("w", encoding="utf-8", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["fold", "query_key", "cand_uid", "score"])
        for p in parts:
            with p.open(encoding="utf-8") as fi:
                rd = csv.reader(fi)
                next(rd)
                w.writerows(rd)
    return out


def train_and_score(bench, fold, ccfg, seed, base_scores, limit_steps=None):  # pragma: no cover - precisa de GPU
    import torch
    from datasets import Dataset
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments, losses)
    from sentence_transformers.training_args import BatchSamplers

    ex = build_examples(bench, fold, base_scores, ccfg["hard_negatives"], ccfg["hard_negative_pool"], seed)
    data = {"anchor": [a for a, _, _ in ex], "positive": [p for _, p, _ in ex]}
    if all(n for _, _, n in ex):
        data["negative"] = [n for _, _, n in ex]
    ds = Dataset.from_dict(data)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(ccfg["base"], revision=ccfg.get("base_revision"), device=device)
    model.max_seq_length = ccfg["max_seq_length"]
    if ccfg.get("gradient_checkpointing"):
        # ativado direto no transformer de base: o Trainer do transformers 5.x passa argumentos
        # (every_n_layers, offload) que o SentenceTransformer 5.x não aceita
        model[0].auto_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    loss = losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=ccfg["mini_batch_size"])
    out_dir = Path("/tmp") / f"b7_{fold['held_out_pair']}_{seed}"
    args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir), num_train_epochs=ccfg["epochs"], learning_rate=ccfg["lr"],
        warmup_ratio=ccfg["warmup_ratio"], per_device_train_batch_size=ccfg["batch_size"], fp16=(device == "cuda"),
        batch_sampler=BatchSamplers.NO_DUPLICATES, seed=seed, data_seed=seed, optim=ccfg["optim"],
        gradient_checkpointing=False, save_strategy="no", logging_steps=10,
        report_to="none", max_steps=limit_steps or -1, dataloader_drop_last=False)
    t0 = time.time()
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=ds, loss=loss)
    log = trainer.train()
    train_s = time.time() - t0
    model.eval()
    enc = model.encode
    rows = score_fold(bench, fold, lambda texts: enc(texts, batch_size=32, convert_to_numpy=True,
                                                     show_progress_bar=False))
    info = {"n_examples": len(ex), "n_anchors": len({a for a, _, _ in ex}), "train_s": round(train_s, 1),
            "train_loss": round(float(log.training_loss), 4), "steps": int(log.global_step)}
    trainer = model = loss = enc = None  # libera a GPU antes do próximo fold
    gc.collect()
    torch.cuda.empty_cache()
    return rows, info


def main() -> int:  # pragma: no cover - precisa de GPU
    from crossmap.baselines.gpu import env_info, load_gpu_cfg, read_preds, write_manifest
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--limit-steps", type=int, default=None, help="teste rápido: poucos passos, sem gravar em preds/")
    a = ap.parse_args()
    cfg = load_gpu_cfg()
    ccfg = cfg["contrastive"]
    bench = load_bench()
    base_scores = read_preds(preds_dir() / "B2_dense-bgem3__default.csv")
    fold_ids = [int(x) for x in a.folds.split(",") if x != ""] or list(range(len(bench.folds)))
    seeds = [int(x) for x in a.seeds.split(",") if x != ""] or ccfg["train_seeds"]
    try:
        from codecarbon import EmissionsTracker
        tracker = EmissionsTracker(log_level="error", save_to_file=False)
        tracker.start()
    except Exception:
        tracker = None
    t0 = time.time()
    runs = []
    for seed in seeds:
        name = f'B7_bienc-{ccfg["short"]}__s{seed}'
        for fi in fold_ids:
            fold = bench.folds[fi]
            part = PARTS / f"{name}__fold{fi}.csv"
            if part.exists() and not a.limit_steps:
                print(f"já feito: {part.name}", flush=True)
                continue
            print(f">>> B7 seed {seed} fold {fi} ({fold['held_out_pair']})", flush=True)
            rows, info = train_and_score(bench, fold, ccfg, seed, base_scores, a.limit_steps)
            info.update({"seed": seed, "fold": fi, "held_out_pair": fold["held_out_pair"]})
            print(json.dumps(info, ensure_ascii=False), flush=True)
            runs.append(info)
            if a.limit_steps:
                print(f"[teste] {len(rows)} pares pontuados; nada gravado em preds/", flush=True)
                continue
            write_part(part, fold["held_out_pair"], rows)
            (PARTS / f"{name}__fold{fi}.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        if not a.limit_steps:
            out = merge_parts(name, len(bench.folds))
            if out:
                parts_info = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(PARTS.glob(f"{name}__fold*.json"))]
                write_manifest(name, {"stage": "contrastive", "env": env_info(), "base": ccfg["base"],
                                      "base_revision": ccfg["base_revision"], "seed": seed,
                                      "hyperparams": {k: v for k, v in ccfg.items() if k not in ("train_seeds",)},
                                      "folds": parts_info})
                print(f"predições: {out.name}", flush=True)
    info = {"wall_time_s": round(time.time() - t0, 1), "runs_this_call": len(runs)}
    if tracker is not None:
        try:
            info["emissions_kg_co2eq"] = tracker.stop()
            info["energy_kwh"] = float(tracker._total_energy.kWh)
        except Exception:
            pass
    print(json.dumps(info), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
