"""Baselines na GPU (Colab T4): densos (B2), reranker (B3) e LLMs em 4 bits (B4–B6).

Uso no Colab (ver notebooks/phase3_colab_t4.ipynb):
  python -m crossmap.baselines.gpu --stage dense
  python -m crossmap.baselines.gpu --stage rerank
  python -m crossmap.baselines.gpu --stage llm --model qwen7b --mode zeroshot
  python -m crossmap.baselines.gpu --stage llm --model <melhor> --mode fewshot
  python -m crossmap.baselines.gpu --stage llm --model <melhor> --mode context

Desenho:
- Conjunto de candidatos reavaliados (pool): união dos top-k dos dois modelos densos, para cada consulta.
  Assim não é preciso escolher um denso "melhor" (escolha que vazaria informação do teste).
- LLM como classificador: um único passe à frente; probabilidade do próximo token ser "1" (há
  sobreposição) contra "0", somando as variantes com e sem espaço. Sem amostragem, sem geração.
- Few-shot sem vazamento: os exemplos de uma consulta vêm só do train_val do fold em que ela é teste.
- Tudo é retomável: embeddings e respostas ficam em cache (Drive) e são gravados por lote.
- As funções pesadas (modelos) são injetáveis, para testar o pipeline em CPU com modelos falsos.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

from crossmap.config import ROOT
from crossmap.eval.data import Bench, doc_text, load_bench, preds_dir
from crossmap.utils.llm_cache import LLMCache

MIN_OPTION_MASS = 1e-3    # resposta em cache com massa menor que isso é considerada inválida e recalculada
MAX_CHARS = 1400          # limite por requisito no prompt (~350 tokens), para não truncar instruções
# "scoring" entra na chave do cache: mudar o cálculo invalida respostas antigas (v1 tinha o sufixo "Resposta:").
LLM_PARAMS = {"method": "next_token_logprob", "options": ["1", "0"], "temperature": 0,
              "scoring": "v2-assistant-start-ws-skip"}


# ---------------- utilidades ----------------
def load_gpu_cfg(path: str | Path = "configs/phase3_gpu.yaml") -> dict:
    p = Path(path)
    return yaml.safe_load((p if p.is_absolute() else ROOT / p).read_text(encoding="utf-8"))


def query_keys(bench: Bench, include_zeroshot: bool) -> list[str]:
    keys = sorted(bench.queries)
    if include_zeroshot:
        keys += sorted(f'{z["query_uid"]}|{z["target_norm"]}' for z in bench.zeroshot)
    return keys


def cands_of(bench: Bench, key: str) -> list[str]:
    return bench.cands_by_norm[key.split("|")[1]]


def write_preds(name: str, rows: list[tuple], out_dir: Path | None = None, with_prob: bool = False) -> Path:
    out = out_dir or preds_dir()
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["query_key", "cand_uid", "score"] + (["prob"] if with_prob else []))
        for r in rows:
            q, c, s = r[0], r[1], r[2]
            extra = [("" if (len(r) < 4 or r[3] is None or not np.isfinite(r[3])) else f"{r[3]:.6f}")] if with_prob else []
            w.writerow([q, c, f"{s:.6f}"] + extra)
    return path


def read_preds(path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["query_key"], {})[r["cand_uid"]] = float(r["score"])
    return out


def write_manifest(name: str, info: dict, out_dir: Path | None = None) -> None:
    d = (out_dir or ROOT / "results") / "runs"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


def env_info() -> dict:
    info = {}
    for mod in ("torch", "transformers", "sentence_transformers", "bitsandbytes", "accelerate"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    try:
        import torch
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        info["gpu"] = None
    return info


# ---------------- B2: densos ----------------
def dense_rows(bench: Bench, keys: list[str], embed: Callable[[list[str]], np.ndarray], prefix: str) -> list[tuple]:
    uids = sorted(bench.reqs)
    emb = embed([prefix + doc_text(bench.reqs[u]) for u in uids])
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-12)
    idx = {u: i for i, u in enumerate(uids)}
    rows = []
    for k in keys:
        q = emb[idx[k.split("|")[0]]]
        for c in cands_of(bench, k):
            rows.append((k, c, float(q @ emb[idx[c]])))
    return rows


def hf_embedder(name: str, revision: str | None, cache_dir: str | None):
    """Retorna (função de embedding, revisão resolvida). Import tardio: só existe no Colab."""
    from huggingface_hub import HfApi
    from sentence_transformers import SentenceTransformer
    sha = HfApi().model_info(name, revision=revision).sha
    model = SentenceTransformer(name, revision=sha, device="cuda")

    def embed(texts: list[str]) -> np.ndarray:
        key = hashlib.sha256(("\n".join(texts) + sha).encode()).hexdigest()[:16]
        f = Path(cache_dir or "/tmp") / "emb" / f"{name.replace('/', '__')}@{sha[:12]}_{key}.npy"
        if f.exists():
            return np.load(f)
        e = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True,
                         convert_to_numpy=True)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, e)
        return e

    return embed, sha


# ---------------- pool de candidatos para reavaliação ----------------
def build_pool(dense_preds: list[dict[str, dict[str, float]]], keys: list[str], topk: int) -> dict[str, list[str]]:
    pool = {}
    for k in keys:
        s: set[str] = set()
        for p in dense_preds:
            ranked = sorted(p[k].items(), key=lambda x: (-x[1], x[0]))
            s.update(c for c, _ in ranked[:topk])
        pool[k] = sorted(s)
    return pool


def fallback_score(dense_preds: list[dict[str, dict[str, float]]], k: str, c: str) -> float:
    """Candidato fora do pool fica abaixo de todo o pool, ordenado pela média dos densos."""
    return -1000.0 + float(np.mean([p[k][c] for p in dense_preds]))


# ---------------- B3: reranker ----------------
def rerank_rows(bench: Bench, keys, pool, dense_preds, score_pairs: Callable[[list[tuple[str, str]]], list[float]]):
    jobs = [(k, c) for k in keys for c in pool[k]]
    scores = score_pairs([(doc_text(bench.reqs[k.split("|")[0]]), doc_text(bench.reqs[c])) for k, c in jobs])
    got = {(k, c): s for (k, c), s in zip(jobs, scores)}
    return [(k, c, got.get((k, c), fallback_score(dense_preds, k, c))) for k in keys for c in cands_of(bench, k)]


def hf_cross_encoder(name: str, revision: str | None):
    from huggingface_hub import HfApi
    from sentence_transformers import CrossEncoder
    sha = HfApi().model_info(name, revision=revision).sha
    model = CrossEncoder(name, revision=sha, device="cuda", max_length=1024)
    return (lambda pairs: [float(x) for x in model.predict(pairs, batch_size=16, show_progress_bar=True)]), sha


# ---------------- B4–B6: LLMs ----------------
def norm_label(bench: Bench, uid: str) -> str:
    return bench.reqs[uid]["norm_code"]


def item_text(bench: Bench, uid: str, context: bool) -> str:
    t = doc_text(bench.reqs[uid])[:MAX_CHARS]
    if context and uid in bench.official_en:
        t += f"\nTexto oficial da norma (inglês): {bench.official_en[uid][:MAX_CHARS]}"
    return t


def fold_of(bench: Bench) -> dict[str, int]:
    return {k: i for i, f in enumerate(bench.folds) for k in f["test"]}


def fewshot_block(bench: Bench, key: str, folds_idx: dict[str, int], hard_neg: dict[str, dict[str, float]],
                  k_pos: int, k_neg: int, seed: int) -> tuple[str, list[tuple[str, str, int]]]:
    """Exemplos resolvidos só do train_val do fold em que a consulta é teste. Retorna (texto, exemplos)."""
    fi = folds_idx.get(key)
    pool_keys = sorted(bench.folds[fi]["train_val"]) if fi is not None else sorted(bench.queries)
    rng = np.random.default_rng([seed, int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)])
    order = rng.permutation(len(pool_keys))
    pos, neg = [], []
    for i in order:
        k2 = pool_keys[i]
        q2 = k2.split("|")[0]
        positives = sorted(bench.queries[k2]["positives"])
        if len(pos) < k_pos and positives:
            pos.append((q2, positives[int(rng.integers(len(positives)))], 1))
        if len(neg) < k_neg and k2 in hard_neg:
            cand = [c for c, _ in sorted(hard_neg[k2].items(), key=lambda x: (-x[1], x[0]))
                    if c not in bench.queries[k2]["positives"]]
            if cand:
                neg.append((q2, cand[0], 0))           # negativo difícil: o mais parecido que não é positivo
        if len(pos) >= k_pos and len(neg) >= k_neg:
            break
    ex = pos + neg
    ex = [ex[i] for i in rng.permutation(len(ex))]
    lines = ["", "Exemplos já resolvidos por auditores (use como referência de critério):"]
    for a, b, y in ex:
        ra, rb = bench.reqs[a], bench.reqs[b]
        lines.append(f'- {ra["norm_code"]} {ra["ident"]} ({ra["title"]}) × {rb["norm_code"]} {rb["ident"]} ({rb["title"]}) → {y}')
    return "\n".join(lines) + "\n", ex


def build_prompt(template: str, bench: Bench, key: str, cand: str, mode: str, fewshot: str = "") -> str:
    q = key.split("|")[0]
    ctx = mode == "context"
    return template.format(norm_a=norm_label(bench, q), id_a=bench.reqs[q]["ident"], text_a=item_text(bench, q, ctx),
                           norm_b=norm_label(bench, cand), id_b=bench.reqs[cand]["ident"],
                           text_b=item_text(bench, cand, ctx), examples=fewshot if mode == "fewshot" else "")


def llm_rows(bench: Bench, keys, pool, dense_preds, template: str, mode: str,
             score_prompts: Callable[[list[str]], list[float]], cache: LLMCache,
             hard_neg: dict | None = None, k_pos: int = 2, k_neg: int = 2, seed: int = 0,
             params: dict | None = None, batch: int = 64):
    params = params or LLM_PARAMS
    folds_idx = fold_of(bench)
    prompts, jobs = [], []
    for k in keys:
        fs = fewshot_block(bench, k, folds_idx, hard_neg or {}, k_pos, k_neg, seed)[0] if mode == "fewshot" else ""
        for c in pool[k]:
            prompts.append(build_prompt(template, bench, k, c, mode, fs))
            jobs.append((k, c))
    def usable(resp: str | None) -> bool:
        if resp is None:
            return False
        return json.loads(resp).get("mass", 1.0) >= MIN_OPTION_MASS

    todo = [i for i, p in enumerate(prompts) if not usable(cache.lookup(p, params))]
    order = sorted(todo, key=lambda i: len(prompts[i]))            # lotes de tamanho parecido: menos padding
    n_calls = 0
    for s in range(0, len(order), batch):
        idxs = order[s:s + batch]
        ps = score_prompts([prompts[i] for i in idxs])
        ms = getattr(score_prompts, "last_masses", None) or [1.0] * len(ps)
        los = getattr(score_prompts, "last_logodds", None) or [None] * len(ps)
        n_calls += len(idxs)
        if s == 0 and float(np.mean(ms)) < 0.5:
            raise RuntimeError(
                f"Massa média em '1'/'0' de {float(np.mean(ms)):.2e} no primeiro lote: o modelo não está respondendo "
                "no formato pedido. Execução interrompida para não gastar GPU (rode com CROSSMAP_DEBUG=1 para ver "
                "os tokens mais prováveis).")
        cache.store_many([(prompts[i], params, json.dumps(
            {"p1": float(p), "mass": float(m), **({"lo": float(lo)} if lo is not None else {})}))
            for i, p, m, lo in zip(idxs, ps, ms, los)])
    resp = [json.loads(cache.lookup(prompts[i], params)) for i in range(len(prompts))]
    # escore de ordenação: log-odds quando gravado (v4+), senão a probabilidade normalizada (v2/v3)
    got = {jobs[i]: ((r["lo"], 1 / (1 + np.exp(-r["lo"]))) if "lo" in r else (r["p1"], r["p1"]))
           for i, r in enumerate(resp)}
    # massa de todas as respostas (também as do cache), para o manifesto refletir a rodada inteira
    all_masses = [r["mass"] for r in resp if "mass" in r]
    rows = []
    for k in keys:
        for c in cands_of(bench, k):
            if (k, c) in got:
                sc, p = got[(k, c)]
                rows.append((k, c, sc, p))
            else:
                rows.append((k, c, fallback_score(dense_preds, k, c), None))
    return rows, {"n_prompts": len(prompts), "n_model_calls": n_calls, "n_cached": len(prompts) - n_calls,
                  "_all_masses": all_masses}


def hf_llm_scorer(name: str, revision: str | None, qcfg: dict, max_tokens: int, batch_size: int,
                  attn_implementation: str = "sdpa"):
    """Classificador por próximo token em 4 bits (bitsandbytes, fp16). Retorna (função, revisão resolvida)."""
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    sha = HfApi().model_info(name, revision=revision).sha
    tok = AutoTokenizer.from_pretrained(name, revision=sha)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=qcfg["load_in_4bit"], bnb_4bit_quant_type=qcfg["bnb_4bit_quant_type"],
                             bnb_4bit_compute_dtype=getattr(torch, qcfg["bnb_4bit_compute_dtype"]),
                             bnb_4bit_use_double_quant=qcfg["bnb_4bit_use_double_quant"])
    kw = dict(revision=sha, quantization_config=bnb, device_map="auto", attn_implementation=attn_implementation)
    try:                                   # transformers >= 4.56/5.x usa "dtype"; versões antigas, "torch_dtype"
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, **kw)
    model.eval()

    def ids(option: str) -> list[int]:
        """Todos os ids cujo texto decodificado é exatamente a opção (com ou sem espaço antes)."""
        out = set()
        for v in (option, " " + option):
            for tid in tok.encode(v, add_special_tokens=False):
                if tok.decode([tid]).strip() == option:
                    out.add(tid)
        if not out:
            raise RuntimeError(f"tokenizador sem token único para {option!r}")
        return sorted(out)

    ids1, ids0 = ids("1"), ids("0")

    def wrap(p: str) -> str:
        # A resposta é lida no primeiro token do turno do assistente (sem sufixo como "Resposta:").
        return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)

    import os
    debug = os.environ.get("CROSSMAP_DEBUG") == "1"
    masses: list[float] = []
    special = set(getattr(tok, "all_special_ids", []) or [])

    def is_ws(i: int) -> bool:
        if i in special:
            return False
        text = tok.decode([i])
        if text.strip() != "":
            return False
        if text != "":
            return True                      # espaço, tab ou quebra de linha (BPE de bytes etc.)
        piece = tok.convert_ids_to_tokens(i) or ""
        return piece != "" and set(piece) <= {"▁"}   # '▁' do SentencePiece decodifica como vazio sozinho

    ws_ids = {i for i in range(len(tok)) if is_ws(i)}

    import inspect
    fwd_params = inspect.signature(model.forward).parameters
    keep_kw = next((k for k in ("logits_to_keep", "num_logits_to_keep") if k in fwd_params), None)

    def last_logits(input_ids, attention_mask):
        kw = {keep_kw: 1} if keep_kw else {}
        return model(input_ids=input_ids, attention_mask=attention_mask, **kw).logits[:, -1, :].float()

    @torch.no_grad()
    def score(prompts: list[str]) -> list[float]:
        out = []
        batch_masses: list[float] = []
        batch_lo: list[float] = []
        for s in range(0, len(prompts), batch_size):
            enc = tok([wrap(p) for p in prompts[s:s + batch_size]], return_tensors="pt", padding=True,
                      truncation=True, max_length=max_tokens, add_special_tokens=False).to(model.device)
            ids_, att = enc["input_ids"], enc["attention_mask"]
            logits = last_logits(ids_, att)
            prob = torch.softmax(logits, dim=-1)
            # Rede de segurança: se o token mais provável é só espaço/quebra de linha, consome-o e mede no seguinte.
            top = prob.argmax(-1)
            mass = prob[:, ids1].sum(-1) + prob[:, ids0].sum(-1)
            redo = [i for i in range(len(top)) if mass[i] < 0.5 and int(top[i]) in ws_ids]
            if redo:
                r = torch.tensor(redo, device=ids_.device)
                ids2 = torch.cat([ids_[r], top[r].unsqueeze(1)], dim=1)
                att2 = torch.cat([att[r], torch.ones_like(att[r][:, :1])], dim=1)
                logits[r] = last_logits(ids2, att2)
                prob[r] = torch.softmax(logits[r], dim=-1)
            if debug and s == 0:
                for i in range(min(2, len(prompts))):
                    v, ix = prob[i].topk(5)
                    print("[debug] top-5 próximos tokens:", [(tok.decode([int(j)]), round(float(x), 4)) for x, j in zip(v, ix)],
                          "| pulou espaço:" , i in redo)
            p1, p0 = prob[:, ids1].sum(-1), prob[:, ids0].sum(-1)
            # log-odds em fp32: mesma ordenação que p1/(p1+p0), mas sem saturar em 1,0 (Phi-3.5 empatava 60–70% do pool)
            logp = torch.log_softmax(logits, dim=-1)
            lo = torch.logsumexp(logp[:, ids1], dim=-1) - torch.logsumexp(logp[:, ids0], dim=-1)
            batch_lo.extend(lo.tolist())
            m = p1 + p0
            masses.extend(m.tolist())
            batch_masses.extend(m.tolist())
            out += (p1 / m.clamp_min(1e-12)).tolist()
            if m.min().item() < 1e-3:
                print(f"[aviso] massa baixa nos tokens '1'/'0' ({m.min().item():.2e}): "
                      "o modelo pode não estar respondendo no formato pedido")
            del enc
        score.last_masses = batch_masses
        score.last_logodds = batch_lo
        return out

    return score, sha, {"option_token_ids": {"1": ids1, "0": ids0}, "_masses": masses}


# ---------------- CLI ----------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dense", "rerank", "llm"], required=True)
    ap.add_argument("--model", help="short name do LLM (configs/phase3_gpu.yaml)")
    ap.add_argument("--mode", choices=["zeroshot", "fewshot", "context"], default="zeroshot")
    ap.add_argument("--config", default="configs/phase3_gpu.yaml")
    ap.add_argument("--queries", choices=["gold", "graph", "temporal", "zeroshot"], default="gold",
                    help="graph: todas as consultas das arestas de configs/phase4_graph.yaml (Fase 4b, M2); "
                         "temporal: CSF 1.1 -> 2.0 (D9); zeroshot: normas sem gabarito (D9). "
                         "temporal e zeroshot gravam em results/shift/")
    ap.add_argument("--prompt", default=None,
                    help="template alternativo (robustez, Fase 7): saída em results/robustness/ com o nome do arquivo")
    ap.add_argument("--limit", type=int, default=0,
                    help="teste rápido: só as N primeiras consultas; saída em results/smoke/ (não entra na avaliação)")
    a = ap.parse_args(argv)
    cfg = load_gpu_cfg(a.config)
    bench = load_bench()
    keys = query_keys(bench, cfg["include_zeroshot"])
    out_dir = None
    if a.queries == "graph":
        from crossmap.method.graph import graph_keys, load_graph_cfg
        gcfg = load_graph_cfg()
        keys = graph_keys(bench, gcfg)
        out_dir = ROOT / gcfg["out_dir"]
    elif a.queries in ("temporal", "zeroshot"):
        from crossmap.eval.data import add_temporal
        tkeys = add_temporal(bench)
        keys = tkeys if a.queries == "temporal" else sorted(
            f'{z["query_uid"]}|{z["target_norm"]}' for z in bench.zeroshot)
        out_dir = ROOT / "results" / "shift" / a.queries
        out_dir.mkdir(parents=True, exist_ok=True)
    dense_dir = out_dir or preds_dir()          # escores densos completos (o --limit não os regrava)
    if a.limit:
        keys = keys[:a.limit]
        out_dir = ROOT / "results" / "smoke" / ("graph" if a.queries == "graph" else "")
    t0 = time.time()
    tracker = None
    try:
        from codecarbon import EmissionsTracker
        tracker = EmissionsTracker(log_level="error", save_to_file=False)
        tracker.start()
    except Exception:
        pass
    info = {"stage": a.stage, "env": env_info(), "n_queries": len(keys), "include_zeroshot": cfg["include_zeroshot"]}
    if a.stage == "dense":
        for d in cfg["dense"]:
            t1 = time.time()
            embed, sha = hf_embedder(d["name"], d["revision"], cfg["cache_dir"])
            name = f'B2_dense-{d["short"]}__default'
            write_preds(name, dense_rows(bench, keys, embed, d["prefix"]), out_dir=out_dir)
            write_manifest(name, {**info, "model": d["name"], "revision": sha, "prefix": d["prefix"],
                                  "wall_time_s": round(time.time() - t1, 1)}, out_dir=out_dir)
    else:
        dense_src = (out_dir or preds_dir()) if a.stage == "dense" or not a.limit else dense_dir
        if not (dense_src / f'B2_dense-{cfg["dense"][0]["short"]}__default.csv').exists():
            dense_src = dense_dir
        dense = [read_preds(dense_src / f'B2_dense-{d["short"]}__default.csv') for d in cfg["dense"]]
        info["queries"] = a.queries
        pool = build_pool(dense, keys, cfg["topk_rerank"])
        info["pool_size_mean"] = round(float(np.mean([len(v) for v in pool.values()])), 2)
        if a.stage == "rerank":
            r = cfg["reranker"]
            fn, sha = hf_cross_encoder(r["name"], r["revision"])
            name = f'B3_rerank-{r["short"]}__default'
            write_preds(name, rerank_rows(bench, keys, pool, dense, fn), out_dir=out_dir)
            info.update({"model": r["name"], "revision": sha})
        else:
            m = next(x for x in cfg["llms"] if x["short"] == a.model)
            template_path = ROOT / (a.prompt or cfg["prompt_template"])
            template = template_path.read_text(encoding="utf-8")
            fn, sha, extra = hf_llm_scorer(m["name"], m["revision"], cfg["quantization"], cfg["max_input_tokens"],
                                           cfg["batch_size"], m.get("attn_implementation", "sdpa"))
            extra["attn_implementation"] = m.get("attn_implementation", "sdpa")
            cache = LLMCache(Path(cfg["cache_dir"]) / "llm", m["name"], sha)
            # versão do cálculo por modelo: Qwen e Granite ficam em v2 (rodadas verificadas, massa ~1, regra nova não
            # muda nada para eles); Phi-3.5 vai para v3 porque a regra antiga ignorava o token '▁' do SentencePiece.
            params = {**LLM_PARAMS, "scoring": m.get("scoring", LLM_PARAMS["scoring"])}
            extra["scoring"] = params["scoring"]
            hard = read_preds(preds_dir() / "B1b_tfidf__default.csv") if a.mode == "fewshot" else None
            code = {"zeroshot": "B4", "fewshot": "B5", "context": "B6"}[a.mode]
            name = f'{code}_llm-{m["short"]}__default'
            if a.prompt:
                name = f'{code}_llm-{m["short"]}__{Path(a.prompt).stem}'
                out_dir = (ROOT / "results" / "smoke" / "robustness") if a.limit else (ROOT / "results" / "robustness")
                out_dir.mkdir(parents=True, exist_ok=True)
            rows, stats = llm_rows(bench, keys, pool, dense, template, a.mode, fn, cache, hard,
                                   cfg["fewshot"]["k_pos"], cfg["fewshot"]["k_neg"], cfg["fewshot"]["seed"],
                                   params)
            write_preds(name, rows, out_dir=out_dir, with_prob=True)
            all_m = stats.pop("_all_masses", [])
            new_m = extra.pop("_masses", [])
            # completas (todas do cache com massa registrada) > só as chamadas desta execução > nada
            ms = np.array(all_m if len(all_m) == stats["n_prompts"] else (new_m or all_m or [np.nan]))
            extra["option_mass_scope"] = "all" if len(all_m) == stats["n_prompts"] else "new_calls"
            extra["option_mass"] = {"mean": round(float(np.nanmean(ms)), 4), "min": float(np.nanmin(ms)),
                                    "share_below_0.5": round(float(np.mean(ms < 0.5)), 4), "n": int(len(ms))}
            info.update({"model": m["name"], "revision": sha, "mode": a.mode, **stats, **extra,
                         "prompt_template": str(a.prompt or cfg["prompt_template"]),
                         "prompt_sha256": hashlib.sha256(template.encode()).hexdigest()})
    info["wall_time_s"] = round(time.time() - t0, 1)
    if tracker is not None:
        try:
            info["emissions_kg_co2eq"] = tracker.stop()
            info["energy_kwh"] = float(tracker._total_energy.kWh)   # atributo interno do codecarbon
        except Exception:
            pass
    if a.stage != "dense":
        write_manifest(name, info, out_dir=out_dir)
    print(json.dumps(info, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
